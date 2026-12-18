"""Hold-out scoring and the hold-out decision between two arms.

    # The arms (fold ensembles, GPU):
    uv run python -m burnmap.train.holdout score --root "$DATA" --runs "$RUNS" \
        --arms R2,R11 --device cuda --out "$RUNS/holdout/test_arms.parquet" \
        --neg-out "$RUNS/holdout/neg_test_arms.parquet"
    # The baselines (spectral and ONNX, CPU):
    uv run python -m burnmap.train.holdout score --root "$DATA" \
        --models dnbr42,rbr35,dnbr_otsu,bmb_small --out "$RUNS/holdout/test_baselines.parquet" \
        --neg-out "$RUNS/holdout/neg_test_baselines.parquet"
    # The hold-out decision and the summaries (no model call):
    uv run python -m burnmap.train.holdout decide --root "$DATA" \
        --tables "$RUNS/holdout/test_arms.parquet,$RUNS/holdout/test_baselines.parquet" \
        --neg-tables "$RUNS/holdout/neg_test_arms.parquet" \
        --neg-tables "$RUNS/holdout/neg_test_baselines.parquet" --out "$RUNS/holdout/c33.json"

This is validation code, not training or gate code. It is the only code that reads the hold-out
fires (split `splits.holdout_split`, which is `test`, ignition year 2022) and the no-fire
hold-out scenes (`sets.holdout` of configs/negatives_v1.yaml, which is `neg_test`). It runs
once, with the decision rule fixed before the run (configs/inference_v1.yaml `holdout`).

`score`. Every finished stack (`.complete`) of the hold-out split is scored on the canonical
pair and, where staged, on the delay pair (`onnx_eval.run_fire`: the gate evaluator, rows of
`baselines.run_fire`); every finished `neg_test` stack on the canonical pair
(`neg_eval.score_scene`). Methods:

- `--arms`: each arm is the mean logit of its 5 fold models, built as the export builds them
  (`export.build_ensemble`: run-log, statistics and checkpoint checks; the ViT on the pinned
  base), on `--device`, float32 tensors with autocast off: the numerics of the gate and OOF
  scoring (`loop.py` `predict_fire`), so on an Ampere or newer GPU the cuDNN convolutions use
  TF32 (torch default; run.json records the setting). Input: `onnx_eval.pair_input` with
  stats/norm_stats_v1.json, so the model sees what the ONNX export sees. Two methods per arm:
  `<arm>` with the tile blend of `tile_blend` (inference_v1.yaml; the shipped rule) and
  `<arm>_now` with the `selection` rule of train_v1.yaml only (the rule of the gates).
  `<arm>_now` is the first pass of the blend, so it costs no model call; it is a report only.
- `--models`: spectral methods (B1 to B3) and ONNX models of configs/baselines_onnx_v1.yaml on
  ONNX Runtime CPU. The pair models `agniline_cnn` (the R2 export) and `agniline_vit` (the R11
  export, the shipped model; `--file <name>=PATH`) get the tile blend, as they are shipped. The
  single-date models (B6 `bmb_small`, B7) tile a probability, not a
  logit, so they keep the `selection` rule of the gates. `--provider CUDAExecutionProvider`
  runs the ONNX models on the GPU. It needs the GPU build of ONNX Runtime, which is not in
  uv.lock: put that build first on PYTHONPATH. The command stops when CUDA does not load;
  run.json records the provider and the version of such a run.

Every row also gets `platform_pre` and `platform_post`: the Sentinel-2 platform (2A, 2B, 2C) or
HLS product of the two images of its pair, from the stack meta.json (`platforms.role_platform`).

The command continues after a stop: each fire and each scene writes one part file under
`<out>.parts/` (`<neg-out>.parts/`), and a part that exists is not computed again. The parts
folder holds `run.json` (methods, tile blend, checkpoints, configs, torch precision); a parts
folder of another run stops the command. At the end the parts are joined into `--out`
(`--neg-out`) and read back. A fire or scene whose scoring fails is listed at the end, the
others are scored, and the command exits with status 1; submitted again, it scores only what is
missing.

`decide`. Reads the score tables, the hold-out rows of splits_v1.parquet, the development rows
(geometry only) and the fire grids (grids/grids_v1.parquet, for the AOIs), and writes one JSON
file:

- The decision: `holdout.candidate_arm` (R11) replaces `holdout.base_arm` (R2) only if, on the
  canonical pair of the hold-out fires both scored: the CI lower bound of the mean IoU
  difference candidate - base is above `holdout.min_iou_diff_ci_low`; the CI of the mean ASSD
  difference is below 0; and the candidate does not leave significantly more fires empty: an
  exact two-sided binomial test on the fires that only one arm leaves empty, at
  `holdout.empty_alpha`, fails the rule only when the candidate has more of them. The fourth
  part of the rule, the ENVI check (the candidate runs in ENVI 6.3 within its GPU memory
  guidance and finishes First Point on CPU and CUDA), is made separately in ENVI on Windows;
  this file says so.
- The bootstrap is `oof.paired_group_bootstrap` with evaluator.bootstrap of train_v1.yaml; its
  groups are hold-out units built with the fold-unit rule (`folds.fold_units`: same
  `cluster`, perimeters at most 2 x folds.buffer_m apart, or AOIs that intersect; EPSG:5070,
  metres), as `folds.build` builds the development units.
- Summaries: every method, canonical and delay pair, for all hold-out fires and for the
  independent subset (`verify.holdout_apart`: perimeter more than 2 x folds.buffer_m =
  20,000 m from every development perimeter and an AOI that intersects no development AOI);
  each also by ecoregion group (`split_group`), tier, baseline class and platform of the post
  image; no-fire false-positive fractions (`neg_eval.summary`); report comparisons of each arm
  against every other method; and, for each of our exports that was scored, its agreement with
  its own arm (`agniline_cnn` with the base arm, `agniline_vit` with the candidate arm: the same
  model through ONNX Runtime, on CPU or on CUDA; `onnx_agreement`, a report without a limit).

Units: inputs are standardized reflectance (unitless), logits unitless; fire grids are WGS 84 /
UTM north (EPSG:326zz, 30 m pixels); ASSD and HD95 in metres; distances between fires in
metres (EPSG:5070).
"""

import argparse
import json
import math
import os
import platform
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd

from burnmap.config import Config, data_root, load_config
from burnmap.data.folds import aoi_footprints, fold_units, same_epsg
from burnmap.data.grids import reproject_geometry
from burnmap.data.stage import COMPLETE
from burnmap.data.verify import holdout_apart
from burnmap.train import baselines, evaluate, neg_eval, onnx_eval, platforms, selection, tiling
from burnmap.train.oof import paired_group_bootstrap

CUDA_PROVIDER = "CUDAExecutionProvider"
INFERENCE_CONFIG = "configs/inference_v1.yaml"
NEGATIVES_CONFIG = "configs/negatives_v1.yaml"
SPLITS_FILE = "splits/splits_v1.parquet"  # under the data root
NOW_SUFFIX = "_now"  # method <arm>_now: the `selection` rule only (report)
RUN_FILE = "run.json"  # <out>.parts/run.json
PARTS_SUFFIX = ".parts"
PAIR_NAMES = ("canonical", "delay")
COMPARED = ("iou", "assd_m", "hd95_m", "omission", "commission")
# Our exports in configs/baselines_onnx_v1.yaml -> the key of `holdout` (inference_v1.yaml) that
# names the arm each was exported from.
EXPORT_ARMS = {"agniline_cnn": "base_arm", "agniline_vit": "candidate_arm"}
BREAKDOWNS = ("split_group", "tier", "baseline_class", platforms.POST_COLUMN)
NOTE = (
    "Hold-out fires (ignition year 2022) and no-fire hold-out scenes: no model trained on them "
    "and no gate read them. Each method is scored once; the decision rule was fixed before "
    "this scoring."
)


# ------------------------------------------------------------------------------------ arms


class ArmPredictor:
    """`onnx_eval.Predictor` of one arm: the mean logit of its fold models on a torch device.

    `model` maps standardized tiles (N, 12, T, T) to logits (N, 1, T, T) (`export.build_ensemble`).
    The logits of a pair are kept in the per-fire `memo` under (name, roles) as (blend, now), so
    the `<arm>_now` predictor (`now_predictor`) reuses the model calls of the blend.
    """

    def __init__(
        self,
        name: str,
        model: Any,
        device: Any,
        data_cfg: Mapping[str, Any],
        train_cfg: Mapping[str, Any],
        norm_stats: Mapping[str, Sequence[float]],
        blend_cfg: Mapping[str, Any],
    ) -> None:
        self.name, self.model, self.device = name, model, device
        self.data_cfg, self.train_cfg, self.norm_stats = data_cfg, train_cfg, norm_stats
        self.sel_cfg = train_cfg["selection"]
        self.method, self.shift = tiling.check_blend(blend_cfg, self.sel_cfg)
        self.threshold = float(train_cfg["threshold"])
        self.cut = selection.logit_threshold(self.threshold)
        self.tiles = 0  # model calls, tiles

    def predict_tiles(self, tiles: np.ndarray) -> np.ndarray:
        """Logits (N, T, T) float32 of a float32 tile batch (N, 12, T, T); fp32, no autocast."""
        import torch

        batch = torch.from_numpy(np.ascontiguousarray(tiles, dtype=np.float32))
        with torch.no_grad(), torch.autocast(device_type=self.device.type, enabled=False):
            out = self.model(batch.to(device=self.device, dtype=torch.float32)).float()
        if out.ndim != 4 or out.shape[1] != 1:
            raise ValueError(f"{self.name}: the model must return (N, 1, H, W), got {out.shape}")
        self.tiles += int(out.shape[0])
        return out[:, 0].detach().cpu().numpy().astype(np.float32, copy=False)

    def logits(self, pre: np.ndarray, post: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(blend, now) logits float32 (H, W) on the fire grid of stored reflectance pre, post."""
        x = onnx_eval.pair_input(pre, post, self.norm_stats, self.data_cfg, self.train_cfg)
        if self.method == tiling.BLEND_C2E:
            return tiling.predict_whole_fire_c2e(x, self.predict_tiles, self.sel_cfg, self.shift)
        now = tiling.predict_whole_fire(x, self.predict_tiles, self.sel_cfg)
        return now, now

    def _pair_logits(self, pre, post, roles, memo) -> tuple[np.ndarray, np.ndarray]:
        key = (self.name, tuple(roles))
        if key not in memo:
            memo[key] = self.logits(pre, post)
        return memo[key]

    def _info(self) -> dict[str, float]:
        return {"dnbr_aoi_median": math.nan, "threshold": self.threshold}

    def __call__(self, pre, post, observable, *, roles, memo):
        blend, _ = self._pair_logits(pre, post, roles, memo)
        return (blend >= self.cut) & observable, self._info()

    def now_predictor(self) -> onnx_eval.Predictor:
        """The predictor of `<arm>_now`: the `selection` rule only, from the same model calls."""

        def predict_now(pre, post, observable, *, roles, memo):
            _, now = self._pair_logits(pre, post, roles, memo)
            return (now >= self.cut) & observable, self._info()

        return predict_now


def build_arm(
    runs: Path,
    arm: str,
    train_config: Path,
    norm_stats_path: Path,
    weights: str | None,
    device: Any,
) -> tuple[Any, dict[str, Any]]:
    """The fold ensemble of `arm` on `device` in eval mode, and the export's record of it."""
    from burnmap.train.export import build_ensemble

    model, info = build_ensemble(runs, arm, train_config, norm_stats_path, weights)
    return model.to(device).eval(), info


def torch_device(name: str) -> Any:
    """torch.device(name); a CUDA device that torch cannot see raises ValueError (no silent CPU
    run)."""
    import torch

    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError(f"--device {name}: torch sees no CUDA device on {platform.node()}")
    return device


def torch_precision() -> dict[str, str]:
    """The float32 settings of torch for run.json. The defaults are kept, as in the gate and
    OOF scoring: on an Ampere or newer GPU the cuDNN convolutions use TF32 ("tf32")."""
    import torch

    return {
        "torch": str(torch.__version__),
        "cudnn_conv_fp32_precision": str(torch.backends.cudnn.conv.fp32_precision),
        "cuda_matmul_fp32_precision": str(torch.backends.cuda.matmul.fp32_precision),
        "float32_matmul_precision": str(torch.get_float32_matmul_precision()),
    }


def add_platforms(rows: list[dict[str, Any]], meta: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Each row with `platform_pre` and `platform_post` of the two roles of its `pair`
    ("pre_near,post_early"; `platforms.role_platform`: "2A", "2B", "2C", "HLS.L30", "HLS.S30",
    or None when the stack meta.json does not give it)."""
    for row in rows:
        roles = str(row["pair"]).split(",")
        pre = platforms.role_platform(meta, roles[0])[0] if len(roles) == 2 else None
        post = platforms.role_platform(meta, roles[-1])[0] if len(roles) == 2 else None
        row[platforms.PRE_COLUMN], row[platforms.POST_COLUMN] = pre, post
    return rows


# ---------------------------------------------------------------------------------- scoring


def _read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text())


def parts_folder(out: Path, run: Mapping[str, Any]) -> Path:
    """`<out>.parts/` with `run.json`; an existing folder of another run raises ValueError."""
    folder = Path(f"{out}{PARTS_SUFFIX}")
    folder.mkdir(parents=True, exist_ok=True)
    marker = folder / RUN_FILE
    text = json.dumps(run, indent=2, sort_keys=True, allow_nan=False)
    if marker.is_file():
        if _read_json(marker) != json.loads(text):
            raise ValueError(
                f"{folder} holds the parts of another run ({marker}); give another --out or "
                "delete that folder"
            )
    else:
        marker.write_text(text + "\n")
    return folder


def _write_part(path: Path, rows: list[dict[str, Any]]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    pd.DataFrame(rows).to_parquet(tmp, index=False)
    os.replace(tmp, path)


def join_parts(folder: Path, ids: Sequence[str], out: Path) -> pd.DataFrame:
    """Join the part files of `ids` into `out` (parquet), read it back and check it."""
    frames = [pd.read_parquet(folder / f"{i}.parquet") for i in ids]
    filled = [f for f in frames if len(f)]
    table = pd.concat(filled, ignore_index=True) if filled else pd.DataFrame()
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out, index=False)
    back = pd.read_parquet(out)
    if list(back.columns) != list(table.columns) or len(back) != len(table):
        raise RuntimeError(f"{out}: read-back columns or row count differ")
    return table


def finished_stacks(folder: Path) -> list[Path]:
    """Stack folders under `folder` with a `.complete` marker, sorted by name."""
    return sorted(p.parent for p in Path(folder).glob(f"*/{COMPLETE}"))


def select_stacks(stacks: list[Path], event_ids: Sequence[str], shard: str | None) -> list[Path]:
    """The stacks of `event_ids` (all when empty), then shard I/N (`onnx_eval.parse_shard`)."""
    wanted = {e.strip() for value in event_ids for e in value.split(",") if e.strip()}
    if wanted:
        missing = sorted(wanted - {s.name for s in stacks})
        if missing:
            raise ValueError(f"no finished stack for {missing}")
        stacks = [s for s in stacks if s.name in wanted]
    index, count = onnx_eval.parse_shard(shard)
    return stacks[index::count]


def score_fires(
    stacks: Sequence[Path],
    predictors: Mapping[str, onnx_eval.Predictor],
    references: gpd.GeoDataFrame,
    data_cfg: Mapping[str, Any],
    train_cfg: Mapping[str, Any],
    parts: Path,
    log: Callable[[str], None] = print,
) -> tuple[list[str], dict[str, str]]:
    """Score each fire stack (canonical pair, and the delay pair where staged) into one part
    file per fire; existing parts are kept. Returns (Event_IDs with a part, in stack order;
    failed fires -> error text).

    `references` are the hold-out rows of the splits table (EPSG:5070); each perimeter is
    projected to the fire UTM CRS (EPSG:326zz, metres) of its stack. A stack whose meta.json
    names another fire, or a fire without a reference row, fails like an error in scoring: the
    fire is listed as failed and the run goes on (the caller exits with status 1).
    """
    canonical = tuple(train_cfg["evaluator"]["canonical_pair"])
    delay = tuple(train_cfg["evaluator"]["delay_pair"])
    by_id = references.set_index("Event_ID")
    ids: list[str] = []
    failed: dict[str, str] = {}
    for stack in stacks:
        part = parts / f"{stack.name}.parquet"
        if part.is_file():
            ids.append(stack.name)
            continue
        start = time.perf_counter()
        try:
            meta = _read_json(stack / "meta.json")
            event_id = str(meta["Event_ID"])
            if event_id != stack.name:
                raise ValueError(f"meta.json names {event_id}")
            if event_id not in by_id.index:
                raise ValueError(f"{event_id} is not a row of the hold-out split")
            perimeter = by_id.loc[event_id, "geometry"]
            reference = reproject_geometry(perimeter, str(references.crs), f"EPSG:{meta['epsg']}")
            memo: dict[Any, np.ndarray] = {}
            rows, _ = onnx_eval.run_fire(
                stack, predictors, data_cfg, train_cfg, canonical, reference, memo
            )
            if all((stack / f"{role}.tif").is_file() for role in delay):
                rows += onnx_eval.run_fire(
                    stack, predictors, data_cfg, train_cfg, delay, reference, memo
                )[0]
            _write_part(part, add_platforms(rows, meta))
        except Exception as error:  # one fire must not stop the run; listed at the end
            failed[stack.name] = f"{type(error).__name__}: {error}"
            log(f"{stack.name}: FAILED {failed[stack.name]}")
            continue
        ids.append(stack.name)
        for row in rows:
            log(
                f"{event_id} {row['method']:12s} [{row['pair']}] empty {row['empty']}"
                + (f"  IoU {row['iou']:.3f}" if "iou" in row else "")
                + (f"  ASSD {row['assd_m']:.1f} m" if "assd_m" in row else "")
            )
        log(f"{event_id}: {time.perf_counter() - start:.1f} s")
    return ids, failed


def score_scenes(
    stacks: Sequence[Path],
    predictors: Mapping[str, onnx_eval.Predictor],
    scenes: pd.DataFrame,
    data_cfg: Mapping[str, Any],
    train_cfg: Mapping[str, Any],
    parts: Path,
    log: Callable[[str], None] = print,
) -> tuple[list[str], dict[str, str]]:
    """Score each no-fire stack on the canonical pair into one part file per scene
    (`neg_eval.score_scene`); existing parts are kept. Returns (scene IDs with a part, in stack
    order; failed scenes -> error text). A stack that is not a scene of `scenes` raises."""
    pair = tuple(train_cfg["evaluator"]["canonical_pair"])
    table = scenes.set_index("Event_ID")
    unknown = sorted({s.name for s in stacks} - set(table.index))
    if unknown:
        raise ValueError(f"stacks that are not scenes of the set: {unknown[:5]}")
    ids: list[str] = []
    failed: dict[str, str] = {}
    for stack in stacks:
        part = parts / f"{stack.name}.parquet"
        if not part.is_file():
            scene = table.loc[stack.name]
            record = {
                "Event_ID": stack.name,
                "scene_group": scene["scene_group"],
                "fold": None if pd.isna(scene["fold"]) else int(scene["fold"]),
            }
            try:
                rows = neg_eval.score_scene(
                    stack, predictors, data_cfg, train_cfg, pair, "canonical", record, {}
                )
                meta = _read_json(stack / "meta.json")
                for row in rows:  # neg_eval names the pair "canonical"; the roles are `pair`
                    row[platforms.PRE_COLUMN] = platforms.role_platform(meta, pair[0])[0]
                    row[platforms.POST_COLUMN] = platforms.role_platform(meta, pair[1])[0]
                _write_part(part, rows)
            except Exception as error:  # one scene must not stop the run; listed at the end
                failed[stack.name] = f"{type(error).__name__}: {error}"
                log(f"{stack.name}: FAILED {failed[stack.name]}")
                continue
            log(" ".join(f"{r['Event_ID']} {r['method']} fp {r['fp_px']}" for r in rows))
        ids.append(stack.name)
    return ids, failed


def _score(args: argparse.Namespace) -> int:
    root = data_root(args.root)
    data_config, train_config = load_config(args.config), load_config(args.train_config)
    inference = load_config(args.inference_config)
    data_cfg, train_cfg = data_config.values, train_config.values
    neg_cfg = load_config(args.negatives_config).values
    blend_cfg = inference.values["tile_blend"]
    arms = [a.strip() for a in (args.arms or "").split(",") if a.strip()]
    models = [m.strip() for m in (args.models or "").split(",") if m.strip()]
    if not arms and not models:
        print("FAILED: give --arms or --models")
        return 1
    norm_path = Path(args.norm_stats) if args.norm_stats else root / onnx_eval.NORM_STATS
    split = str(data_cfg["splits"]["holdout_split"])
    neg_set = str(neg_cfg["sets"]["holdout"])
    try:
        tiling.check_blend(blend_cfg, train_cfg["selection"])
        whole_fire = tiling.whole_fire_rule(blend_cfg, train_cfg["selection"])
        stats = onnx_eval.read_norm_stats(norm_path, len(data_cfg["bands"]))
        predictors: dict[str, onnx_eval.Predictor] = {}
        run: dict[str, Any] = {
            "split": split,
            "neg_set": neg_set,
            "tile_blend": dict(blend_cfg),
            "configs_sha256": {
                "data": data_config.sha256,
                "train": train_config.sha256,
                "inference": inference.sha256,
            },
            "norm_stats_sha256": onnx_eval.file_sha256(norm_path),
            "arms": {},
            "models": {},
        }
        if arms:
            if not args.runs:
                raise ValueError("--arms needs --runs")
            device = torch_device(args.device)
            run["torch_precision"] = torch_precision()
            weights = args.weights or os.environ.get(onnx_eval.WEIGHTS_ENV)
            for arm in arms:
                model, info = build_arm(
                    Path(args.runs), arm, Path(args.train_config), norm_path, weights, device
                )
                predictor = ArmPredictor(arm, model, device, data_cfg, train_cfg, stats, blend_cfg)
                predictors[arm] = predictor
                predictors[arm + NOW_SUFFIX] = predictor.now_predictor()
                run["arms"][arm] = {
                    "checkpoints_sha256": [f["checkpoint_sha256"] for f in info["folds"]],
                    "arch": info["arch"],
                    "warnings": info["warnings"],
                }
                print(f"{arm}: {info['arch']}, {len(info['folds'])} fold models on {device}")
        if models:
            onnx_cfg = load_config(args.onnx_config).values
            files = onnx_eval.parse_files(args.file)
            # The pair model (logits) gets the tile blend, as shipped; the single-date models
            # tile a probability, so they keep the `selection` rule of the gates.
            pair_models = [m for m in models if is_pair_model(m, onnx_cfg)]
            others = [m for m in models if m not in pair_models]
            if args.provider == CUDA_PROVIDER:
                import torch  # noqa: F401 - loads its CUDA and cuDNN libraries for ONNX Runtime
            if args.provider != onnx_eval.CPU_PROVIDER:
                run["onnx_runtime"] = {
                    "provider": args.provider,
                    "version": onnx_eval.ort.__version__,
                }
            for names, rule in ((pair_models, whole_fire), (others, tiling.predict_whole_fire)):
                if names:
                    predictors |= onnx_eval.build_predictors(
                        names,
                        onnx_cfg,
                        data_cfg,
                        train_cfg,
                        weights=args.weights,
                        files=files,
                        norm_stats_path=norm_path,
                        provider=args.provider,
                        threads=args.threads,
                        whole_fire=rule,
                    )
            for name in models:
                entry = onnx_cfg["models"].get(name)
                run["models"][name] = {
                    "sha256": None if entry is None else entry.get("sha256"),
                    "tile_rule": "tile_blend" if name in pair_models else "selection",
                }
        out = Path(args.out)
        fires = select_stacks(finished_stacks(root / "stacks" / split), args.event_id, args.shard)
        if not fires:
            raise ValueError(f"no finished stack in stacks/{split}")
        references = baselines.read_references(root / SPLITS_FILE, split)
        if references is None:
            raise ValueError(f"no splits table at {root / SPLITS_FILE}")
        parts = parts_folder(out, run)
    except ValueError as error:
        print(f"FAILED: {error}")
        return 1

    start = time.perf_counter()
    ids, failed = score_fires(fires, predictors, references, data_cfg, train_cfg, parts)
    table = join_parts(parts, ids, out)
    seconds = time.perf_counter() - start
    print(f"wrote {out} ({len(table)} rows, {len(ids)} fires, {seconds:.0f} s)")
    for name in predictors:
        for pair_name in sorted(set(table["pair"])) if len(table) else []:
            chosen = table[(table["method"] == name) & (table["pair"] == pair_name)]
            stats = evaluate.summarize(chosen.to_dict("records"))
            print(f"{name} [{pair_name}]: {json.dumps(stats)}")

    if args.neg_out:
        neg_root = root / str(neg_cfg["root"])
        try:
            scenes = neg_eval.read_scenes(neg_root / str(neg_cfg["table"]), neg_set)
            # --event-id names fires; the scenes take only the shard.
            stacks = select_stacks(finished_stacks(neg_root / "stacks" / neg_set), [], args.shard)
            if not stacks:
                raise ValueError(f"no finished stack under {neg_root / 'stacks' / neg_set}")
            neg_out = Path(args.neg_out)
            neg_parts = parts_folder(neg_out, run)
            neg_ids, neg_failed = score_scenes(
                stacks, predictors, scenes, data_cfg, train_cfg, neg_parts
            )
        except ValueError as error:
            print(f"FAILED: {error}")
            return 1
        failed |= neg_failed
        neg_table = join_parts(neg_parts, neg_ids, neg_out).assign(set=neg_set)
        neg_table.to_parquet(neg_out, index=False)
        print(f"wrote {neg_out} ({len(neg_table)} rows, {len(neg_ids)} scenes)")
    tiles = {name: p.tiles for name, p in predictors.items() if isinstance(p, ArmPredictor)}
    if tiles:
        print(f"model calls (tiles): {json.dumps(tiles)}")
    if any(onnx_cfg_has_baseline(args, m) for m in models):
        print(onnx_eval.CAVEAT)
    if failed:
        print(f"FAILED: {len(failed)} fires or scenes; submit again to retry them:")
        for name, text in sorted(failed.items()):
            print(f"  {name}: {text}")
        return 1
    return 0


def is_pair_model(name: str, onnx_cfg: Mapping[str, Any]) -> bool:
    """True when `name` is an ONNX pair model of the config (input units `standardized`)."""
    entry = onnx_cfg["models"].get(name)
    return entry is not None and entry["input"]["units"] == onnx_eval.PAIR_UNITS


def onnx_cfg_has_baseline(args: argparse.Namespace, name: str) -> bool:
    """True when `name` is a ready-made baseline of the ONNX config (B6, B7)."""
    models = load_config(args.onnx_config).values["models"]
    return bool(models.get(name, {}).get("baseline"))


# --------------------------------------------------------------------------------- decision


def exact_two_sided_p(k_a: int, k_b: int) -> float:
    """Exact two-sided binomial test of k_a against k_b discordant fires (p = 1/2): the
    probability of a split at least this uneven. 1.0 when there is no discordant fire."""
    n, k = int(k_a) + int(k_b), max(int(k_a), int(k_b))
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(k, n + 1)) / 2.0**n
    return min(1.0, 2.0 * tail)


def pair_column(table: pd.DataFrame, train_cfg: Mapping[str, Any]) -> pd.DataFrame:
    """The table with `pair` as "canonical" or "delay" (onnx_eval writes "pre_near,post_early")."""
    ev = train_cfg["evaluator"]
    names = {
        ",".join(ev["canonical_pair"]): "canonical",
        ",".join(ev["delay_pair"]): "delay",
        "canonical": "canonical",
        "delay": "delay",
    }
    unknown = sorted(set(table["pair"]) - set(names))
    if unknown:
        raise ValueError(f"unknown pair names {unknown}")
    return table.assign(pair=table["pair"].map(names))


def holdout_units(
    references: gpd.GeoDataFrame, data_cfg: Mapping[str, Any], held_aoi: gpd.GeoSeries
) -> pd.Series:
    """Bootstrap group of each hold-out fire: its fold unit by `folds.fold_units`, as
    `folds.build` builds the development units (same `cluster`, perimeters at most
    2 x folds.buffer_m metres apart, or intersecting AOIs; EPSG:5070). `held_aoi` holds the AOI
    footprint of each hold-out fire, indexed by Event_ID (`folds.aoi_footprints`)."""
    fires = references[["Event_ID", "cluster", "split_group", "geometry"]]
    return fold_units(fires, data_cfg, aoi=held_aoi)["unit"]


def independent_subset(
    references: gpd.GeoDataFrame,
    development: gpd.GeoDataFrame,
    held_aoi: gpd.GeoSeries,
    dev_aoi: gpd.GeoSeries,
    data_cfg: Mapping[str, Any],
) -> set[str]:
    """The independent hold-out fires (`verify.holdout_apart`): perimeter more than
    2 x folds.buffer_m metres (exact distance) from every development perimeter, and an AOI that
    intersects no development AOI. All geometries in EPSG:5070 (metres); the AOI series are
    indexed by Event_ID (`folds.aoi_footprints`)."""
    crs = data_cfg["conventions"]["vector_crs"]
    layers = (
        ("hold-out perimeters", references),
        ("development perimeters", development),
        ("hold-out AOIs", held_aoi),
        ("development AOIs", dev_aoi),
    )
    for name, layer in layers:
        if not same_epsg(layer.crs, crs):
            raise ValueError(f"the {name} are in {layer.crs}, not {crs}")
    missing = sorted(set(references["Event_ID"].astype(str)) - set(held_aoi.index)) + sorted(
        set(development["Event_ID"].astype(str)) - set(dev_aoi.index)
    )
    if missing:
        raise ValueError(f"{len(missing)} fires have no AOI: {missing[:5]}")
    held_ids = references["Event_ID"].astype(str).to_list()
    dev_ids = development["Event_ID"].astype(str).to_list()
    apart = holdout_apart(
        references.geometry.to_numpy(),
        development.geometry.to_numpy(),
        held_aoi.reindex(held_ids).to_numpy(),
        dev_aoi.reindex(dev_ids).to_numpy(),
        2.0 * float(data_cfg["folds"]["buffer_m"]),
    )
    return {event_id for event_id, keep in zip(held_ids, apart, strict=True) if keep}


def paired(
    table: pd.DataFrame, a: str, b: str, metric: str, units: pd.Series, ev_cfg, pair="canonical"
) -> dict[str, Any]:
    """Paired bootstrap of metric(a) - metric(b) over the fires both methods scored."""
    left = table.loc[(table["method"] == a) & (table["pair"] == pair), ["Event_ID", metric]]
    right = table.loc[(table["method"] == b) & (table["pair"] == pair), ["Event_ID", metric]]
    merged = left.merge(right, on="Event_ID", suffixes=("_a", "_b"), validate="one_to_one")
    merged = merged.sort_values("Event_ID", kind="stable")
    if merged.empty:
        return {"n": 0}
    va = merged[f"{metric}_a"].to_numpy(dtype=np.float64, na_value=np.nan)
    vb = merged[f"{metric}_b"].to_numpy(dtype=np.float64, na_value=np.nan)
    keep = np.isfinite(va) & np.isfinite(vb)
    groups = merged["Event_ID"].map(units).to_numpy()
    boot = paired_group_bootstrap(va, vb, groups, dict(ev_cfg))
    return {
        "metric": metric,
        "mean_a": float(va[keep].mean()) if keep.any() else math.nan,
        "mean_b": float(vb[keep].mean()) if keep.any() else math.nan,
        **boot,
    }


def empty_test(table: pd.DataFrame, a: str, b: str, pair="canonical") -> dict[str, Any]:
    """Empty predictions of a and b on the fires both scored, the discordant fires and the
    exact two-sided p (`exact_two_sided_p`)."""
    left = table.loc[(table["method"] == a) & (table["pair"] == pair), ["Event_ID", "empty"]]
    right = table.loc[(table["method"] == b) & (table["pair"] == pair), ["Event_ID", "empty"]]
    merged = left.merge(right, on="Event_ID", suffixes=("_a", "_b"), validate="one_to_one")
    ea, eb = merged["empty_a"].astype(bool), merged["empty_b"].astype(bool)
    only_a, only_b = int((ea & ~eb).sum()), int((eb & ~ea).sum())
    return {
        "fires": len(merged),
        "a": int(ea.sum()),
        "b": int(eb.sum()),
        "only_a": only_a,
        "only_b": only_b,
        "only_a_ids": sorted(merged.loc[ea & ~eb, "Event_ID"]),
        "only_b_ids": sorted(merged.loc[eb & ~ea, "Event_ID"]),
        "p_two_sided": exact_two_sided_p(only_a, only_b),
    }


def c33_rule(
    table: pd.DataFrame,
    units: pd.Series,
    holdout_cfg: Mapping[str, Any],
    ev_cfg: Mapping[str, Any],
) -> dict[str, Any]:
    """The hold-out decision: the candidate arm replaces the base arm only if the IoU, ASSD and
    empty checks pass on the canonical pair (and the ENVI check, made outside this code)."""
    a, b = str(holdout_cfg["candidate_arm"]), str(holdout_cfg["base_arm"])
    iou = paired(table, a, b, "iou", units, ev_cfg)
    assd = paired(table, a, b, "assd_m", units, ev_cfg)
    empty = empty_test(table, a, b)
    alpha = float(holdout_cfg["empty_alpha"])
    more_empty = empty["only_a"] > empty["only_b"]
    checks = {
        "iou_ci_low": bool(
            math.isfinite(iou.get("ci_low", math.nan))
            and iou["ci_low"] > float(holdout_cfg["min_iou_diff_ci_low"])
        ),
        "assd_ci_below_0": bool(
            math.isfinite(assd.get("ci_high", math.nan)) and assd["ci_high"] < 0.0
        ),
        "empty_not_significantly_more": bool(not (more_empty and empty["p_two_sided"] < alpha)),
    }
    passed = all(checks.values())
    return {
        "candidate": a,
        "base": b,
        "rule": dict(holdout_cfg),
        "checks": checks,
        "statistical_pass": passed,
        "envi_check": (
            "not made by this command: the candidate must run in ENVI 6.3 within its GPU memory "
            "guidance and finish First Point on CPU and CUDA (on Windows)"
        ),
        "decision": (
            f"replace {b} with {a} if the ENVI check passes"
            if passed
            else f"keep {b}: {a} fails {[k for k, v in checks.items() if not v]}"
        ),
        "iou": iou,
        "assd_m": assd,
        "empty": empty,
    }


def complete_misses(rows: pd.DataFrame) -> int | None:
    """Fires with burn in the scored reference and no true-positive pixel (tp_px 0, fn_px > 0):
    an empty map, or burn mapped only outside the reference. None without pixel counts."""
    if not {"tp_px", "fn_px"} <= set(rows.columns):
        return None
    return int(((rows["tp_px"] == 0) & (rows["fn_px"] > 0)).sum())


def method_summaries(
    table: pd.DataFrame, keep: set[str] | None = None
) -> dict[str, dict[str, Any]]:
    """`evaluate.summarize` per method and pair, over all rows or the fires in `keep`. Each
    entry also has `complete_misses` (from `complete_misses`) and `by_<column>` for every column
    of BREAKDOWNS in the table (ecoregion group, tier, baseline class, platform of the post
    image); a missing value is "none"."""
    out: dict[str, dict[str, Any]] = {}
    rows = table if keep is None else table[table["Event_ID"].isin(keep)]
    columns = [c for c in BREAKDOWNS if c in rows.columns]
    for (method, pair), group in rows.groupby(["method", "pair"], sort=True):
        entry = evaluate.summarize(group.to_dict("records"))
        entry["complete_misses"] = complete_misses(group)
        for column in columns:
            labels = group[column].astype(object).where(group[column].notna(), "none")
            entry[f"by_{column}"] = {
                str(label): evaluate.summarize(part.to_dict("records"))
                for label, part in group.groupby(labels.astype(str), sort=True)
            }
        out.setdefault(str(method), {})[str(pair)] = entry
    return out


def onnx_agreement(table: pd.DataFrame, onnx_name: str, arm: str) -> dict[str, Any]:
    """Agreement of one of our ONNX exports (scored by ONNX Runtime) with its arm scored
    by torch: the arm, rows compared (one per fire and pair), largest |IoU difference|, largest
    |ASSD difference| (m), rows whose empty flag differs (report)."""
    cols = ["Event_ID", "pair", "iou", "assd_m", "empty"]
    left = table.loc[table["method"] == onnx_name, cols]
    right = table.loc[table["method"] == arm, cols]
    merged = left.merge(right, on=["Event_ID", "pair"], suffixes=("_onnx", "_torch"))
    if merged.empty:
        return {"arm": arm, "rows": 0}
    diff_iou = (merged["iou_onnx"] - merged["iou_torch"]).abs()
    diff_assd = (merged["assd_m_onnx"] - merged["assd_m_torch"]).abs()
    return {
        "arm": arm,
        "rows": len(merged),
        "max_abs_iou_diff": float(diff_iou.max(skipna=True)),
        "max_abs_assd_diff_m": float(diff_assd.max(skipna=True)),
        "empty_differs": int((merged["empty_onnx"].astype(bool) != merged["empty_torch"]).sum()),
    }


def decide(
    table: pd.DataFrame,
    neg_table: pd.DataFrame | None,
    references: gpd.GeoDataFrame,
    development: gpd.GeoDataFrame,
    held_aoi: gpd.GeoSeries,
    dev_aoi: gpd.GeoSeries,
    data_cfg: Mapping[str, Any],
    train_cfg: Mapping[str, Any],
    holdout_cfg: Mapping[str, Any],
    staged: int | None = None,
) -> dict[str, Any]:
    """The hold-out decision and the summaries (see the module text). `references` are the
    hold-out rows of the splits table and `development` the development perimeters (EPSG:5070);
    `held_aoi` and `dev_aoi` their AOI footprints indexed by Event_ID; `staged` the number of
    finished hold-out stacks."""
    ev_cfg = train_cfg["evaluator"]
    table = pair_column(table, train_cfg)
    duplicated = table.duplicated(["Event_ID", "method", "pair"])
    if duplicated.any():
        raise ValueError(f"{int(duplicated.sum())} rows repeat a fire, method and pair")
    unknown = sorted(set(table["Event_ID"]) - set(references["Event_ID"]))
    if unknown:
        raise ValueError(f"fires that are not hold-out fires: {unknown[:5]}")
    for arm in (holdout_cfg["base_arm"], holdout_cfg["candidate_arm"]):
        if arm not in set(table["method"]):
            raise ValueError(f"the tables have no rows of {arm}")
    if "split_group" not in table.columns:
        groups = references.set_index("Event_ID")["split_group"]
        table = table.assign(split_group=table["Event_ID"].map(groups))
    units = holdout_units(references, data_cfg, held_aoi)
    far = independent_subset(references, development, held_aoi, dev_aoi, data_cfg)
    scored = set(table["Event_ID"])
    methods = sorted(set(table["method"]))
    arms = [str(holdout_cfg["base_arm"]), str(holdout_cfg["candidate_arm"])]
    comparisons = {
        f"{arm} - {other}": {m: paired(table, arm, other, m, units, ev_cfg) for m in COMPARED}
        | {"empty": empty_test(table, arm, other)}
        for arm in arms
        for other in methods
        if other != arm
    }
    result: dict[str, Any] = {
        "note": NOTE,
        "caveat": onnx_eval.CAVEAT,
        "holdout_fires": {
            "split_rows": len(references),
            "staged": staged,
            "scored": len(scored),
            "not_scored": sorted(set(references["Event_ID"]) - scored),
            "independent": len(far & scored),
            "independent_rule": (
                f"perimeter more than 2 x folds.buffer_m = "
                f"{2.0 * float(data_cfg['folds']['buffer_m']):.0f} m from every development "
                "perimeter and an AOI that intersects no development AOI"
            ),
            "bootstrap_units": int(units.loc[sorted(scored)].nunique()),
        },
        "c33": c33_rule(table, units, holdout_cfg, ev_cfg),
        "c33_independent_report": c33_rule(
            table[table["Event_ID"].isin(far)], units, holdout_cfg, ev_cfg
        )
        if far & scored
        else None,
        "summaries": {"all": method_summaries(table), "independent": method_summaries(table, far)},
        "comparisons": comparisons,
    }
    agreement = {
        name: onnx_agreement(table, name, str(holdout_cfg[role]))
        for name, role in EXPORT_ARMS.items()
        if name in methods
    }
    if agreement:
        result["onnx_agreement"] = agreement
    if neg_table is not None:
        result["no_fire"] = {
            str(method): neg_eval.summary(rows, ev_cfg)
            for method, rows in neg_table.groupby("method", sort=True)
        }
    return result


def _read_tables(values: Sequence[str]) -> pd.DataFrame | None:
    paths = [Path(p) for v in values for p in v.split(",") if p.strip()]
    if not paths:
        return None
    return pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)


def _decide(args: argparse.Namespace) -> int:
    root = data_root(args.root)
    data_cfg, train_cfg = load_config(args.config).values, load_config(args.train_config).values
    inference: Config = load_config(args.inference_config)
    holdout_cfg = inference.values["holdout"]
    split = str(data_cfg["splits"]["holdout_split"])
    try:
        table = _read_tables(args.tables)
        if table is None:
            raise ValueError("give --tables")
        neg_table = _read_tables(args.neg_tables)
        references = baselines.read_references(root / SPLITS_FILE, split)
        if references is None:
            raise ValueError(f"no splits table at {root / SPLITS_FILE}")
        pool = [str(s) for s in data_cfg["folds"]["pool"]]
        development = pd.concat(
            [
                baselines.read_references(root / SPLITS_FILE, s)[["Event_ID", "geometry"]]
                for s in pool
            ]
        )
        development = gpd.GeoDataFrame(development, geometry="geometry", crs=references.crs)
        held_aoi = aoi_footprints(root, references["Event_ID"].astype(str).to_list(), data_cfg)
        dev_aoi = aoi_footprints(root, development["Event_ID"].astype(str).to_list(), data_cfg)
        staged = len(finished_stacks(root / "stacks" / split))
        result = decide(
            table,
            neg_table,
            references,
            development,
            held_aoi,
            dev_aoi,
            data_cfg,
            train_cfg,
            holdout_cfg,
            staged,
        )
    except (ValueError, OSError) as error:  # OSError: a missing splits, grids or table file
        print(f"FAILED: {type(error).__name__}: {error}")
        return 1
    result["inference_config_sha256"] = inference.sha256
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(neg_eval.plain(result), indent=2, allow_nan=False) + "\n")
    c33 = result["c33"]
    fires = result["holdout_fires"]
    print(
        f"hold-out fires: {fires['split_rows']} in the split, {fires['staged']} staged, "
        f"{fires['scored']} scored, {fires['independent']} independent "
        f"({fires['independent_rule']})"
    )
    print(
        f"The hold-out decision uses the {c33['empty']['fires']} fires that both arms scored, of "
        f"{fires['staged']} staged"
    )
    for method, pairs in result["summaries"]["all"].items():
        for pair, s in pairs.items():
            print(
                f"{method:12s} [{pair}] fires {s['fires']} empty {s['empty']} "
                f"complete misses {s['complete_misses']} "
                f"IoU {s['mean_iou']:.4f} ASSD {s['mean_assd_m']:.1f} m"
            )
    iou, assd = c33["iou"], c33["assd_m"]
    nan = math.nan
    print(
        f"Hold-out {c33['candidate']} - {c33['base']}: IoU {iou.get('mean', nan):+.4f} "
        f"[{iou.get('ci_low', nan):+.4f}, {iou.get('ci_high', nan):+.4f}], "
        f"ASSD {assd.get('mean', nan):+.1f} m "
        f"[{assd.get('ci_low', nan):+.1f}, {assd.get('ci_high', nan):+.1f}], "
        f"empty {c33['empty']['a']} vs {c33['empty']['b']} "
        f"(p {c33['empty']['p_two_sided']:.3f})"
    )
    print(f"Hold-out decision checks: {json.dumps(c33['checks'])}")
    print(f"Hold-out decision: {c33['decision']}")
    print(f"wrote {out}")
    return 0


# -------------------------------------------------------------------------------------- CLI


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Hold-out scoring and the hold-out decision.")
    sub = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--root", default=None, help="data root; default: BURNMAP_DATA")
    common.add_argument("--config", default="configs/data_v1.yaml")
    common.add_argument("--train-config", default="configs/train_v1.yaml")
    common.add_argument("--inference-config", default=INFERENCE_CONFIG)
    common.add_argument("--negatives-config", default=NEGATIVES_CONFIG)

    score = sub.add_parser("score", parents=[common], help="score the hold-out fires and scenes")
    score.add_argument("--runs", default=None, help="the runs folder ($RUNS); needed for --arms")
    score.add_argument("--arms", default=None, help="comma list of arms of train_v1.yaml runs")
    score.add_argument("--models", default=None, help="comma list: spectral and ONNX methods")
    score.add_argument("--device", default="cuda", help="torch device of the arms")
    score.add_argument("--weights", default=None, help=f"default: {onnx_eval.WEIGHTS_ENV}")
    score.add_argument("--file", action="append", default=[], metavar="NAME=PATH")
    score.add_argument("--onnx-config", default=onnx_eval.ONNX_CONFIG)
    score.add_argument("--norm-stats", default=None, help=f"default: <root>/{onnx_eval.NORM_STATS}")
    score.add_argument("--event-id", action="append", default=[], help="only these fires/scenes")
    score.add_argument("--shard", default=None, metavar="I/N")
    score.add_argument("--out", required=True, help="fire table (parquet)")
    score.add_argument("--neg-out", default=None, help="no-fire scene table (parquet)")
    score.add_argument(
        "--provider", default=onnx_eval.CPU_PROVIDER, help="ONNX Runtime provider of --models"
    )
    onnx_eval.add_threads_option(score)

    dec = sub.add_parser("decide", parents=[common], help="the hold-out decision and the summaries")
    dec.add_argument("--tables", action="append", default=[], help="comma list of fire tables")
    dec.add_argument("--neg-tables", action="append", default=[], help="no-fire tables")
    dec.add_argument("--out", required=True, help="result file (JSON)")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command == "score":
        args.threads = onnx_eval.threads_from_args(parser, args.threads)
        return _score(args)
    return _decide(args)


if __name__ == "__main__":
    sys.exit(main())
