"""False positives on no-fire scenes. No torch.

No-fire scenes never enter the mean IoU or the mean ASSD. Each fold run of an arm scores the
held-out `neg_dev` scenes of its fold into

    RUNS/<arm>/fold<f>/heldout_neg.parquet   (RUNS/stretch/<arm>/... for the ViT arms)

with the columns of NEG_COLUMNS: Event_ID, scene_group, fold, pair ("canonical"), scored_px
(pixels whose label is not 255), pred_px (burned pixels after the gate evaluator's
post-processing), fp_px (predicted burned pixels among the scored pixels; every scored pixel of
a no-fire scene is unburned), fp_frac = fp_px / scored_px (NaN when scored_px is 0) and empty.
A fold without a scene writes a file with 0 rows.

The false-positive area fraction is reported per scene group and overall: the mean of fp_frac
over the scenes, with a percentile confidence interval from the bootstrap of
`oof.paired_group_bootstrap` (one group per scene, or per `unit` where the table has one), the
pooled fraction (sum of fp_px / sum of scored_px) and the count of scenes with any false
positive. It decides no gate in v1.

Two commands:

    # A baseline on no-fire stacks, in the same table form (plus `method` and `set`):
    uv run python -m burnmap.train.neg_eval score --root "$DATA" --set neg_dev \
        --methods dnbr42,rbr35,dnbr_otsu,bmb_small --out "$RUNS/baselines_neg_dev.parquet"
    # --threads N: intra-op threads of the ONNX Runtime sessions (onnx_eval.session_options;
    # default SLURM_CPUS_PER_TASK, else the ONNX Runtime default).

    # Join the heldout_neg files of every arm and summarize arms and baseline tables:
    uv run python -m burnmap.train.neg_eval report --runs "$RUNS" \
        --baselines "$RUNS/baselines_neg_dev.parquet" --out "$RUNS/neg_v1.json"

`report` and the gate code read only `neg_dev` rows. `score --set neg_test` is for the hold-out
validation only, after the gates are decided. Pixels are 30 m on the scene grid (scene UTM,
EPSG:326zz); the fractions are unitless.
"""

import argparse
import json
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from burnmap.config import data_root, load_config
from burnmap.data.stage import COMPLETE
from burnmap.train import evaluate, onnx_eval
from burnmap.train.baselines import METHODS as SPECTRAL_METHODS
from burnmap.train.oof import PAIRS, arm_folders, is_stretch, paired_group_bootstrap

NEG_FILE = "heldout_neg.parquet"
NEG_COLUMNS = (
    "Event_ID",
    "scene_group",
    "fold",
    "pair",
    "scored_px",
    "pred_px",
    "fp_px",
    "fp_frac",
    "empty",
)
NEGATIVES_CONFIG = "configs/negatives_v1.yaml"
NOTE = (
    "False-positive area fraction on no-fire scenes: predicted burned pixels / scored "
    "pixels. Never part of the mean IoU or the mean ASSD; it decides no gate in v1."
)


def heldout_neg_path(run_dir: Path, fold: int) -> Path:
    """<run_dir>/fold<f>/heldout_neg.parquet."""
    return Path(run_dir) / f"fold{int(fold)}" / NEG_FILE


def _require(frame: pd.DataFrame, columns: Sequence[str], what: str) -> None:
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ValueError(f"{what}: missing columns {missing}")


def check_neg_table(frame: pd.DataFrame, what: str, fold: int | None = None) -> None:
    """Check the rows of one heldout_neg table (or a baseline table in that form).

    Pixel counts are non-negative integers with fp_px <= scored_px and fp_px <= pred_px;
    fp_frac equals fp_px / scored_px (NaN when scored_px is 0); empty is pred_px == 0; the pair
    is "canonical" or "delay"; one row per scene and pair (per method, where the table has a
    `method` column). With `fold`, every row must have that fold. Raises ValueError.
    """
    _require(frame, NEG_COLUMNS, what)
    if frame.empty:
        return
    bad_pairs = sorted(set(frame["pair"]) - set(PAIRS))
    if bad_pairs:
        raise ValueError(f"{what}: unknown pair names {bad_pairs}; expected {PAIRS}")
    if fold is not None and (frame["fold"] != fold).any():
        raise ValueError(f"{what}: rows with a fold other than {fold}")
    if frame["Event_ID"].isna().any() or frame["scene_group"].isna().any():
        raise ValueError(f"{what}: rows without an Event_ID or a scene_group")
    keys = ["Event_ID", "pair", *(["method"] if "method" in frame.columns else [])]
    duplicated = frame.duplicated(keys)
    if duplicated.any():
        ids = sorted(set(frame["Event_ID"][duplicated]))
        raise ValueError(f"{what}: more than one row per scene and pair: {ids[:5]}")
    counts = frame[["scored_px", "pred_px", "fp_px"]].to_numpy(dtype=np.float64)
    if not np.isfinite(counts).all() or (counts < 0).any() or (counts != np.round(counts)).any():
        raise ValueError(f"{what}: pixel counts must be non-negative integers")
    scored, pred, fp = counts.T
    if (fp > scored).any() or (fp > pred).any():
        raise ValueError(f"{what}: fp_px above scored_px or above pred_px")
    expected = np.divide(fp, scored, out=np.full_like(fp, np.nan), where=scored > 0)
    frac = frame["fp_frac"].to_numpy(dtype=np.float64)
    if not np.allclose(frac, expected, rtol=1e-6, atol=0.0, equal_nan=True):
        raise ValueError(f"{what}: fp_frac is not fp_px / scored_px")
    if (frame["empty"].astype(bool).to_numpy() != (pred == 0)).any():
        raise ValueError(f"{what}: empty is not pred_px == 0")


def read_scenes(path: Path, dev_set: str) -> pd.DataFrame:
    """Rows of the no-fire table (negatives_v1.parquet) with `set` == `dev_set`, no geometry.

    The row filter is applied while reading, so `neg_test` rows are never loaded.
    """
    schema = pq.read_schema(path)
    geo = json.loads(schema.metadata.get(b"geo", b"{}")) if schema.metadata else {}
    columns = [name for name in schema.names if name not in set(geo.get("columns", {}))]
    frame = pq.read_table(path, columns=columns, filters=[("set", "==", dev_set)]).to_pandas()
    _require(frame, ("Event_ID", "scene_group", "set", "fold"), str(path))
    if not (frame["set"] == dev_set).all():
        raise ValueError(f"{path}: the row filter let through sets other than {dev_set!r}")
    return frame


def staged_scenes(root: Path, neg_cfg: Mapping[str, Any], set_name: str) -> set[str]:
    """Event_IDs with a finished no-fire stack: <root>/<neg root>/stacks/<set>/<ID>/.complete."""
    stacks = Path(root) / str(neg_cfg["root"]) / "stacks" / set_name
    return {marker.parent.name for marker in stacks.glob(f"*/{COMPLETE}")}


def assemble_arm(
    run_dir: Path,
    k: int,
    scenes: pd.DataFrame | None = None,
    staged: set[str] | None = None,
) -> pd.DataFrame:
    """Join the heldout_neg files of one arm. `attrs` lists "folds" present and "missing_folds".

    With `scenes` (the `neg_dev` rows of the no-fire table): every row must name a scene of
    that table with the same fold and scene_group. With `staged` too, every staged scene of a
    present fold must have a canonical row. Raises ValueError.
    """
    run_dir, k = Path(run_dir), int(k)
    present = [f for f in range(k) if heldout_neg_path(run_dir, f).is_file()]
    frames = []
    for fold in present:
        path = heldout_neg_path(run_dir, fold)
        frame = pd.read_parquet(path)
        check_neg_table(frame, str(path), fold)
        frames.append(frame)
    table = (
        pd.concat(frames, ignore_index=True)
        if frames
        else pd.DataFrame({column: [] for column in NEG_COLUMNS})
    )
    if scenes is not None and not table.empty:
        lookup = scenes.set_index("Event_ID")
        unknown = sorted(set(table["Event_ID"]) - set(lookup.index))
        if unknown:
            raise ValueError(f"{run_dir}: scenes that are not neg_dev scenes: {unknown[:5]}")
        ref = lookup.loc[table["Event_ID"]]
        if (ref["fold"].to_numpy() != table["fold"].to_numpy()).any():
            raise ValueError(f"{run_dir}: a scene is scored in a fold other than its own")
        if (ref["scene_group"].to_numpy() != table["scene_group"].to_numpy()).any():
            raise ValueError(f"{run_dir}: scene_group differs from the no-fire table")
    if scenes is not None and staged is not None:
        for fold in present:
            expected = set(scenes.loc[scenes["fold"] == fold, "Event_ID"]) & staged
            done = set(
                table.loc[(table["fold"] == fold) & (table["pair"] == "canonical"), "Event_ID"]
            )
            missing = sorted(expected - done)
            if missing:
                raise ValueError(f"{run_dir}: fold {fold} scenes without a row: {missing[:5]}")
    table = table.sort_values(["pair", "Event_ID"], kind="stable").reset_index(drop=True)
    table.attrs = {"folds": present, "missing_folds": [f for f in range(k) if f not in present]}
    return table


def _fp_stats(rows: pd.DataFrame, ev_cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Mean fp_frac with its bootstrap CI, the pooled fraction and counts, for some rows."""
    frac = rows["fp_frac"].to_numpy(dtype=np.float64)
    groups = (rows["unit"] if "unit" in rows.columns else rows["Event_ID"]).to_numpy()
    boot = (
        paired_group_bootstrap(frac, np.zeros_like(frac), groups, ev_cfg)
        if len(rows)
        else {"n": 0, "dropped": 0, "mean": math.nan, "ci_low": math.nan, "ci_high": math.nan}
    )
    scored = float(rows["scored_px"].sum())
    return {
        "scenes": int(len(rows)),
        "n_scored": int(boot["n"]),
        "mean_fp_frac": boot["mean"],
        "ci_low": boot["ci_low"],
        "ci_high": boot["ci_high"],
        "pooled_fp_frac": float(rows["fp_px"].sum()) / scored if scored > 0 else math.nan,
        "scenes_with_fp": int((rows["fp_px"] > 0).sum()),
        "empty": int(rows["empty"].astype(bool).sum()),
    }


def summary(table: pd.DataFrame, ev_cfg: Mapping[str, Any], pair: str = "canonical") -> dict:
    """False-positive fractions of one table (one arm or one method), overall and by scene
    group and fold. `ev_cfg` is train_cfg["evaluator"] (bootstrap B, CI level and seed)."""
    rows = table[table["pair"] == pair].sort_values("Event_ID", kind="stable")
    out: dict[str, Any] = {"pair": pair} | _fp_stats(rows, ev_cfg)
    out["by_scene_group"] = {
        str(key): _fp_stats(group, ev_cfg) for key, group in rows.groupby("scene_group", sort=True)
    }
    out["by_fold"] = {
        str(int(key)): _fp_stats(group, ev_cfg)
        for key, group in rows.groupby("fold", sort=True, dropna=True)
    }
    return out


def compare(a: pd.DataFrame, b: pd.DataFrame, ev_cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Paired bootstrap of fp_frac(a) - fp_frac(b) on the canonical rows of the scenes both
    tables scored (report only)."""
    left = a.loc[a["pair"] == "canonical", ["Event_ID", "fp_frac"]]
    right = b.loc[b["pair"] == "canonical", ["Event_ID", "fp_frac"]]
    merged = left.merge(right, on="Event_ID", suffixes=("_a", "_b"), validate="one_to_one")
    merged = merged.sort_values("Event_ID", kind="stable")
    if merged.empty:
        return {"n": 0}
    return paired_group_bootstrap(
        merged["fp_frac_a"], merged["fp_frac_b"], merged["Event_ID"].to_numpy(), ev_cfg
    )


def score_scene(
    stack_dir: Path,
    predictors: Mapping[str, onnx_eval.Predictor],
    data_cfg: Mapping[str, Any],
    train_cfg: Mapping[str, Any],
    pair: tuple[str, str],
    pair_name: str,
    scene: Mapping[str, Any],
    memo: dict[Any, np.ndarray] | None = None,
) -> list[dict[str, Any]]:
    """Rows of NEG_COLUMNS (plus `method`) for one no-fire stack and every predictor.

    The prediction goes through the gate evaluator's post-processing (`evaluate.postprocess`).
    `scene` holds the scene's Event_ID, scene_group and fold. The stack label must have no
    burned pixel. Pixels are on the scene grid (scene UTM, 30 m).
    """
    data = onnx_eval.load_pair(stack_dir, pair, data_cfg)
    if data.label is None:
        raise ValueError(f"{stack_dir}: a no-fire stack needs label.tif")
    labels = data_cfg["labels"]
    if (data.label == labels["burned"]).any():
        raise ValueError(f"{stack_dir}: a no-fire label holds burned pixels")
    scored = data.label != labels["ignore"]
    memo = {} if memo is None else memo
    rows = []
    for method, predict in predictors.items():
        pred, _ = predict(data.pre, data.post, data.observable, roles=pair, memo=memo)
        mask = evaluate.postprocess(pred, data.observable, train_cfg["evaluator"])
        n_scored, fp = int(scored.sum()), int((mask & scored).sum())
        rows.append(
            {
                "Event_ID": str(scene["Event_ID"]),
                "scene_group": str(scene["scene_group"]),
                "fold": scene.get("fold"),
                "pair": pair_name,
                "scored_px": n_scored,
                "pred_px": int(mask.sum()),
                "fp_px": fp,
                "fp_frac": fp / n_scored if n_scored else math.nan,
                "empty": bool(not mask.any()),
                "method": method,
            }
        )
    return rows


def _score(args: argparse.Namespace) -> int:
    root = data_root(args.root)
    data_cfg, train_cfg = load_config(args.config).values, load_config(args.train_config).values
    neg_cfg = load_config(args.negatives_config).values
    sets = [str(v) for v in neg_cfg["sets"].values()]
    if args.set not in sets:
        print(f"FAILED: --set {args.set!r}; choose from {sets}")
        return 1
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    spectral = [m for m in methods if m in SPECTRAL_METHODS]
    models = [m for m in methods if m not in SPECTRAL_METHODS]
    try:
        predictors: dict[str, onnx_eval.Predictor] = {
            m: onnx_eval.spectral_predictor(m, data_cfg, train_cfg) for m in spectral
        }
        if models:
            onnx_cfg = load_config(args.onnx_config).values
            predictors |= onnx_eval.build_predictors(
                models,
                onnx_cfg,
                data_cfg,
                train_cfg,
                weights=args.weights,
                files=onnx_eval.parse_files(args.file),
                norm_stats_path=Path(args.norm_stats or root / onnx_eval.NORM_STATS),
                allow_unpinned=args.allow_unpinned,
                threads=args.threads,
            )
    except ValueError as error:
        print(f"FAILED: {error}")
        return 1
    predictors = {m: predictors[m] for m in methods}
    neg_root = root / str(neg_cfg["root"])
    table_path = neg_root / str(neg_cfg["table"])
    scenes = read_scenes(table_path, args.set).set_index("Event_ID")
    stacks = sorted(p.parent for p in (neg_root / "stacks" / args.set).glob(f"*/{COMPLETE}"))
    if not stacks:
        print(f"FAILED: no finished stack under {neg_root / 'stacks' / args.set}")
        return 1
    unknown = sorted({s.name for s in stacks} - set(scenes.index))
    if unknown:
        print(f"FAILED: stacks that are not {args.set} scenes of {table_path}: {unknown[:5]}")
        return 1
    pair = tuple(train_cfg["evaluator"]["canonical_pair"])
    rows = []
    for stack_dir in stacks:
        scene = scenes.loc[stack_dir.name]
        record = {"Event_ID": stack_dir.name, "scene_group": scene["scene_group"]}
        record["fold"] = None if pd.isna(scene["fold"]) else int(scene["fold"])
        rows += score_scene(stack_dir, predictors, data_cfg, train_cfg, pair, "canonical", record)
    table = pd.DataFrame(rows).assign(set=args.set)
    check_neg_table(table, "scored table")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out, index=False)
    ev_cfg = train_cfg["evaluator"]
    for method in methods:
        stats = summary(table[table["method"] == method], ev_cfg)
        print(f"{method}: {stats['scenes']} scenes, mean fp_frac {stats['mean_fp_frac']:.5f}")
    print(f"wrote {out} ({len(table)} rows)")
    return 0


def report(
    runs: Path,
    baseline_tables: Sequence[pd.DataFrame],
    k: int,
    ev_cfg: Mapping[str, Any],
    dev_set: str,
    scenes: pd.DataFrame | None = None,
    staged: set[str] | None = None,
) -> dict[str, Any]:
    """The no-fire part of the gate file: every arm under `runs` (with its folds) and every
    method of the baseline tables. Baseline rows must all be of `dev_set`."""
    out: dict[str, Any] = {"note": NOTE, "set": dev_set, "arms": {}, "baselines": {}}
    for name, folder in arm_folders(runs).items():
        table = assemble_arm(folder, k, scenes, staged)
        entry = {
            "stretch": is_stretch(folder),
            "folds": table.attrs["folds"],
            "missing_folds": table.attrs["missing_folds"],
        }
        out["arms"][name] = entry | (summary(table, ev_cfg) if len(table) else {"scenes": 0})
    for table in baseline_tables:
        _require(table, ("method", "set"), "a baseline no-fire table")
        if (table["set"] != dev_set).any():
            raise ValueError(f"a baseline no-fire table holds rows of a set other than {dev_set}")
        check_neg_table(table, "a baseline no-fire table")
        for method, rows in table.groupby("method", sort=True):
            if method in out["baselines"]:
                raise ValueError(f"method {method} is in two baseline no-fire tables")
            out["baselines"][str(method)] = summary(rows, ev_cfg)
    return out


def plain(value: Any) -> Any:
    """JSON-safe copy: numpy scalars to Python, non-finite floats to None, paths to str."""
    if isinstance(value, Mapping):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple | set):
        items = sorted(value) if isinstance(value, set) else value
        return [plain(v) for v in items]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def _report(args: argparse.Namespace) -> int:
    data_cfg, train_cfg = load_config(args.config).values, load_config(args.train_config).values
    neg_cfg = load_config(args.negatives_config).values
    dev_set = str(neg_cfg["sets"]["dev"])
    scenes = staged = None
    if args.root:
        root = data_root(args.root)
        scenes = read_scenes(root / str(neg_cfg["root"]) / str(neg_cfg["table"]), dev_set)
        staged = staged_scenes(root, neg_cfg, dev_set)
    paths = [Path(p) for v in args.baselines for p in v.split(",") if p.strip()]
    try:
        result = report(
            Path(args.runs),
            [pd.read_parquet(p) for p in paths],
            int(data_cfg["folds"]["k"]),
            train_cfg["evaluator"],
            dev_set,
            scenes,
            staged,
        )
    except ValueError as error:
        print(f"FAILED: {error}")
        return 1
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(plain(result), indent=2, allow_nan=False) + "\n")
    for kind in ("arms", "baselines"):
        for name, stats in result[kind].items():
            print(
                f"{kind[:-1]} {name}: {stats.get('scenes', 0)} scenes, mean fp_frac "
                f"{stats.get('mean_fp_frac', math.nan):.5f}"
            )
    print(f"wrote {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="False positives on no-fire scenes.")
    sub = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", default="configs/data_v1.yaml")
    common.add_argument("--train-config", default="configs/train_v1.yaml")
    common.add_argument("--negatives-config", default=NEGATIVES_CONFIG)

    score = sub.add_parser("score", parents=[common], help="score methods on no-fire stacks")
    score.add_argument("--root", default=None, help="data root; default: BURNMAP_DATA")
    score.add_argument("--set", required=True, help="neg_dev (gates) or neg_test (hold-out only)")
    score.add_argument("--methods", required=True, help="spectral methods and ONNX model names")
    score.add_argument("--out", required=True)
    score.add_argument("--onnx-config", default=onnx_eval.ONNX_CONFIG)
    score.add_argument("--weights", default=None)
    score.add_argument("--file", action="append", default=[], metavar="NAME=PATH")
    score.add_argument("--norm-stats", default=None)
    score.add_argument("--allow-unpinned", action="store_true")
    onnx_eval.add_threads_option(score)

    rep = sub.add_parser("report", parents=[common], help="summarize arms and baselines")
    rep.add_argument("--runs", required=True)
    rep.add_argument("--baselines", action="append", default=[], help="comma list of tables")
    rep.add_argument("--root", default=None, help="data root: check the rows against the table")
    rep.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if args.command == "score":
        args.threads = onnx_eval.threads_from_args(score, args.threads)
        return _score(args)
    return _report(args)


if __name__ == "__main__":
    sys.exit(main())
