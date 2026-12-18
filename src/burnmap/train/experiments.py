"""Experiments without training on the saved fold checkpoints: test-time augmentation and a
CNN + ViT ensemble (config keys `tta.view_sets` and `gates.experiments`).

    uv run python -m burnmap.train.experiments tta --root "$DATA" --runs "$RUNS" \
        --cache "$CACHE" --arm R1 [--view-sets flips,d4] [--folds 0,1,2,3,4] \
        [--device cuda] [--allow-partial]
    uv run python -m burnmap.train.experiments ensemble --root "$DATA" --runs "$RUNS" \
        --cache "$CACHE" --cnn-arm R1 --vit-arm R11 [--base-arm R1] [--folds ...] \
        [--device cuda] [--allow-partial]

Both commands score the held-out fires of each finished fold run again with the scoring of the
training loop (`loop.score_heldout`: whole-fire tiles of the `selection` section, fp32, the gate
evaluator). Only the network changes, so the experiment is the only difference:

- `tta`: `ViewAverage` runs the fold model on each view of a view set and returns the mean
  logit; each view is put back before the mean. One table per view set of `tta.view_sets`
  (default: every set), and the identity table (the view set [identity]) as the base.
- `ensemble`: `MeanLogit` of the CNN fold-f model and the ViT fold-f model (all arms use the
  same folds, so neither model trained on the held-out fires of fold f). The base is the
  identity table of `--base-arm` (default: the CNN arm).

The base is computed by this code in the same run, not read from the stored oof.parquet, so a
difference of card or code path cancels. The identity table is also compared with the stored
held-out tables of the arm: the agreement (fires, largest absolute IoU difference, fires that
differ) goes into the result file. It shows that the code path is the training path. It is a
report, not a pass rule.

Fold models. Fold f of an arm is used only when its run folder RUNS/<arm>/fold<f>
(RUNS/stretch/<arm>/fold<f> for a stretch arm) is finished (`oof.fold_scored`: heldout.parquet
and run_log.json) and holds best.ckpt. The model is built as the export builds a member
(`export.build_members`): the arch of run_log.json, the config with `runs.<arm>.set` applied,
without the fuel head (the head never feeds the burn logit), strict load of the network
weights. A ViT member is built on the pinned base file (SHA-256 checked) and its base must equal
that file bit for bit. An arm with stopped.json (G8) is refused. All models take the same input:
the 12 standardized bands of the cache statistics; a run log that names other statistics is
refused (the ViT remaps the bands inside the model, as in its training run).

Held-out fires of fold f: the fires that `loop.main` scores after training (`loop._fold_lists`:
the fires of fold f in the folds table that the cache holds), each pair that the cache holds. A
fire with a hold-out ignition year (`splits.holdout_years`), a split outside `folds.pool`, an ID
outside the folds table, or a no-fire scene stops the program. Each fire is scored
only by fold models that did not train on it: before any fold is scored,
the held-out list of today must equal `heldout_ids` of the run log of every fold model that
scores it, and no ID of the list may be in its `train_ids`. Otherwise, or when the run log lacks
these keys, the program stops and writes no table.

Outputs. Under RUNS/experiments/<tag>/, with tag identity_<arm>, tta_<set>_<arm> or
ensemble_<cnn>_<vit>: fold<f>/heldout.parquet (the columns of `oof.HELDOUT_COLUMNS`, written by
`loop.write_heldout` under a temporary name and renamed), fold<f>/info.json (written last, the
"finished" mark) and oof.parquet (the folds joined). A fold whose mark matches on MATCH_KEYS
(views, checkpoint SHA-256, held-out IDs, config, cache index and statistics SHA-256) is not
computed again, so the command continues after a stop; any other mark makes the fold be
computed again. The decision of each variant is `gates.experiment_decision` (the rule of `gates
experiment`), written to RUNS/exp_<tag>.json with the arms, the folds, the view set, the device
and the agreement numbers.

Complete and partial results. Every held-out fire must be scored. A result is complete only when
every arm of the comparison has all k folds of the config (`folds.k`) and all of them are used.
Then `complete` is true and the decision keys (`adopt`, `checks`, `iou`, `assd_m`, ...) are at the
top level. Otherwise `complete` is false, `adopt` is false, the file lists the missing folds of
each arm, and the decision on the folds present is under `partial_decision` only: it is never the
result. The exit status is then 1, unless --allow-partial is given (it changes only the status).

Every value comes from configs/train_v1.yaml: view sets, tiling, threshold, evaluator, bootstrap
and the rule value. `tta.enabled` is not read here. Units: inputs are standardized reflectance
(unitless) and logits are unitless; pixel grids are the fire grids (WGS 84 / UTM north,
EPSG:326zz, metres, 30 m pixels); ASSD and HD95 are metres and areas m2 in that CRS.
"""

import argparse
import gc
import json
import os
import sys
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch import Tensor, nn

from burnmap.config import Config, data_root, load_config
from burnmap.train import loop, oof

EXPERIMENTS_DIR = "experiments"  # RUNS/experiments/<tag>/
FOLD_INFO = "info.json"  # RUNS/experiments/<tag>/fold<f>/info.json, written last
JOINED = "oof.parquet"  # RUNS/experiments/<tag>/oof.parquet
RESULT_PREFIX = "exp_"  # RUNS/exp_<tag>.json
IDENTITY = "identity"
CHECKPOINT = f"{loop.BEST_NAME}.ckpt"
WEIGHTS_ENV = "BURNMAP_WEIGHTS"
PARENT = "parent"  # runs.<arm>.arch of the arms built on the R1/R2 winner
SIAMESE_ARCHS = ("fcsiamconc", "fcsiamdiff")  # the archs a parent arm can have
SAME_SECTIONS = ("input", "selection", "threshold", "evaluator")  # equal in every arm compared
# Keys of info.json that must match for a finished fold table to be used again. The config hash
# covers `selection`, `threshold` and `evaluator`; the cache index and statistics hashes cover a
# cache rebuild.
MATCH_KEYS = (
    "views",
    "checkpoints_sha256",
    "heldout_ids",
    "config_sha256",
    "cache_index_sha256",
    "norm_stats_sha256",
)


# ---------------------------------------------------------------------------------- views


def _same(t: Tensor) -> Tensor:
    return t


def _hflip(t: Tensor) -> Tensor:
    return torch.flip(t, dims=(-1,))


def _vflip(t: Tensor) -> Tensor:
    return torch.flip(t, dims=(-2,))


def _rot(k: int) -> Callable[[Tensor], Tensor]:
    def turn(t: Tensor) -> Tensor:
        return torch.rot90(t, k, dims=(-2, -1))

    return turn


def _transpose(t: Tensor) -> Tensor:
    return t.transpose(-2, -1)


def _antitranspose(t: Tensor) -> Tensor:
    return torch.flip(t.transpose(-2, -1), dims=(-2, -1))


# name: (view, inverse, swaps the row and column axes). Row 0 is the north edge of a tile.
# hflip mirrors the columns (east-west), vflip the rows (north-south); rot90 is a quarter turn
# counterclockwise in map view (torch.rot90 from the row axis to the column axis); transpose
# mirrors on the main diagonal, antitranspose on the other diagonal.
VIEWS: dict[str, tuple[Callable[[Tensor], Tensor], Callable[[Tensor], Tensor], bool]] = {
    "identity": (_same, _same, False),
    "hflip": (_hflip, _hflip, False),
    "vflip": (_vflip, _vflip, False),
    "rot90": (_rot(1), _rot(-1), True),
    "rot180": (_rot(2), _rot(-2), False),
    "rot270": (_rot(3), _rot(-3), True),
    "transpose": (_transpose, _transpose, True),
    "antitranspose": (_antitranspose, _antitranspose, True),
}


def check_views(views: Sequence[str]) -> list[str]:
    """The view names as a list; raises ValueError for an empty list, an unknown name or a
    repeated name."""
    names = [str(v) for v in views]
    if not names:
        raise ValueError("a view set needs at least one view")
    unknown = [v for v in names if v not in VIEWS]
    if unknown:
        raise ValueError(f"unknown view names {unknown}; use some of {list(VIEWS)}")
    if len(set(names)) != len(names):
        raise ValueError(f"a view is repeated in {names}")
    return names


def apply_view(name: str, t: Tensor) -> Tensor:
    """View `name` of the last two axes (rows, columns) of `t`."""
    return VIEWS[check_views([name])[0]][0](t)


def invert_view(name: str, t: Tensor) -> Tensor:
    """The inverse of view `name` on the last two axes: invert_view(n, apply_view(n, t)) == t."""
    return VIEWS[check_views([name])[0]][1](t)


class ViewAverage(nn.Module):
    """Mean logit of a model over the views of one view set (test-time augmentation).

    For each view name, the input tiles x (N, 12, H, W), standardized reflectance, both dates,
    get the same geometric view on all 12 channels; the model returns logits (N, 1, H, W); the
    inverse view puts them back; the output is the mean over the views in float32. Because each
    view is put back before the mean, output pixel (r, c) belongs to input pixel (r, c): the
    output is on the input pixel grid, and the affine transform of the fire grid (EPSG:326zz,
    metres) does not change. Views that swap the axes (rot90, rot270, transpose, antitranspose)
    need square tiles (H == W). With the view set [identity] the output is the model output.
    """

    def __init__(self, model: nn.Module, views: Sequence[str]) -> None:
        super().__init__()
        self.model = model
        self.views = tuple(check_views(views))
        self.swaps = [v for v in self.views if VIEWS[v][2]]

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 4:
            raise ValueError(f"expected tiles (N, C, H, W), got shape {tuple(x.shape)}")
        n, _, height, width = x.shape
        if self.swaps and height != width:
            raise ValueError(
                f"the views {self.swaps} swap rows and columns and need square tiles; "
                f"got {height} x {width} px"
            )
        outs = []
        for name in self.views:
            view, inverse, _ = VIEWS[name]
            out = self.model(view(x))
            if not isinstance(out, Tensor):
                raise ValueError("the model must return the logit tensor only (eval mode)")
            back = inverse(out).float()
            if tuple(back.shape) != (n, 1, height, width):
                raise ValueError(
                    f"view {name}: the model returned {tuple(out.shape)}; expected logits "
                    f"(N, 1, H, W) = {(n, 1, height, width)}"
                )
            outs.append(back)
        if len(outs) == 1:
            return outs[0].contiguous()
        return torch.stack(outs).mean(dim=0)


class MeanLogit(nn.Module):
    """Mean of the logits of several models on the same input, float32.

    Each model maps standardized tiles (N, 12, H, W) to logits (N, 1, H, W) on the same pixel
    grid. The mean is `torch.stack(...).mean(0)`, the reduction of the export ensemble
    (`export_spike.MeanEnsemble`).
    """

    def __init__(self, models: Sequence[nn.Module]) -> None:
        super().__init__()
        if not models:
            raise ValueError("MeanLogit needs at least one model")
        self.members = nn.ModuleList(models)

    def forward(self, x: Tensor) -> Tensor:
        outs = []
        for member in self.members:
            out = member(x)
            if not isinstance(out, Tensor):
                raise ValueError("each model must return the logit tensor only (eval mode)")
            outs.append(out.float())
        shapes = {tuple(o.shape) for o in outs}
        if len(shapes) != 1:
            raise ValueError(f"the models return different shapes: {sorted(shapes)}")
        return torch.stack(outs).mean(dim=0)


# ----------------------------------------------------------------------------------- arms


@dataclass
class ArmRuns:
    """The fold runs of one arm: which folds are finished, their run logs and the arch."""

    name: str
    folder: Path
    train_cfg: Config  # the config with the declared differences `runs.<arm>.set`
    finished: list[int]  # finished folds among the requested folds
    missing: dict[int, str]  # every fold of the config (0..k-1) that is not finished -> reason
    logs: dict[int, dict[str, Any]] = field(default_factory=dict)
    arch: str | None = None
    warnings: list[str] = field(default_factory=list)
    _sha: dict[int, str] = field(default_factory=dict)

    def checkpoint(self, fold: int) -> Path:
        return self.folder / f"fold{int(fold)}" / CHECKPOINT

    def checkpoint_sha256(self, fold: int) -> str:
        if fold not in self._sha:
            from burnmap.train.export import file_sha256

            self._sha[fold] = file_sha256(self.checkpoint(fold))
        return self._sha[fold]


def arm_config(base: Config, arm: str) -> Config:
    """The config of `arm`: `runs.<arm>.set` applied in memory (`loop.apply_overrides`); the
    hash stays the hash of the file, as in the run log."""
    runs = base.values["runs"]
    if arm not in runs:
        raise SystemExit(f"arm {arm!r} is not in runs of {base.path}: {sorted(runs)}")
    values = loop.apply_overrides(base.values, dict(runs[arm].get("set") or {}))
    return Config(path=base.path, values=values, sha256=base.sha256)


def arm_folder(runs: Path, arm: str, values: Mapping[str, Any]) -> Path:
    """RUNS/<arm>, or RUNS/stretch/<arm> for a stretch arm."""
    stretch = bool(values["runs"][arm].get("stretch", False))
    return (Path(runs) / oof.STRETCH_DIR if stretch else Path(runs)) / arm


def _missing_reason(folder: Path, fold: int) -> str | None:
    run = folder / f"fold{fold}"
    if not run.is_dir():
        return "no run folder"
    lacking = [
        name
        for name in (loop.HELDOUT_FILE, loop.RUN_LOG_FILE, CHECKPOINT)
        if not (run / name).is_file()
    ]
    if lacking:
        return "no " + ", ".join(lacking)
    if not oof.fold_scored(folder, fold):  # the same rule as the OOF tables and the gates
        return "not finished (oof.fold_scored)"
    return None


def read_fold_log(
    folder: Path, fold: int, arm: str, seeds: Sequence[int], norm_sha256: str
) -> dict[str, Any]:
    """run_log.json of fold run f, after checks: mode "fold", fold f, seed seeds[f], run `arm`
    (when the log names a run) and the statistics file of the cache (when the log names one).
    Raises SystemExit: another input would make the experiment a different model."""
    path = folder / f"fold{fold}" / loop.RUN_LOG_FILE
    log = json.loads(path.read_text())
    if log.get("mode", "fold") != "fold":
        raise SystemExit(f"{path}: mode {log.get('mode')!r}, not a fold run")
    if int(log["fold"]) != int(fold) or int(log["seed"]) != int(seeds[fold]):
        raise SystemExit(f"{path}: fold {log['fold']}, seed {log['seed']}; expected {fold}")
    if log.get("run") is not None and str(log["run"]) != arm:
        raise SystemExit(f"{path}: the run log is for run {log['run']}, not {arm}")
    stats = log.get("norm_stats_sha256")
    if stats is not None and stats != norm_sha256:
        raise SystemExit(
            f"{path}: trained with statistics {stats}; the cache holds {norm_sha256}. The model "
            "would not get the input it trained on"
        )
    return log


def find_arm(
    base: Config, runs: Path, arm: str, folds: Sequence[int], k: int, norm_sha256: str
) -> ArmRuns:
    """The finished fold runs of `arm` among `folds`, with their checked run logs, and the folds
    of the config (0..k-1) that the arm has not finished.

    Raises SystemExit for an arm that is not in `runs`, an arm with stopped.json (G8: listed,
    never scored), or run logs that disagree on the arch or that do not fit the declared arch.
    """
    cfg = arm_config(base, arm)
    folder = arm_folder(runs, arm, cfg.values)
    if (folder / oof.STOPPED_FILE).is_file():
        raise SystemExit(f"arm {arm} was stopped by G8 ({folder / oof.STOPPED_FILE}); not scored")
    seeds = [int(s) for s in cfg.values["seeds"]]
    reasons = {fold: _missing_reason(folder, fold) for fold in range(int(k))}
    finished = [int(f) for f in folds if reasons[int(f)] is None]
    missing = {fold: reason for fold, reason in reasons.items() if reason is not None}
    out = ArmRuns(arm, folder, cfg, finished, missing)
    out.logs = {f: read_fold_log(folder, f, arm, seeds, norm_sha256) for f in finished}
    archs = {str(log["arch"]) for log in out.logs.values()}
    if len(archs) > 1:
        raise SystemExit(f"arm {arm}: the fold runs differ in arch {sorted(archs)}")
    if archs:
        out.arch = archs.pop()
        declared = str(cfg.values["runs"][arm]["arch"])
        if (declared == PARENT and out.arch not in SIAMESE_ARCHS) or (
            declared != PARENT and out.arch != declared
        ):
            raise SystemExit(f"arm {arm} declares arch {declared!r}; its runs used {out.arch!r}")
    for fold, log in out.logs.items():
        if log.get("config_sha256") != base.sha256:
            out.warnings.append(
                f"{arm} fold {fold}: trained with config {log.get('config_sha256')}; the config "
                f"file is {base.sha256} (the agreement numbers show any effect)"
            )
    return out


# ---------------------------------------------------------------------------- held-out fires


def check_development(
    ids: Iterable[str],
    folds_table: pd.DataFrame,
    cache: Any,
    data_cfg: Mapping[str, Any],
    neg_cfg: Mapping[str, Any],
) -> None:
    """Stop the program when an ID to score is not a development fire.

    Each ID must be a cached fire (never a no-fire scene, of `neg_dev` or `neg_test`), a row of
    the folds table with a split in `folds.pool` (never `splits.holdout_split`) and an ignition
    year outside `splits.holdout_years`. Raises SystemExit with the first IDs found.
    """
    from burnmap.train.cache import FIRE

    splits = data_cfg["splits"]
    years = {int(y) for y in splits["holdout_years"]}
    holdout_split = str(splits["holdout_split"])
    pool = {str(s) for s in data_cfg["folds"]["pool"]}
    neg_sets = {str(v) for v in neg_cfg["sets"].values()}
    if holdout_split in pool:
        raise SystemExit(f"STOP: the hold-out split {holdout_split!r} is in folds.pool {pool}")
    rows = folds_table.set_index("Event_ID")
    bad = []
    for event_id in ids:
        entry = cache.events.get(event_id)
        if entry is None:
            bad.append(f"{event_id}: not in the cache")
        elif entry.get("kind") != FIRE or entry.get("set") in neg_sets:
            bad.append(f"{event_id}: a no-fire scene ({entry.get('set') or entry.get('kind')})")
        if event_id not in rows.index:
            bad.append(f"{event_id}: not in the folds table")
            continue
        row = rows.loc[event_id]
        if str(row["split"]) not in pool or str(row["split"]) == holdout_split:
            bad.append(f"{event_id}: split {row['split']!r}")
        if int(row["year"]) in years:
            bad.append(f"{event_id}: hold-out ignition year {int(row['year'])}")
    if bad:
        raise SystemExit(
            "STOP: the held-out list holds IDs that are not development fires; the hold-out "
            "fires and the no-fire scenes are never scored here: " + "; ".join(bad[:5])
        )


def heldout_ids(
    cache: Any,
    folds_table: pd.DataFrame,
    fold: int,
    data_cfg: Mapping[str, Any],
    neg_cfg: Mapping[str, Any],
) -> list[str]:
    """The held-out fires of fold `fold` that `loop.main` scores (`loop._fold_lists`), checked
    with `check_development`."""
    pool = [str(s) for s in data_cfg["folds"]["pool"]]
    held = loop._fold_lists(cache, folds_table, int(fold), pool)["held"]
    check_development(held, folds_table, cache, data_cfg, neg_cfg)
    return held


def check_run_log_lists(arm: ArmRuns, fold: int, held: Sequence[str]) -> None:
    """Stop the program unless the fold model of `arm` never trained on a fire of `held`.

    The run log of fold `fold` must hold `train_ids` and `heldout_ids` (loop.write_run_log); no
    ID of `held` may be in `train_ids`, and the set of `held` must equal `heldout_ids`: a
    folds table or a cache that changed after the run could otherwise give the model a fire it
    trained on (each fire is scored by the fold model that did not train on it). Raises
    SystemExit with up to 5 IDs of each kind.
    """
    log = arm.logs[fold]
    where = f"{arm.name} fold {fold} ({arm.folder / f'fold{fold}' / loop.RUN_LOG_FILE})"
    lacking = [key for key in ("train_ids", "heldout_ids") if key not in log]
    if lacking:
        raise SystemExit(
            f"STOP: {where} has no {', '.join(lacking)}: the held-out fires of the run are not "
            "known, so a fire the model trained on could be scored"
        )
    now = {str(i) for i in held}
    trained = sorted(now & {str(i) for i in log["train_ids"]})
    if trained:
        raise SystemExit(
            f"STOP: {where}: the model trained on {len(trained)} fires of today's held-out list "
            f"(a changed folds table?): {trained[:5]}"
        )
    logged = {str(i) for i in log["heldout_ids"]}
    if now != logged:
        raise SystemExit(
            f"STOP: {where}: today's held-out fires differ from heldout_ids of the run log; "
            f"only today: {sorted(now - logged)[:5]}, only in the run log: "
            f"{sorted(logged - now)[:5]}"
        )


def heldout_fires(
    cache: Any,
    held: Sequence[str],
    folds_table: pd.DataFrame,
    norm: Mapping[str, Sequence[float]],
    values: Mapping[str, Any],
    data_cfg: Mapping[str, Any],
) -> Iterator[dict[str, Any]]:
    """The held-out fire dicts of `loop.main` (its `heldout()`): each fire, each cached pair."""
    from burnmap.train import dataset as ds

    rows = folds_table.set_index("Event_ID")
    for event_id in held:
        for pair in ds.PAIR_KEYS:
            if pair in cache.entry(event_id)["pairs"]:
                row = rows.loc[event_id]
                yield ds.heldout_fire(cache, event_id, pair, row, norm, values, data_cfg)


# ----------------------------------------------------------------------------------- tables


def _no_loss(*_: Any) -> Tensor:
    raise RuntimeError("the experiments do not train")


def score_table(
    network: nn.Module,
    fires: Iterable[dict[str, Any]],
    train_cfg: Config,
    labels_cfg: Mapping[str, Any],
    device: torch.device,
) -> pd.DataFrame:
    """`loop.score_heldout` of `network` (ViewAverage or MeanLogit) on `device`: the same
    module, tiling, fp32 and gate evaluator as the scoring after training."""
    module = loop.BurnmapModule(network, train_cfg, labels_cfg, _no_loss)
    module.to(device)
    return loop.score_heldout(module, fires, train_cfg, labels_cfg)


def _write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    """Write JSON under a temporary name, read it back, then rename it."""
    from burnmap.train.neg_eval import plain

    content = plain(dict(payload))
    part = path.with_name(path.name + ".partial")
    part.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n")
    if json.loads(part.read_text()) != content:
        raise RuntimeError(f"{path}: read-back content differs")
    part.replace(path)
    return path


def table_done(folder: Path, fold: int, expected: Mapping[str, Any]) -> bool:
    """True when fold<f>/heldout.parquet and fold<f>/info.json exist and info.json matches
    `expected` on every key of MATCH_KEYS (views, checkpoint SHA-256, held-out IDs, config,
    cache index and statistics SHA-256). A key missing on either side is no match."""
    from burnmap.train.neg_eval import plain

    run = Path(folder) / f"fold{int(fold)}"
    info, table = run / FOLD_INFO, run / loop.HELDOUT_FILE
    if not (info.is_file() and table.is_file()):
        return False
    stored = json.loads(info.read_text())
    for key in MATCH_KEYS:
        if key not in stored or key not in expected:
            return False
        if stored[key] != json.loads(json.dumps(plain(expected[key]))):
            return False
    return True


def write_fold_table(folder: Path, fold: int, table: pd.DataFrame, info: Mapping[str, Any]) -> Path:
    """fold<f>/heldout.parquet (`loop.write_heldout`), then fold<f>/info.json last."""
    run = Path(folder) / f"fold{int(fold)}"
    run.mkdir(parents=True, exist_ok=True)
    (run / FOLD_INFO).unlink(missing_ok=True)  # the old mark goes first
    path = loop.write_heldout(run, table)
    _write_json(run / FOLD_INFO, info)
    return path


def join_folds(folder: Path, folds: Sequence[int]) -> pd.DataFrame:
    """The fold tables of `folds` joined, sorted by (pair, Event_ID), written to oof.parquet
    under a temporary name."""
    frames = [pd.read_parquet(Path(folder) / f"fold{f}" / loop.HELDOUT_FILE) for f in folds]
    table = pd.concat(frames, ignore_index=True)
    table = table.sort_values(["pair", "Event_ID"], kind="stable").reset_index(drop=True)
    if table.duplicated(["Event_ID", "pair"]).any():
        raise ValueError(f"{folder}: more than one row per fire and pair")
    path = Path(folder) / JOINED
    part = path.with_name(path.name + ".partial")
    table.to_parquet(part, index=False)
    back = pd.read_parquet(part)
    if list(back.columns) != list(table.columns) or len(back) != len(table):
        raise RuntimeError(f"{path}: read-back columns or row count differ")
    part.replace(path)
    return table


def _differ(a: pd.Series, b: pd.Series) -> pd.Series:
    """Element-wise "not equal"; two missing values are equal."""
    both_na = a.isna() & b.isna()
    equal = a.astype(object) == b.astype(object)
    return ~(equal | both_na)


def agreement(new: pd.DataFrame, stored: pd.DataFrame) -> dict[str, Any]:
    """Compare a table of this code with the stored held-out table of the same folds.

    Rows are matched on (Event_ID, pair). Returns the matched rows and fires, the rows that only
    one side has, the largest absolute IoU difference (unitless, over rows where both IoUs are
    finite; rows where only one side has an IoU are counted apart), and the rows and fires where
    any column of `oof.HELDOUT_COLUMNS` differs (exact comparison; two missing values are equal),
    with the count per column. A report, not a pass rule.
    """
    keys = ["Event_ID", "pair"]
    columns = [c for c in oof.HELDOUT_COLUMNS if c not in keys]
    merged = new.merge(stored, on=keys, how="outer", suffixes=("_new", "_stored"), indicator=True)
    both = merged[merged["_merge"] == "both"]
    differ = pd.Series(False, index=both.index)
    by_column = {}
    for column in columns:
        bad = _differ(both[f"{column}_new"], both[f"{column}_stored"])
        if bad.any():
            by_column[column] = int(bad.sum())
        differ |= bad
    iou = (both["iou_new"].astype(float) - both["iou_stored"].astype(float)).abs()
    largest = iou.max(skipna=True) if len(iou) else 0.0
    return {
        "rows": len(both),
        "fires": int(both["Event_ID"].nunique()),
        "only_new": int((merged["_merge"] == "left_only").sum()),
        "only_stored": int((merged["_merge"] == "right_only").sum()),
        "iou_max_abs_diff": float(largest) if pd.notna(largest) else 0.0,
        "iou_one_side_missing": int((both["iou_new"].isna() != both["iou_stored"].isna()).sum()),
        "rows_differ": int(differ.sum()),
        "fires_differ": int(both.loc[differ, "Event_ID"].nunique()),
        "columns_differ": by_column,
    }


def decide(
    name: str,
    base: pd.DataFrame,
    variant: pd.DataFrame,
    folds: Sequence[int],
    train_values: Mapping[str, Any],
) -> dict[str, Any]:
    """`gates.experiment_decision` on the fires of `folds` (variant - base, canonical pair),
    plus the IoU and ASSD comparison of the delay pair as a report (it decides nothing)."""
    from burnmap.train import gates

    ev_cfg, exp_cfg = train_values["evaluator"], train_values["gates"]["experiments"]
    b = base[base["fold"].isin(list(folds))]
    v = variant[variant["fold"].isin(list(folds))]
    result = gates.experiment_decision(name, b, v, ev_cfg, exp_cfg)
    delay: dict[str, Any] = {}
    for metric in ("iou", "assd_m"):
        try:
            delay[metric] = gates.metric_diff(v, b, metric, ev_cfg, pair="delay")
        except ValueError as error:
            delay = {"note": f"no delay-pair comparison: {error}"}
            break
    return {**result, "delay_report": delay}


# ------------------------------------------------------------------------------------ runner


@dataclass
class Context:
    """What every fold of a command shares."""

    base: Config
    data_cfg: dict[str, Any]
    neg_cfg: dict[str, Any]
    labels_cfg: dict[str, Any]
    cache: Any
    norm: dict[str, list[float]]
    norm_sha256: str
    folds_table: pd.DataFrame
    runs: Path
    out: Path
    device: torch.device
    device_name: str
    weights: str | None
    folds: list[int]  # the requested folds
    k: int  # folds.k of the data config: a complete result uses folds 0..k-1
    computed: list[tuple[str, int]] = field(default_factory=list)


def _context(args: argparse.Namespace) -> Context:
    from burnmap.data.folds import FOLDS_FILE
    from burnmap.train.cache import Cache

    base = load_config(args.config)
    data_cfg = load_config(args.data_config).values
    neg_cfg = load_config(args.negatives_config).values
    root = data_root(args.root)
    pool = [str(s) for s in data_cfg["folds"]["pool"]]
    k = int(data_cfg["folds"]["k"])
    if args.folds:
        folds = sorted({int(f) for f in str(args.folds).split(",") if f.strip()})
    else:
        folds = list(range(k))
    bad = [f for f in folds if not 0 <= f < min(k, len(base.values["seeds"]))]
    if not folds or bad:
        raise SystemExit(f"--folds {args.folds!r}: folds must be in 0..{k - 1}")
    table_path = Path(args.folds_table) if args.folds_table else root / "splits" / FOLDS_FILE
    cache = Cache(args.cache)
    norm, norm_sha = cache.norm_stats(int(base.values["input"]["bands_per_date"]))
    name = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit(f"--device {name}: CUDA is not available")
    runs = Path(args.runs)
    if not runs.is_dir():
        raise SystemExit(f"{runs} is not a folder")
    return Context(
        base=base,
        data_cfg=data_cfg,
        neg_cfg=neg_cfg,
        labels_cfg=data_cfg["labels"],
        cache=cache,
        norm=norm,
        norm_sha256=norm_sha,
        folds_table=oof.read_folds(table_path, pool),
        runs=runs,
        out=runs / EXPERIMENTS_DIR,
        device=device,
        device_name=loop.device_name(device),
        weights=args.weights or os.environ.get(WEIGHTS_ENV),
        folds=folds,
        k=k,
    )


def load_network(ctx: Context, arm: ArmRuns, fold: int) -> nn.Module:
    """The fold model of `arm`, built as the export builds a member (`export.build_members`):
    eval mode, no fuel head, strict load; a ViT on the pinned base file. On the CPU."""
    from burnmap.train.export import build_members
    from burnmap.train.model import VIT_ARCH

    if arm.arch is None:
        raise ValueError(f"arm {arm.name} has no finished fold")
    weights = ctx.weights
    if arm.arch == VIT_ARCH and not weights:
        raise SystemExit(f"{arm.name} is a ViT arm: give --weights or {WEIGHTS_ENV}")
    members, _ = build_members(
        arm.arch, arm.train_cfg.values, [arm.checkpoint(fold)], ctx.norm, weights
    )
    return members[0]


def ensure_table(
    ctx: Context,
    tag: str,
    fold: int,
    arms: Sequence[ArmRuns],
    views: Sequence[str],
    held: Sequence[str],
    build: Callable[[], nn.Module],
    train_cfg: Config,
) -> Path:
    """Compute fold `fold` of table `tag` unless a matching table exists; returns its folder.

    `build()` gives the network to score (called only when the table is computed).
    """
    folder = ctx.out / tag
    expected = {  # the keys of MATCH_KEYS
        "views": list(views),
        "checkpoints_sha256": [a.checkpoint_sha256(fold) for a in arms],
        "heldout_ids": list(held),
        "config_sha256": train_cfg.sha256,
        "cache_index_sha256": ctx.cache.index_sha256,
        "norm_stats_sha256": ctx.norm_sha256,
    }
    if set(expected) != set(MATCH_KEYS):
        raise RuntimeError(f"the fold mark must hold {MATCH_KEYS}")
    if table_done(folder, fold, expected):
        print(f"{tag} fold {fold}: the table exists and matches; not computed again")
        return folder
    start = time.monotonic()
    network = build()
    values = train_cfg.values
    fires = heldout_fires(ctx.cache, held, ctx.folds_table, ctx.norm, values, ctx.data_cfg)
    table = score_table(network, fires, train_cfg, ctx.labels_cfg, ctx.device)
    seconds = time.monotonic() - start
    info = {
        "tag": tag,
        "fold": int(fold),
        **expected,
        "arms": [a.name for a in arms],
        "archs": [a.arch for a in arms],
        "checkpoints": [str(a.checkpoint(fold)) for a in arms],
        "rows": len(table),
        "device": ctx.device_name,
        "seconds": seconds,
        "torch": torch.__version__,
    }
    write_fold_table(folder, fold, table, info)
    ctx.computed.append((tag, int(fold)))
    fires_n = table.loc[table["pair"] == "canonical", "Event_ID"].nunique()
    print(
        f"{tag} fold {fold}: {fires_n} fires, {len(table)} rows in {seconds:.0f} s on "
        f"{ctx.device_name}"
    )
    return folder


def _free(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _devices(folder: Path, folds: Sequence[int]) -> list[str]:
    """The cards named by fold<f>/info.json of `folds`."""
    found = set()
    for fold in folds:
        info = folder / f"fold{fold}" / FOLD_INFO
        if info.is_file():
            found.add(str(json.loads(info.read_text()).get("device")))
    return sorted(found)


def stored_table(arm: ArmRuns, folds: Sequence[int]) -> pd.DataFrame:
    """The held-out tables of the arm's own fold runs for `folds`."""
    frames = [pd.read_parquet(oof.heldout_path(arm.folder, f)) for f in folds]
    return pd.concat(frames, ignore_index=True)


def _identity_tag(arm: str) -> str:
    return f"{IDENTITY}_{arm}"


def completeness(ctx: Context, arms: Sequence[ArmRuns], folds: Sequence[int]) -> dict[str, Any]:
    """`complete` is true only when the comparison used every fold of the config (0..k-1), so
    every held-out fire was scored; then no arm misses a fold. Also the folds of the
    config, the requested and used folds, and the unfinished folds of each arm with the reason."""
    config_folds = list(range(ctx.k))
    missing = {a.name: {str(f): r for f, r in sorted(a.missing.items())} for a in arms if a.missing}
    return {
        "complete": list(folds) == config_folds and not missing,
        "folds_of_config": config_folds,
        "folds_requested": list(ctx.folds),
        "folds_used": list(folds),
        "folds_not_used": sorted(set(config_folds) - set(folds)),
        "missing_folds_by_arm": missing,
    }


def _result(
    ctx: Context,
    tag: str,
    base_tag: str,
    base: pd.DataFrame,
    variant: pd.DataFrame,
    folds: Sequence[int],
    arms: Sequence[ArmRuns],
    train_cfg: Config,
    extra: Mapping[str, Any],
) -> bool:
    """Decide, write RUNS/exp_<tag>.json and print one line; returns `complete`.

    A complete result holds the decision keys at the top level. A result that is not complete
    has `adopt` false, and the decision on the folds present only under `partial_decision`.
    """
    decision = decide(tag, base, variant, folds, train_cfg.values)
    state = completeness(ctx, arms, folds)
    if state["complete"]:
        head = dict(decision)
    else:
        head = {
            "experiment": tag,
            "adopt": False,
            "rule": decision["rule"],
            "not_complete": (
                f"folds used {list(folds)} of {state['folds_of_config']}: not every held-out "
                "fire was scored, so nothing is adopted; partial_decision is the rule on the "
                "folds present and is not the result"
            ),
            "partial_decision": decision,
        }
    devices = sorted(set(_devices(ctx.out / base_tag, folds)) | set(_devices(ctx.out / tag, folds)))
    result = {
        **state,
        **extra,
        "device": ctx.device_name,
        "devices_of_tables": devices,
        "tables": {
            "base": str(ctx.out / base_tag / JOINED),
            "variant": str(ctx.out / tag / JOINED),
        },
        "config": str(ctx.base.path),
        "config_sha256": ctx.base.sha256,
        "cache_index_sha256": ctx.cache.index_sha256,
        "norm_stats_sha256": ctx.norm_sha256,
        **head,
    }
    path = ctx.runs / f"{RESULT_PREFIX}{tag}.json"
    _write_json(path, result)
    iou = decision["iou"]
    gain = (
        f"IoU gain {iou['mean']:.4f} [{iou['ci_low']:.4f}, {iou['ci_high']:.4f}] on folds "
        f"{list(folds)}"
    )
    if state["complete"]:
        print(f"{tag}: adopt {decision['adopt']} {decision['checks']}; {gain} -> {path}")
    else:
        print(
            f"{tag}: not complete (folds used {list(folds)} of {state['folds_of_config']}; "
            f"missing {state['missing_folds_by_arm']}): adopt False. Partial decision, not the "
            f"result: adopt {decision['adopt']} {decision['checks']}; {gain} -> {path}"
        )
    return bool(state["complete"])


def run_tta(args: argparse.Namespace) -> int:
    ctx = _context(args)
    sets = {str(k): check_views(v) for k, v in ctx.base.values["tta"]["view_sets"].items()}
    chosen = [s.strip() for s in args.view_sets.split(",") if s.strip()] if args.view_sets else []
    chosen = chosen or list(sets)
    unknown = [s for s in chosen if s not in sets]
    if unknown:
        raise SystemExit(f"--view-sets {unknown} are not in tta.view_sets {sorted(sets)}")
    arm = find_arm(ctx.base, ctx.runs, args.arm, ctx.folds, ctx.k, ctx.norm_sha256)
    folds = arm.finished
    for warning in arm.warnings:
        print(f"WARNING: {warning}")
    for fold, reason in arm.missing.items():
        print(f"{arm.name} fold {fold}: not finished ({reason})")
    if not folds:
        print(f"FAILED: arm {arm.name} has no finished fold among {ctx.folds}")
        return 1
    # Every fold is checked before any fold is scored: a stop leaves no new table.
    held = {fold: fold_heldout(ctx, fold, [arm]) for fold in folds}
    jobs = [(_identity_tag(arm.name), [IDENTITY])]
    jobs += [(f"tta_{s}_{arm.name}", sets[s]) for s in chosen]
    for fold in folds:
        nets: dict[str, nn.Module] = {}  # the fold model, built once for all view sets

        def network(fold: int = fold, nets: dict[str, nn.Module] = nets) -> nn.Module:
            if "net" not in nets:
                nets["net"] = load_network(ctx, arm, fold)
            return nets["net"]

        for tag, views in jobs:
            ensure_table(
                ctx,
                tag,
                fold,
                [arm],
                views,
                held[fold],
                lambda views=views, network=network: ViewAverage(network(), views),
                arm.train_cfg,
            )
        nets.clear()
        _free(ctx.device)

    identity = join_folds(ctx.out / jobs[0][0], folds)
    agree = agreement(identity, stored_table(arm, folds))
    print(
        f"identity of {arm.name} against its stored held-out tables: {agree['fires']} fires, "
        f"largest |IoU difference| {agree['iou_max_abs_diff']:.3g}, {agree['fires_differ']} fires "
        "differ"
    )
    common = {
        "kind": "tta",
        "arms": {"arm": arm.name},
        "archs": {arm.name: arm.arch},
        "allow_partial": bool(args.allow_partial),
        "agreement": {"arm": arm.name, "folds": folds, **agree},
        "heldout_ids_checked_against_run_logs": True,
        "warnings": arm.warnings,
    }
    complete = True
    for (tag, views), name in zip(jobs[1:], chosen, strict=True):
        variant = join_folds(ctx.out / tag, folds)
        extra = {**common, "view_set": name, "views": views}
        complete &= _result(
            ctx, tag, jobs[0][0], identity, variant, folds, [arm], arm.train_cfg, extra
        )
    return _exit(complete, args.allow_partial)


def fold_heldout(ctx: Context, fold: int, arms: Sequence[ArmRuns]) -> list[str]:
    """The held-out fires of fold `fold` (`heldout_ids`, with the development-fire check), checked
    against the run log of the fold model of every arm that scores them
    (`check_run_log_lists`)."""
    held = heldout_ids(ctx.cache, ctx.folds_table, fold, ctx.data_cfg, ctx.neg_cfg)
    for arm in arms:
        check_run_log_lists(arm, fold, held)
    return held


def _exit(complete: bool, allow_partial: bool) -> int:
    """Exit status: 1 for a result that is not complete, unless --allow-partial."""
    if not complete and not allow_partial:
        print(
            "FAILED: not complete: not every fold of the config was used (see above); "
            "nothing is adopted. Give --allow-partial to exit 0 all the same"
        )
        return 1
    return 0


def same_input(arms: Sequence[ArmRuns]) -> None:
    """The models of an ensemble must take the same standardized input and be scored the same
    way: equal `input`, `selection`, `threshold` and `evaluator` in every arm config. (The
    statistics file is checked per run log in `read_fold_log`.) Raises SystemExit."""
    first = arms[0]
    for other in arms[1:]:
        for key in SAME_SECTIONS:
            if first.train_cfg.values[key] != other.train_cfg.values[key]:
                raise SystemExit(
                    f"arms {first.name} and {other.name} differ in `{key}`: the ensemble needs "
                    "one input and one scoring"
                )


def run_ensemble(args: argparse.Namespace) -> int:
    from burnmap.train.model import VIT_ARCH

    if args.cnn_arm == args.vit_arm:
        raise SystemExit("--cnn-arm and --vit-arm must be two arms")
    ctx = _context(args)
    base_name = args.base_arm or args.cnn_arm
    names = list(dict.fromkeys([args.cnn_arm, args.vit_arm, base_name]))
    found = {n: find_arm(ctx.base, ctx.runs, n, ctx.folds, ctx.k, ctx.norm_sha256) for n in names}
    cnn, vit, base = found[args.cnn_arm], found[args.vit_arm], found[base_name]
    same_input([cnn, vit, base])
    warnings = [w for a in found.values() for w in a.warnings]
    if vit.arch is not None and vit.arch != VIT_ARCH:
        warnings.append(f"--vit-arm {vit.name} has arch {vit.arch}, not {VIT_ARCH}")
    for warning in warnings:
        print(f"WARNING: {warning}")
    folds = sorted(set(cnn.finished) & set(vit.finished) & set(base.finished))
    for arm in found.values():
        for fold, reason in arm.missing.items():
            print(f"{arm.name} fold {fold}: not finished ({reason})")
    if not folds:
        print(f"FAILED: no fold among {ctx.folds} is finished for all of {names}")
        return 1
    tag = f"ensemble_{cnn.name}_{vit.name}"
    base_tag = _identity_tag(base.name)
    # Every fold is checked for every fold model before any fold is scored.
    held = {fold: fold_heldout(ctx, fold, list(found.values())) for fold in folds}
    for fold in folds:
        ensure_table(
            ctx,
            base_tag,
            fold,
            [base],
            [IDENTITY],
            held[fold],
            lambda fold=fold: ViewAverage(load_network(ctx, base, fold), [IDENTITY]),
            base.train_cfg,
        )
        _free(ctx.device)
        ensure_table(
            ctx,
            tag,
            fold,
            [cnn, vit],
            [IDENTITY],
            held[fold],
            lambda fold=fold: MeanLogit(
                [load_network(ctx, cnn, fold), load_network(ctx, vit, fold)]
            ),
            cnn.train_cfg,
        )
        _free(ctx.device)

    identity = join_folds(ctx.out / base_tag, folds)
    variant = join_folds(ctx.out / tag, folds)
    agree = agreement(identity, stored_table(base, folds))
    print(
        f"identity of {base.name} against its stored held-out tables: {agree['fires']} fires, "
        f"largest |IoU difference| {agree['iou_max_abs_diff']:.3g}, {agree['fires_differ']} fires "
        "differ"
    )
    extra = {
        "kind": "ensemble",
        "arms": {"cnn": cnn.name, "vit": vit.name, "base": base.name},
        "archs": {a.name: a.arch for a in found.values()},
        "view_set": None,
        "views": [IDENTITY],
        "allow_partial": bool(args.allow_partial),
        "agreement": {"arm": base.name, "folds": folds, **agree},
        "heldout_ids_checked_against_run_logs": True,
        "warnings": warnings,
    }
    arms = list(found.values())
    complete = _result(ctx, tag, base_tag, identity, variant, folds, arms, cnn.train_cfg, extra)
    return _exit(complete, args.allow_partial)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Experiments without training on the saved fold checkpoints."
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("tta", "ensemble"):
        p = sub.add_parser(name)
        p.add_argument("--root", default=None, help="data root; default BURNMAP_DATA")
        p.add_argument("--runs", required=True, help="the runs folder ($RUNS)")
        p.add_argument("--cache", required=True, help="cache folder (burnmap.train.cache)")
        p.add_argument("--folds", default=None, help="comma list of folds; default: all k")
        p.add_argument("--folds-table", default=None, help="default <root>/splits/folds_v1.parquet")
        p.add_argument("--device", default=None, help="torch device; default cuda, else cpu")
        p.add_argument("--allow-partial", action="store_true")
        p.add_argument("--config", default="configs/train_v1.yaml")
        p.add_argument("--data-config", default="configs/data_v1.yaml")
        p.add_argument("--negatives-config", default="configs/negatives_v1.yaml")
        p.add_argument("--weights", default=None, help=f"ViT base folder; default {WEIGHTS_ENV}")
        if name == "tta":
            p.add_argument("--arm", required=True, help="an arm of `runs` in the config")
            p.add_argument("--view-sets", default=None, help="comma list; default every set")
        else:
            p.add_argument("--cnn-arm", required=True)
            p.add_argument("--vit-arm", required=True)
            p.add_argument("--base-arm", default=None, help="default: the CNN arm")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "tta":
        return run_tta(args)
    return run_ensemble(args)


if __name__ == "__main__":
    sys.exit(main())
