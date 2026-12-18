"""Checks of the training outputs. No torch.

    uv run python -m burnmap.train.verify --runs "$RUNS" --stage baselines
    uv run python -m burnmap.train.verify --runs "$RUNS" --stage overfit --min-train-iou 0.90
    uv run python -m burnmap.train.verify --runs "$RUNS" --stage gates [--root "$DATA"]

Each stage prints one line per problem and exits 1 when there is a problem. Checks that need
data the command was not given are printed as NOT CHECKED.

- `baselines`: `RUNS/baselines_train.parquet` has the columns of `baselines.run_fire`,
  the methods B1 to B3, one row per fire, method and pair, a canonical row of every method for
  every fire, a finite IoU on every canonical row, a tier, and an EPSG code in the UTM range of
  configs/data_v1.yaml. `RUNS/baselines_onnx_train.parquet` is checked the same way when it
  exists (B6, B7; a missing model is printed). With a data root, the fires are exactly the
  finished stacks of the development splits (`folds.pool`): every one is scored and no other
  fire (no hold-out fire) is.
- `overfit`: `RUNS/overfit/run_log.json` has mode "overfit", overfit fires, a history,
  and a best score (the maximum of `val/<selection.metric>`, the gate IoU on the overfit
  fires) of at least `--min-train-iou`.
- `gates`: every run of an arm (RUNS/<arm>/fold<f>, RUNS/stretch/<arm>/fold<f>) that
  wrote run_log.json has best.ckpt, heldout.parquet and heldout_neg.parquet; seed = the seed of
  its fold; one config hash for every run (the differences of `runs.<arm>.set` are applied in
  memory and recorded as `declared`, which must equal the config); the arch of the config (for
  `arch: parent`, the arch of the R1/R2 winner, the same in every parent arm); training and
  held-out fires = `folds.fold_fires` of its fold (fires without a cached stack are listed in
  `*_missing`); no fire both trained and held out, and no no-fire scene both. The folds table
  (`--folds`, or `<root>/splits/folds_v1.parquet`) is required: without it the stage fails.
  With a data root, every no-fire scene of a run is a `neg_dev` scene of negatives_v1.parquet,
  held-out scenes are of the run's fold and training scenes of other folds. Every scored arm
  has run_log.json in every fold. The gate file lists every arm, decides G1 and G4, and has
  every gate key, the selection and the no-fire part.
"""

import argparse
import json
import math
import os
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from burnmap.config import DATA_ROOT_ENV, load_config
from burnmap.data.folds import fold_fires
from burnmap.train import gates, neg_eval, oof
from burnmap.train.baselines import METHODS as SPECTRAL_METHODS

STAGES = ("baselines", "overfit", "gates")
BASELINES_FILE = "baselines_train.parquet"
ONNX_BASELINES_FILE = "baselines_onnx_train.parquet"
GATE_FILE = "gates_v1.json"
OVERFIT_DIR = "overfit"
RUN_FILES = ("best.ckpt", "heldout.parquet", neg_eval.NEG_FILE)  # every finished fold run
BASELINE_COLUMNS = (
    "Event_ID",
    "method",
    "pair",
    "tier",
    "baseline_class",
    "epsg",
    "pred_acres",
    "threshold",
    "empty",
    "pred_px",
    "pred_area_m2",
    "observable_frac",
    "iou",
    "omission",
    "commission",
)


class Problems(list):
    """Problems found by one stage; `add` prints each one."""

    def add(self, text: str) -> None:
        print(f"FAILED: {text}")
        self.append(text)


def _root(value: str | None) -> Path | None:
    """The data root from --root or BURNMAP_DATA, or None when neither is given."""
    text = value if value is not None else os.environ.get(DATA_ROOT_ENV)
    if not text:
        return None
    path = Path(text)
    if not path.is_dir():
        raise SystemExit(f"Data root does not exist: {path}")
    return path


# ------------------------------------------------------------------------------ baselines


def check_baseline_table(
    table: pd.DataFrame,
    methods: list[str],
    data_cfg: Mapping[str, Any],
    ev_cfg: Mapping[str, Any],
    name: str,
    problems: Problems,
    accepted: list[str] | None,
) -> None:
    """Checks of one baseline table (see the module docstring)."""
    missing = [c for c in BASELINE_COLUMNS if c not in table.columns]
    if missing:
        problems.add(f"{name}: missing columns {missing}")
        return
    canonical = ",".join(ev_cfg["canonical_pair"])
    delay = ",".join(ev_cfg["delay_pair"])
    bad_pairs = sorted(set(table["pair"]) - {canonical, delay})
    if bad_pairs:
        problems.add(f"{name}: unknown pairs {bad_pairs}")
    absent = sorted(set(methods) - set(table["method"]))
    if absent:
        problems.add(f"{name}: methods without a row: {absent}")
    if table.duplicated(["Event_ID", "method", "pair"]).any():
        problems.add(f"{name}: more than one row per fire, method and pair")
    rows = table[table["pair"] == canonical]
    fires = set(table["Event_ID"])
    for method in sorted(set(table["method"])):
        lacking = sorted(fires - set(rows.loc[rows["method"] == method, "Event_ID"]))
        if lacking:
            problems.add(f"{name}: {method} has no canonical row for {lacking[:5]}")
    iou = rows["iou"].to_numpy(dtype=np.float64, na_value=np.nan)
    if not np.isfinite(iou).all():
        problems.add(f"{name}: canonical rows without a finite IoU (no label?)")
    if table["tier"].isna().any():
        problems.add(f"{name}: rows without a tier")
    low, high = (int(v) for v in data_cfg["conventions"]["utm_epsg_range"])
    epsg = table["epsg"].to_numpy()
    if ((epsg < low) | (epsg > high)).any():
        problems.add(f"{name}: EPSG codes outside {low}..{high}")
    if accepted is None:
        print(f"NOT CHECKED: {name} fire coverage (give --root or set {DATA_ROOT_ENV})")
        return
    extra = sorted(fires - set(accepted))
    if extra:
        problems.add(f"{name}: fires that are not finished development stacks: {extra[:5]}")
    unscored = sorted(set(accepted) - fires)
    if unscored:
        problems.add(f"{name}: finished development stacks without a row: {unscored[:5]}")


def stage_baselines(runs: Path, root: Path | None, data_cfg, train_cfg, onnx_cfg) -> Problems:
    problems = Problems()
    ev_cfg = train_cfg["evaluator"]
    pool = [str(s) for s in data_cfg["folds"]["pool"]]
    accepted = oof.accepted_fires(root, pool) if root is not None else None
    path = runs / BASELINES_FILE
    if not path.is_file():
        problems.add(f"{path} does not exist")
    else:
        table = pd.read_parquet(path)
        check_baseline_table(
            table, list(SPECTRAL_METHODS), data_cfg, ev_cfg, path.name, problems, accepted
        )
        print(f"{path.name}: {len(table)} rows, {table['Event_ID'].nunique()} fires")
    onnx_path = runs / ONNX_BASELINES_FILE
    if onnx_path.is_file():
        models = [n for n, e in onnx_cfg["models"].items() if e.get("baseline")]
        table = pd.read_parquet(onnx_path)
        present = [m for m in models if m in set(table["method"])]
        for model in sorted(set(models) - set(present)):
            print(f"note: {onnx_path.name} has no rows for {model}")
        check_baseline_table(table, present, data_cfg, ev_cfg, onnx_path.name, problems, accepted)
        print(f"{onnx_path.name}: {len(table)} rows, models {present}")
    else:
        print(f"note: {onnx_path} does not exist (B6 and B7 not scored)")
    return problems


# -------------------------------------------------------------------------------- overfit


def stage_overfit(runs: Path, min_train_iou: float, train_cfg) -> Problems:
    problems = Problems()
    path = runs / OVERFIT_DIR / gates.RUN_LOG
    if not path.is_file():
        problems.add(f"{path} does not exist")
        return problems
    log = json.loads(path.read_text())
    monitor = f"val/{train_cfg['selection']['metric']}"
    if log.get("mode") != "overfit":
        problems.add(f"{path}: mode is {log.get('mode')!r}, not 'overfit'")
    if not log.get("overfit_ids"):
        problems.add(f"{path}: no overfit fires")
    history = log.get("history") or []
    if not history:
        problems.add(f"{path}: no history")
    best = log.get("best_score")
    if not isinstance(best, int | float) or not math.isfinite(best):
        problems.add(f"{path}: no finite best_score")
        return problems
    values = [row.get(monitor) for row in history]
    finite = [v for v in values if isinstance(v, int | float) and math.isfinite(v)]
    if finite and not math.isclose(max(finite), best, rel_tol=0.0, abs_tol=1e-12):
        problems.add(f"{path}: best_score {best} is not the maximum of {monitor} in the history")
    if best < min_train_iou:
        problems.add(
            f"{path}: best gate IoU on the overfit fires {best:.4f} < --min-train-iou "
            f"{min_train_iou} (failure to memorise the fires means a bug)"
        )
    print(
        f"overfit: {len(log.get('overfit_ids') or [])} fires, {len(history)} epochs, best "
        f"{monitor} {best:.4f} at epoch {log.get('best_epoch')}"
    )
    return problems


# ---------------------------------------------------------------------------------- gates


def _ids(log: Mapping[str, Any], key: str) -> set[str]:
    return {str(i) for i in log.get(key) or []}


def check_run(
    arm: str,
    fold: int,
    folder: Path,
    log: Mapping[str, Any],
    train_cfg: Mapping[str, Any],
    folds: pd.DataFrame | None,
    pool: list[str],
    problems: Problems,
    scenes: pd.DataFrame | None = None,
) -> None:
    """Checks of one finished fold run. `scenes` holds the `neg_dev` rows of the no-fire table
    (Event_ID, fold); with it, every held-out scene is a scene of this fold and every
    training scene a scene of another fold, so no `neg_test` scene is used."""
    where = f"{arm}/fold{fold}"
    for name in RUN_FILES:
        if not (folder / name).is_file():
            problems.add(f"{where}: {name} is missing")
    if log.get("fold") != fold:
        problems.add(f"{where}: run_log fold is {log.get('fold')}")
    seeds = list(train_cfg["seeds"])
    if fold >= len(seeds) or log.get("seed") != seeds[fold]:
        problems.add(f"{where}: seed {log.get('seed')}; the config gives seed f = fold {fold}")
    spec = train_cfg["runs"].get(arm)
    if spec is None:
        problems.add(f"{where}: arm {arm} is not in runs of the training config")
        return
    declared = log.get("declared") or {}
    if declared != (spec.get("set") or {}):
        problems.add(f"{where}: declared differences {declared} != runs.{arm}.set")
    if log.get("run") not in (None, arm):
        problems.add(f"{where}: run_log run is {log.get('run')!r}")
    if spec["arch"] != "parent" and log.get("arch") != spec["arch"]:
        problems.add(f"{where}: arch {log.get('arch')!r}; the config gives {spec['arch']!r}")
    train, held = _ids(log, "train_ids"), _ids(log, "heldout_ids")
    if train & held:
        problems.add(f"{where}: fires both trained and held out: {sorted(train & held)[:5]}")
    neg_train, neg_held = _ids(log, "train_neg_ids"), _ids(log, "heldout_neg_ids")
    if neg_train & neg_held:
        problems.add(f"{where}: no-fire scenes both trained and held out")
    if scenes is not None:
        fold_of = dict(zip(scenes["Event_ID"].astype(str), scenes["fold"], strict=True))
        unknown = sorted((neg_train | neg_held) - set(fold_of))
        if unknown:
            problems.add(f"{where}: no-fire scenes that are not neg_dev scenes: {unknown[:5]}")
        if any(fold_of.get(s) != fold for s in neg_held - set(unknown)):
            problems.add(f"{where}: held-out no-fire scenes of another fold")
        if any(fold_of.get(s) == fold for s in neg_train):
            problems.add(f"{where}: training no-fire scenes of the held-out fold {fold}")
    if folds is None:
        return
    expected_train, expected_held = fold_fires(folds, fold, pool)
    if train | _ids(log, "train_ids_missing") != set(expected_train):
        problems.add(f"{where}: training fires differ from folds.fold_fires of fold {fold}")
    if held | _ids(log, "heldout_ids_missing") != set(expected_held):
        problems.add(f"{where}: held-out fires differ from folds.fold_fires of fold {fold}")


def check_gate_file(path: Path, arm_names: list[str], problems: Problems) -> dict | None:
    if not path.is_file():
        problems.add(f"{path} does not exist")
        return None
    result = json.loads(path.read_text())
    for key in ("arms", "gates", "selection", "no_fire", "r1_r2", "baselines", "best_baseline"):
        if key not in result:
            problems.add(f"{path.name}: no {key!r} entry")
    for key in gates.GATE_FILE_KEYS:
        gate = result.get("gates", {}).get(key)
        if gate is None or "applicable" not in gate or "pass" not in gate:
            problems.add(f"{path.name}: gate {key} is missing or incomplete")
    for key in ("G1", "G4"):
        gate = result.get("gates", {}).get(key, {})
        if not gate.get("applicable") or gate.get("pass") is None:
            problems.add(f"{path.name}: {key} is not decided ({gate.get('reason')})")
    unlisted = sorted(set(arm_names) - set(result.get("arms", {})))
    if unlisted:
        problems.add(f"{path.name}: arms not listed: {unlisted}")
    # A preliminary file is reported, not failed: before the cut-off the gate decisions can
    # still change while an arm adds folds (gates.open_arms).
    if result.get("preliminary"):
        note = (
            result.get("preliminary_note") or f"written before the cut-off {result.get('cutoff')}"
        )
        print(f"note: {path.name} is preliminary: {note}")
    return result


def stage_gates(
    runs: Path,
    root: Path | None,
    folds_path: Path | None,
    gate_path: Path,
    data_cfg,
    train_cfg,
    neg_cfg=None,
) -> Problems:
    problems = Problems()
    pool = [str(s) for s in data_cfg["folds"]["pool"]]
    k = int(data_cfg["folds"]["k"])
    if folds_path is None and root is not None:
        folds_path = root / "splits" / "folds_v1.parquet"
    folds = oof.read_folds(folds_path, pool) if folds_path is not None else None
    if folds is None:
        # This check is required: it is the run-level check for a hold-out fire.
        problems.add(f"no folds table: give --folds or --root, or set {DATA_ROOT_ENV}")
    scenes = None
    if root is not None and neg_cfg is not None:
        table = root / str(neg_cfg["root"]) / str(neg_cfg["table"])
        if table.is_file():
            scenes = neg_eval.read_scenes(table, str(neg_cfg["sets"]["dev"]))
        else:
            print(f"NOT CHECKED: no-fire scene IDs ({table} does not exist)")
    else:
        print("NOT CHECKED: no-fire scene IDs (give --root)")
    arms = oof.arm_folders(runs)
    result = check_gate_file(gate_path, sorted(set(arms) | set(train_cfg["runs"])), problems)
    scored = {n for n, a in (result or {}).get("arms", {}).items() if a.get("scored")}
    hashes: dict[str, str] = {}
    parent_archs: dict[str, str] = {}
    for name, folder in arms.items():
        finished = []
        for fold in oof.started_folds(folder):
            log_path = folder / f"fold{fold}" / gates.RUN_LOG
            if not log_path.is_file():
                if name in scored:
                    problems.add(f"{name}/fold{fold}: the arm is scored but has no run_log.json")
                continue
            log = json.loads(log_path.read_text())
            check_run(
                name, fold, folder / f"fold{fold}", log, train_cfg, folds, pool, problems, scenes
            )
            hashes[f"{name}/fold{fold}"] = str(log.get("config_sha256"))
            spec = train_cfg["runs"].get(name, {})
            if spec.get("arch") == "parent":
                parent_archs[f"{name}/fold{fold}"] = str(log.get("parent") or log.get("arch"))
            finished.append(fold)
        stopped = " (stopped, G8)" if (folder / oof.STOPPED_FILE).is_file() else ""
        print(f"arm {name}: finished folds {finished} of {k}{stopped}")
    if len(set(hashes.values())) > 1:
        problems.add(f"runs with different config hashes: {sorted(set(hashes.values()))}")
    resolved = set(parent_archs.values())
    if len(resolved) > 1:
        problems.add(f"parent arms with different archs: {sorted(resolved)}")
    winner = (result or {}).get("r1_r2", {}).get("winner")
    if resolved and winner is not None:
        expected = train_cfg["runs"][winner]["arch"]
        if resolved != {expected}:
            problems.add(
                f"parent arms use {sorted(resolved)}; the R1/R2 winner {winner} is {expected}"
            )
    if resolved - set(gates.PARENT_ARCHS):
        problems.add(f"parent arch outside {gates.PARENT_ARCHS}: {sorted(resolved)}")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check the training outputs.")
    parser.add_argument("--runs", required=True)
    parser.add_argument("--stage", required=True, choices=STAGES)
    parser.add_argument("--min-train-iou", type=float, default=None, help="stage overfit")
    parser.add_argument("--root", default=None, help=f"data root; default: {DATA_ROOT_ENV}")
    parser.add_argument("--folds", default=None, help="default: <root>/splits/folds_v1.parquet")
    parser.add_argument("--gate-file", default=None, help=f"default: RUNS/{GATE_FILE}")
    parser.add_argument("--config", default="configs/data_v1.yaml")
    parser.add_argument("--train-config", default="configs/train_v1.yaml")
    parser.add_argument("--onnx-config", default="configs/baselines_onnx_v1.yaml")
    parser.add_argument("--negatives-config", default=neg_eval.NEGATIVES_CONFIG)
    args = parser.parse_args(argv)
    runs = Path(args.runs)
    if not runs.is_dir():
        print(f"FAILED: {runs} is not a folder")
        return 1
    data_cfg, train_cfg = load_config(args.config).values, load_config(args.train_config).values
    if args.stage == "baselines":
        onnx_cfg = load_config(args.onnx_config).values
        problems = stage_baselines(runs, _root(args.root), data_cfg, train_cfg, onnx_cfg)
    elif args.stage == "overfit":
        if args.min_train_iou is None:
            parser.error("--stage overfit needs --min-train-iou")
        problems = stage_overfit(runs, args.min_train_iou, train_cfg)
    else:
        gate_path = Path(args.gate_file) if args.gate_file else runs / GATE_FILE
        folds = Path(args.folds) if args.folds else None
        neg_cfg = load_config(args.negatives_config).values
        problems = stage_gates(
            runs, _root(args.root), folds, gate_path, data_cfg, train_cfg, neg_cfg
        )
    print(f"{args.stage}: {'FAILED' if problems else 'OK'} ({len(problems)} problems)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
