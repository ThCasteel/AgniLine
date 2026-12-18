"""Out-of-fold (OOF) tables and the grouped paired bootstrap.

No torch. Run-directory convention:

    RUNS/<arm>/fold<f>/heldout.parquet   one row per held-out fire of fold f and per pair
    RUNS/<arm>/oof.parquet               the OOF table of the arm (written here)
    RUNS/stretch/<arm>/...               the same layout for the ViT arms; such an arm is
                                         read only when all k folds are scored, and never when it
                                         holds stopped.json (a G8 stop)

Columns of `heldout.parquet`: Event_ID, cluster, unit, split_group, year, tier ("s2l2a" or
"hls", from meta.json), baseline_class (as in `baselines.pair_baseline_class`: "lt04", "ge04",
"ge04,lt04", or None when the pair has no Sentinel-2 baseline), fold, pair ("canonical" or
"delay"), ref_area_m2 (area of the reference perimeter in the fire UTM CRS, EPSG:326zz, in
m2), and the metric keys of `evaluate.evaluate_fire` (empty, pred_px, pred_area_m2,
observable_frac, iou, omission, commission, tp_px, fp_px, fn_px, assd_m, hd95_m). Distances are
metres and areas m2, both in the fire UTM CRS.

Every accepted development fire (a `.complete` stack under stacks/<split>/, split in the pool)
is scored once, by the fold model that did not train on it. Fires that the staging rejected have
no stack; they are reported, not scored. The gates compare arms on these scores with a paired
bootstrap that resamples whole groups: the `cluster` of the folds table or the fold `unit`
(evaluator.bootstrap.unit). Fires of one group share a fold and their errors are correlated.
OOF scores are optimistic and are never reported as the accuracy of the shipped ensemble.

Split values: `train` holds the development fires; `test` holds the hold-out fires
(ignition year 2022). Hold-out rows are never read: the folds table is read with a row filter on
the pool, and a held-out row with a hold-out ID or a hold-out year is an error. A no-fire scene
is not in the folds table, so its ID in a held-out table is an error too: no-fire scores
live in heldout_neg.parquet (`burnmap.train.neg_eval`) and never enter an OOF table.

    uv run python -m burnmap.train.oof --root "$DATA" --runs "$RUNS" \
        --folds "$DATA/splits/folds_v1.parquet" [--allow-partial R3]

Fold sizes: folds.size_tolerance is 0.20. The per-fold results are in oof.summary (by_fold)
and in the gate file (by fold).
"""

import argparse
import json
import re
import sys
from collections.abc import Collection, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from burnmap.config import data_root, load_config
from burnmap.data.stage import COMPLETE
from burnmap.train.evaluate import summarize

PAIRS = ("canonical", "delay")
ID_COLUMNS = (
    "Event_ID",
    "cluster",
    "unit",
    "split_group",
    "year",
    "tier",
    "baseline_class",
    "fold",
    "pair",
)
METRIC_COLUMNS = (
    "empty",
    "pred_px",
    "pred_area_m2",
    "observable_frac",
    "iou",
    "omission",
    "commission",
    "tp_px",
    "fp_px",
    "fn_px",
    "assd_m",
    "hd95_m",
)
HELDOUT_COLUMNS = (*ID_COLUMNS, "ref_area_m2", *METRIC_COLUMNS)
FOLDS_COLUMNS = ("Event_ID", "cluster", "unit", "split_group", "split", "year", "fold")
CHECKED_COLUMNS = ("cluster", "unit", "split_group", "year")  # must agree with the folds table
PAIRED_COLUMNS = ("cluster", "unit", "fold", "year")
BREAKDOWNS = ("fold", "split_group", "year", "tier", "baseline_class")
GROUP_UNITS = {"cluster": "cluster", "fold_unit": "unit"}
NOTE = (
    "OOF scores are optimistic: the configuration was chosen and each fold model was "
    "early-stopped on these same fires. They are not the accuracy of the shipped fold "
    "ensemble; only the hold-out fires (split test, ignition year 2022) give unbiased numbers."
)
STRETCH_DIR = "stretch"  # RUNS/stretch/<arm>: the ViT arms
STOPPED_FILE = "stopped.json"  # written by a G8 stop; the arm is listed, not scored
RUN_LOG_FILE = "run_log.json"  # written last by a fold run (loop.RUN_LOG_FILE)
_FOLD_DIR = re.compile(r"fold(\d+)")


def heldout_path(run_dir: Path, fold: int) -> Path:
    """Path of the held-out table of one fold run: <run_dir>/fold<f>/heldout.parquet."""
    return Path(run_dir) / f"fold{int(fold)}" / "heldout.parquet"


def fold_scored(run_dir: Path, fold: int) -> bool:
    """True when fold run f finished: its held-out table AND its run_log.json exist. The loop
    writes run_log.json last, so a run killed while it scored its fires is not counted."""
    return (
        heldout_path(run_dir, fold).is_file()
        and (Path(run_dir) / f"fold{int(fold)}" / RUN_LOG_FILE).is_file()
    )


def _require(frame: pd.DataFrame, columns: Sequence[str], what: str) -> None:
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ValueError(f"{what}: missing columns {missing}")


def _differs(left: Any, right: Any) -> np.ndarray:
    """Element-wise "not equal"; two missing values are equal."""
    lhs, rhs = np.asarray(left, dtype=object), np.asarray(right, dtype=object)
    lna, rna = pd.isna(lhs), pd.isna(rhs)
    out = np.asarray(lna != rna, dtype=bool)
    both = ~lna & ~rna
    out[both] = np.asarray(lhs[both] != rhs[both], dtype=bool)
    return out


def _check_fold(
    frame: pd.DataFrame,
    fold: int,
    lookup: pd.DataFrame,
    pool: list[str],
    accepted: set[str],
    path: Path,
    holdout_years: set[int],
) -> None:
    """Check one held-out table against the folds table and the accepted fires.

    Raises ValueError.
    """
    _require(frame, HELDOUT_COLUMNS, str(path))
    bad_pairs = sorted(set(frame["pair"]) - set(PAIRS))
    if bad_pairs:
        raise ValueError(f"{path}: unknown pair names {bad_pairs}; expected {PAIRS}")
    if (frame["fold"] != fold).any():
        raise ValueError(f"{path}: rows with a fold other than {fold}")
    unknown = sorted(set(frame["Event_ID"]) - set(lookup.index))
    if unknown:
        raise ValueError(
            f"{path}: Event_IDs not in the folds table (a hold-out fire or a no-fire scene "
            f"never enters an OOF table): {unknown[:5]}"
        )
    ref = lookup.loc[frame["Event_ID"]]
    outside = sorted(set(ref.index[~ref["split"].isin(pool)]))
    if outside:
        raise ValueError(f"{path}: Event_IDs whose split is not in the pool {pool}: {outside[:5]}")
    in_holdout = frame["year"].isin(holdout_years)
    if in_holdout.any():
        ids = sorted(set(frame["Event_ID"][in_holdout]))
        raise ValueError(
            f"{path}: rows with a hold-out ignition year {sorted(holdout_years)}: {ids[:5]}"
        )
    wrong = sorted(set(ref.index[ref["fold"].to_numpy() != fold]))
    if wrong:
        raise ValueError(f"{path}: Event_IDs of another fold in the folds table: {wrong[:5]}")
    rejected = sorted(set(frame["Event_ID"]) - accepted)
    if rejected:
        raise ValueError(f"{path}: rows for fires without a .complete stack: {rejected[:5]}")
    for column in CHECKED_COLUMNS:
        bad = _differs(frame[column], ref[column])
        if bad.any():
            ids = sorted(set(frame["Event_ID"][bad]))
            raise ValueError(f"{path}: {column} differs from the folds table for {ids[:5]}")
    no_tier = frame["tier"].isna()
    if no_tier.any():
        raise ValueError(f"{path}: rows without a tier: {sorted(set(frame['Event_ID'][no_tier]))}")
    duplicated = frame.duplicated(["Event_ID", "pair"])
    if duplicated.any():
        ids = sorted(set(frame["Event_ID"][duplicated]))
        raise ValueError(f"{path}: more than one row per fire and pair: {ids[:5]}")
    in_fold = lookup.index[(lookup["fold"] == fold) & lookup["split"].isin(pool)]
    expected = set(in_fold) & accepted
    scored = set(frame.loc[frame["pair"] == "canonical", "Event_ID"])
    missing = sorted(expected - scored)
    if missing:
        raise ValueError(f"{path}: fires of fold {fold} without a canonical row: {missing[:5]}")


def assemble(
    run_dir: Path,
    folds: pd.DataFrame,
    pool: Sequence[str],
    k: int,
    accepted: Collection[str],
    holdout_years: Collection[int] = (),
) -> pd.DataFrame:
    """Join the held-out tables of one arm into its OOF table.

    `folds` is the folds table (columns of FOLDS_COLUMNS; cluster, unit, split_group and year
    of every row must agree with it). `pool` and `k` come from data_cfg["folds"]. `accepted`
    holds the Event_IDs with a `.complete` stack (`accepted_fires`). `holdout_years` is
    data_cfg["splits"]["holdout_years"]: a pool row of the folds table or a held-out row
    with such an ignition year raises ValueError. Every row must name an
    accepted fire of the folds table whose split is in `pool` and whose fold is the fold of
    its file. The canonical pair has exactly one row per accepted fire of every present fold;
    the delay pair at most one. Pool fires of the folds table that are not accepted (staging
    rejections) are not scored: they are printed and listed in `attrs["rejected"]`. An accepted
    fire that is not a pool fire of the folds table raises ValueError. A fold without a
    finished run (held-out file and run_log.json, `fold_scored`) is allowed here (the G4
    rule decides on finished folds): it is printed and listed in `attrs["missing_folds"]`.
    `attrs["folds"]` lists the present folds. Rows are sorted by (pair, Event_ID). Raises
    ValueError on any other gap.
    """
    if isinstance(accepted, str):
        raise TypeError("accepted must be a collection of Event_IDs, not one string")
    run_dir, pool, k = Path(run_dir), [str(s) for s in pool], int(k)
    accepted = {str(e) for e in accepted}
    _require(folds, FOLDS_COLUMNS, "the folds table")
    if folds["Event_ID"].duplicated().any():
        raise ValueError("the folds table has duplicate Event_IDs")
    years = {int(y) for y in holdout_years}
    in_pool = folds["split"].isin(pool)
    leaked = sorted(folds.loc[in_pool & folds["year"].isin(years), "Event_ID"].astype(str))
    if leaked:
        raise ValueError(
            f"the folds table holds pool fires with a hold-out ignition year {sorted(years)}: "
            f"{leaked[:5]}"
        )
    pool_ids = set(folds.loc[in_pool, "Event_ID"].astype(str))
    unfolded = sorted(accepted - pool_ids)
    if unfolded:
        raise ValueError(
            f"accepted fires that are not pool fires of the folds table: {unfolded[:5]}"
        )
    rejected = sorted(pool_ids - accepted)
    found = [_FOLD_DIR.fullmatch(p.parent.name) for p in run_dir.glob("fold*/heldout.parquet")]
    outside = sorted(int(m.group(1)) for m in found if m and int(m.group(1)) >= k)
    if outside:
        raise ValueError(f"{run_dir}: held-out files for folds {outside}, but k = {k}")
    present = [f for f in range(k) if fold_scored(run_dir, f)]
    missing = [f for f in range(k) if f not in present]
    if not present:
        raise ValueError(
            f"{run_dir}: no finished fold run (heldout.parquet and run_log.json) for f in "
            f"0..{k - 1}"
        )

    lookup = folds.set_index("Event_ID")
    frames = []
    for fold in present:
        path = heldout_path(run_dir, fold)
        frame = pd.read_parquet(path)
        _check_fold(frame, fold, lookup, pool, accepted, path, years)
        frames.append(frame)
    oof = pd.concat(frames, ignore_index=True)
    oof = oof.sort_values(["pair", "Event_ID"], kind="stable").reset_index(drop=True)
    oof.attrs = {"folds": present, "missing_folds": missing, "rejected": rejected}
    note = f"; folds missing {missing} (decide on the finished folds)" if missing else ""
    if rejected:
        note += f"; {len(rejected)} rejected fires (no .complete stack) not scored: {rejected}"
    print(f"{run_dir}: folds present {present}{note}")
    return oof


def write_oof(run_dir: Path, oof: pd.DataFrame) -> Path:
    """Write <run_dir>/oof.parquet (plain parquet), read it back and check rows and columns."""
    path = Path(run_dir) / "oof.parquet"
    oof.to_parquet(path, index=False)
    back = pd.read_parquet(path)
    if list(back.columns) != list(oof.columns) or len(back) != len(oof):
        raise RuntimeError(f"{path}: read-back columns or row count differ")
    if back["Event_ID"].tolist() != oof["Event_ID"].tolist():
        raise RuntimeError(f"{path}: read-back Event_IDs differ")
    if back["pair"].tolist() != oof["pair"].tolist():
        raise RuntimeError(f"{path}: read-back pairs differ")
    return path


def group_column(ev_cfg: dict[str, Any]) -> str:
    """Column that the bootstrap resamples: "cluster" for the spatial cluster, "unit" for the
    fold unit. `ev_cfg` is train_cfg["evaluator"]."""
    unit = ev_cfg["bootstrap"]["unit"]
    if unit not in GROUP_UNITS:
        raise ValueError(f"evaluator.bootstrap.unit {unit!r}; expected one of {list(GROUP_UNITS)}")
    return GROUP_UNITS[unit]


def paired_group_bootstrap(
    a: np.ndarray, b: np.ndarray, groups: np.ndarray, ev_cfg: dict[str, Any]
) -> dict[str, float]:
    """Mean of a - b over fires with a percentile confidence interval; groups are resampled.

    `a`, `b` and `groups` hold one value per fire in the same order; the caller sorts the fires
    by Event_ID first. Fires where a or b is NaN are left out and counted in "dropped". One
    resample draws as many groups as there are, with replacement; its statistic is the mean of
    a - b over all fires of the drawn groups. Groups are taken in sorted label order, so the
    result is deterministic for a given seed. `ev_cfg` is train_cfg["evaluator"]: B, the CI
    level and the seed come from its "bootstrap" entry. With one fire per group this is the
    fire-level `evaluate.paired_bootstrap`.
    """
    boot = ev_cfg["bootstrap"]
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    groups = np.asarray(groups)
    if not (a.ndim == 1 and a.shape == b.shape == groups.shape):
        raise ValueError("a, b and groups must be 1-D and of the same length")
    if pd.isna(groups).any():
        raise ValueError("a group label is missing")
    keep = np.isfinite(a) & np.isfinite(b)
    dropped = int((~keep).sum())
    diff = a[keep] - b[keep]
    if diff.size == 0:
        nan = float("nan")
        return {"n": 0, "dropped": dropped, "mean": nan, "ci_low": nan, "ci_high": nan} | {
            "n_groups": 0
        }
    codes, labels = pd.factorize(groups[keep], sort=True)
    count = len(labels)
    sums = np.bincount(codes, weights=diff, minlength=count)
    sizes = np.bincount(codes, minlength=count).astype(np.float64)
    rng = np.random.default_rng(int(boot["seed"]))
    draws = rng.integers(0, count, size=(int(boot["n"]), count))
    means = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    alpha = (1.0 - float(boot["ci"])) / 2.0
    low, high = np.percentile(means, [100.0 * alpha, 100.0 * (1.0 - alpha)])
    return {
        "n": int(diff.size),
        "dropped": dropped,
        "mean": float(diff.mean()),
        "ci_low": float(low),
        "ci_high": float(high),
        "n_groups": int(count),
    }


def normalize_pairs(table: pd.DataFrame, ev_cfg: dict[str, Any]) -> pd.DataFrame:
    """Copy of `table` with pair names "canonical" and "delay".

    Baseline tables name a pair by its roles ("pre_near,post_early"); OOF tables use
    "canonical" and "delay". The role names come from ev_cfg["canonical_pair"] and
    ev_cfg["delay_pair"] (`ev_cfg` is train_cfg["evaluator"]). "canonical" and "delay" stay as
    they are. Any other value, or a missing one, raises ValueError.
    """
    _require(table, ("pair",), "the table")
    names = {
        ",".join(str(r) for r in ev_cfg["canonical_pair"]): "canonical",
        ",".join(str(r) for r in ev_cfg["delay_pair"]): "delay",
    } | {name: name for name in PAIRS}
    mapped = table["pair"].map(names)
    bad = mapped.isna()
    if bad.any():
        values = sorted({str(v) for v in table.loc[bad, "pair"]})
        raise ValueError(f"unknown pair names {values}; expected one of {sorted(names)}")
    out = table.copy()
    out["pair"] = mapped
    return out


def paired_table(
    a: pd.DataFrame, b: pd.DataFrame, metric: str, pair: str = "canonical"
) -> pd.DataFrame:
    """Fires that both tables scored for `pair`, with `metric` from each (suffix _a, _b).

    `a` is an OOF table; `b` is an OOF table or a baseline table of one method, both with
    pair names "canonical" and "delay" (`normalize_pairs`). Columns: Event_ID, cluster, unit,
    fold, year, <metric>_a, <metric>_b; sorted by Event_ID. cluster, unit, fold and year come
    from `a`; where `b` has them they must agree. A fire with more than one row for the pair,
    a side without rows for the pair, or no shared fire raises ValueError. `attrs["folds"]`
    lists the folds used; `attrs["only_a"]` and `attrs["only_b"]` count the fires that one
    table lacks.
    """
    if pair not in PAIRS:
        raise ValueError(f"pair {pair!r}; expected one of {PAIRS}")
    _require(a, ("Event_ID", "pair", *PAIRED_COLUMNS, metric), "table a")
    _require(b, ("Event_ID", "pair", metric), "table b")
    left = a.loc[a["pair"] == pair, ["Event_ID", *PAIRED_COLUMNS, metric]]
    shared = [c for c in PAIRED_COLUMNS if c in b.columns]
    right = b.loc[b["pair"] == pair, ["Event_ID", *shared, metric]]
    for name, side in (("a", left), ("b", right)):
        if side.empty:
            raise ValueError(
                f"table {name} has no rows for pair {pair!r}; map role names with normalize_pairs"
            )
        if side["Event_ID"].duplicated().any():
            ids = sorted(set(side["Event_ID"][side["Event_ID"].duplicated()]))
            raise ValueError(
                f"table {name}: more than one row per fire for pair {pair!r} (one method only): "
                f"{ids[:5]}"
            )
    merged = left.merge(
        right, on="Event_ID", how="inner", suffixes=("_a", "_b"), validate="one_to_one"
    )
    if merged.empty:
        raise ValueError(f"the two tables share no fire for pair {pair!r}")
    for column in shared:
        if _differs(merged[f"{column}_a"], merged[f"{column}_b"]).any():
            raise ValueError(f"the two tables disagree on {column}")
        merged = merged.drop(columns=f"{column}_b").rename(columns={f"{column}_a": column})
    columns = ["Event_ID", *PAIRED_COLUMNS, f"{metric}_a", f"{metric}_b"]
    out = merged[columns].sort_values("Event_ID", kind="stable").reset_index(drop=True)
    out.attrs = {
        "folds": sorted(int(f) for f in out["fold"].unique()),
        "only_a": int(len(left) - len(out)),
        "only_b": int(len(right) - len(out)),
    }
    return out


def _area_errors(rows: pd.DataFrame) -> np.ndarray:
    """pred_area_m2 / ref_area_m2 - 1 for rows with a positive reference area (unitless)."""
    if "ref_area_m2" not in rows.columns or "pred_area_m2" not in rows.columns:
        return np.empty(0)
    ref = rows["ref_area_m2"].to_numpy(dtype=np.float64, na_value=np.nan)
    pred = rows["pred_area_m2"].to_numpy(dtype=np.float64, na_value=np.nan)
    ok = np.isfinite(ref) & (ref > 0) & np.isfinite(pred)
    return pred[ok] / ref[ok] - 1.0


def _metrics(rows: pd.DataFrame) -> dict[str, Any]:
    out = summarize(rows.to_dict("records"))
    errors = _area_errors(rows)
    nan = float("nan")
    out["mean_abs_rel_area_error"] = float(np.abs(errors).mean()) if errors.size else nan
    out["mean_rel_area_error"] = float(errors.mean()) if errors.size else nan
    out["n_area_error"] = int(errors.size)
    return out


def _key(value: Any) -> str:
    """Breakdown key as a string; a missing value (for example no baseline class) is "none"."""
    return "none" if pd.isna(value) else str(value)


def summary(oof: pd.DataFrame, pair: str = "canonical") -> dict[str, Any]:
    """Means over the fires of one pair, overall and by fold, split_group (ecoregion group),
    ignition year, tier and baseline class.

    Reports fires, empty predictions, mean IoU, ASSD (m), HD95 (m), omission and commission
    (`evaluate.summarize`), and the burned-area error |pred_area_m2 / ref_area_m2 - 1|
    (mean_abs_rel_area_error; rows without a reference area are skipped) with its signed mean.
    Keys of the breakdowns are strings; a missing value is "none". "note" says that OOF
    scores are optimistic.
    """
    _require(oof, ("pair", *BREAKDOWNS), "the OOF table")
    rows = oof[oof["pair"] == pair]
    out: dict[str, Any] = {"pair": pair, "folds": sorted(int(f) for f in rows["fold"].unique())}
    out |= _metrics(rows)
    for column in BREAKDOWNS:
        out[f"by_{column}"] = {
            _key(key): _metrics(group)
            for key, group in rows.groupby(column, sort=True, dropna=False)
        }
    out["note"] = NOTE
    return out


def read_folds(path: Path, pool: Sequence[str]) -> pd.DataFrame:
    """Read the folds table without geometry, with a row filter on split in `pool`.

    Hold-out rows (split `test`) are never loaded.
    """
    schema = pq.read_schema(path)
    geo = json.loads(schema.metadata.get(b"geo", b"{}")) if schema.metadata else {}
    skip = set(geo.get("columns", {}))
    columns = [name for name in schema.names if name not in skip]
    pool = [str(s) for s in pool]
    table = pq.read_table(path, columns=columns, filters=[("split", "in", pool)])
    frame = table.to_pandas()
    _require(frame, FOLDS_COLUMNS, str(path))
    if not frame["split"].isin(pool).all():
        raise ValueError(f"{path}: the row filter let through splits outside {pool}")
    return frame


def accepted_fires(root: Path, pool: Sequence[str]) -> list[str]:
    """Sorted Event_IDs with a finished stack: <root>/stacks/<split>/<Event_ID>/.complete.

    Only splits in `pool` are listed. The stager writes `.complete` last, so a folder without
    it is not accepted. A fire with a finished stack in two splits raises ValueError.
    """
    seen: dict[str, str] = {}
    for split in (str(s) for s in pool):
        for marker in sorted((Path(root) / "stacks" / split).glob(f"*/{COMPLETE}")):
            event_id = marker.parent.name
            if event_id in seen:
                raise ValueError(f"{event_id}: finished stacks in {seen[event_id]} and {split}")
            seen[event_id] = split
    return sorted(seen)


def started_folds(arm_dir: Path) -> list[int]:
    """Sorted fold numbers f that have a run folder <arm_dir>/fold<f>, scored or not."""
    found = [_FOLD_DIR.fullmatch(p.name) for p in Path(arm_dir).iterdir() if p.is_dir()]
    return sorted(int(m.group(1)) for m in found if m)


def scored_folds(arm_dir: Path) -> list[int]:
    """Sorted fold numbers f whose run finished: fold<f>/heldout.parquet and run_log.json."""
    return [f for f in started_folds(arm_dir) if fold_scored(arm_dir, f)]


def arm_folders(runs: Path) -> dict[str, Path]:
    """Arm name -> arm folder, for every arm under `runs` and under `runs`/stretch.

    An arm is a folder with at least one fold<N> run folder, scored or not. The names are
    sorted. An arm name in both places raises ValueError.
    """
    runs = Path(runs)
    out: dict[str, Path] = {}
    for parent in (runs, runs / STRETCH_DIR):
        if not parent.is_dir():
            continue
        for folder in sorted(d for d in parent.iterdir() if d.is_dir()):
            if not started_folds(folder):
                continue
            if folder.name in out:
                raise ValueError(f"arm {folder.name} is in {runs} and in {runs / STRETCH_DIR}")
            out[folder.name] = folder
    return dict(sorted(out.items()))


def is_stretch(arm_dir: Path) -> bool:
    """True for an arm folder under RUNS/stretch (a ViT arm)."""
    return Path(arm_dir).parent.name == STRETCH_DIR


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Join each arm's held-out files into OOF tables.")
    parser.add_argument("--root", default=None, help="data root; default: BURNMAP_DATA")
    parser.add_argument("--runs", required=True, help="runs folder, one subfolder per arm")
    parser.add_argument("--folds", required=True, help="splits/folds_v1.parquet")
    parser.add_argument("--config", default="configs/data_v1.yaml")
    parser.add_argument(
        "--allow-partial",
        action="append",
        default=[],
        metavar="ARM",
        help="arm that may miss folds (the G4 rule for R3); repeat it or give a comma list",
    )
    parser.add_argument(
        "--arms",
        default=None,
        metavar="ARMS",
        help="comma list: join only these arms (for example R1 and R2, to choose the parent)",
    )
    args = parser.parse_args(argv)

    data_cfg = load_config(args.config)
    fold_cfg, split_cfg = data_cfg["folds"], data_cfg["splits"]
    pool, k = [str(s) for s in fold_cfg["pool"]], int(fold_cfg["k"])
    holdout_years = [int(y) for y in split_cfg["holdout_years"]]
    if str(split_cfg["holdout_split"]) in pool:
        print(f"FAILED: the hold-out split {split_cfg['holdout_split']!r} is in folds.pool {pool}")
        return 1
    root = data_root(args.root)
    accepted = accepted_fires(root, pool)
    if not accepted:
        print(f"FAILED: no {COMPLETE} stack under {root / 'stacks'} for the splits {pool}")
        return 1
    folds = read_folds(Path(args.folds), pool)
    runs = Path(args.runs)
    if not runs.is_dir():
        print(f"FAILED: {runs} is not a folder")
        return 1
    # An arm is a folder with at least one fold<N> run folder, scored or not.
    found = arm_folders(runs)
    if args.arms is not None:
        wanted = [n.strip() for n in args.arms.split(",") if n.strip()]
        absent = [n for n in wanted if n not in found]
        if absent:
            print(f"FAILED: --arms names arms without a fold<N> run folder: {absent}")
            return 1
        found = {n: f for n, f in found.items() if n in wanted}
    if not found:
        print(f"FAILED: no arm folder under {runs} holds a fold<N> run folder")
        return 1
    partial = {n.strip() for value in args.allow_partial for n in value.split(",") if n.strip()}
    # A stretch arm is read only when all k folds are scored, never through
    # --allow-partial, and never after a G8 stop.
    not_read = []
    for name, folder in found.items():
        if not is_stretch(folder):
            continue
        done = scored_folds(folder)
        if (folder / STOPPED_FILE).is_file():
            print(f"note: stretch arm {name} was stopped ({STOPPED_FILE}); listed, not scored")
        elif done != list(range(k)):
            print(f"note: stretch arm {name} has scored folds {done} of {k}; not read")
        else:
            continue
        not_read.append(name)
    arms = [folder for name, folder in found.items() if name not in not_read]
    unscored = [arm for arm in arms if not scored_folds(arm)]
    for arm in unscored:
        print(f"FAILED {arm.name}: fold runs exist but no held-out file was written")
    arms = [arm for arm in arms if arm not in unscored]
    unused = sorted(partial - {arm.name for arm in arms})
    if unused:
        print(f"note: --allow-partial names no arm with held-out files: {unused}")

    failed = 0
    for arm in arms:
        try:
            oof = assemble(arm, folds, pool, k, accepted, holdout_years)
        except ValueError as error:
            print(f"FAILED {arm.name}: {error}")
            failed += 1
            continue
        missing = oof.attrs["missing_folds"]
        if missing and arm.name not in partial:
            print(
                f"FAILED {arm.name}: folds {missing} have no held-out file; no oof.parquet "
                "written (name the arm in --allow-partial to accept the finished folds)"
            )
            failed += 1
            continue
        path = write_oof(arm, oof)
        stats = summary(oof)
        print(
            f"{arm.name}: {stats['fires']} fires (canonical), folds present "
            f"{oof.attrs['folds']}, missing {missing}, rejected {len(oof.attrs['rejected'])}, "
            f"mean IoU {stats['mean_iou']:.4f} -> {path}"
        )
    return 1 if failed or unscored else 0


if __name__ == "__main__":
    sys.exit(main())
