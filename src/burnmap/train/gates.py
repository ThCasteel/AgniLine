"""Gates G1 to G11 on out-of-fold (OOF) scores. No torch.

    uv run python -m burnmap.train.gates --runs "$RUNS" \
        --baselines "$RUNS/baselines_train.parquet,$RUNS/baselines_onnx_train.parquet" \
        --out "$RUNS/gates_v1.json"

    # G8, the early stop of the ViT arms, when fold 0 of R11 and of R1 and R2 is done:
    uv run python -m burnmap.train.gates g8 --runs "$RUNS" [--write-stopped]

    # The parent arch of R3, R8, R9, R10 and R12 (the R1/R2 winner, read without the cut-off),
    # after `burnmap.train.oof` wrote the OOF tables; the last line is `parent: <arm> <arch>`:
    uv run python -m burnmap.train.gates parent --runs "$RUNS"

    # The two experiments without training (test-time flips; CNN + ViT mean-logit ensemble):
    uv run python -m burnmap.train.gates experiment --name tta_flips \
        --base base_oof.parquet --variant variant_oof.parquet --out "$RUNS/exp_tta_flips.json"

Inputs. Each arm has `RUNS/<arm>/oof.parquet` (`burnmap.train.oof`; the ViT arms under
`RUNS/stretch/<arm>`). Baseline tables have the columns of `baselines.run_fire`; their methods
are mapped to B1, B2, B3 (spectral) and B6, B7 (`baseline` in configs/baselines_onnx_v1.yaml).
B5 is the OOF table of the arm with `arch: b5` (R0). Every value of a rule comes from `gates`
of configs/train_v1.yaml. Only the canonical pair decides a gate; the delay pair is reported.

Comparisons are paired on the fires both tables scored, with `oof.paired_group_bootstrap`
(resampling `evaluator.bootstrap.unit`, B = `evaluator.bootstrap.n`, percentile CI). A
difference is a - b, where a is the candidate. ASSD and HD95 are metres (fire UTM CRS); IoU,
omission and commission are unitless. Fires without a boundary distance (empty predictions)
leave the ASSD comparison and are counted in `dropped`; empty predictions are counted.

Arms. Every arm of `gates.arm_order`, R0 and every arm folder found is listed with its started
and scored folds. An arm is scored only when all k folds have a held-out file and its
oof.parquet holds exactly those folds; an arm with fewer folds at `gates.cutoff` is reported,
not scored. The one exception is R3 in G4, which decides on the folds R3 finished. A stretch
arm with `stopped.json` (G8) is listed, not scored. A hold-out fire (ignition year in
`splits.holdout_years`) in any OOF table stops the program.

The R1/R2 winner is the arm with the higher OOF mean per-fire IoU (a tie keeps R1). It is the
parent of R3, R8, R9, R10 and R12. G4 keeps the null and swap pairs or selects R3. An arm that
passes G3, G5, G6 or G11 replaces the selected configuration only while G4 keeps the null and
swap pairs, because every such arm trained with them (the same rule holds for the ViT arms in
G9). If more than one arm passes, the combination was never trained: the gate file says
`needs_decision` and the choice is made by hand. G9 is applied last, to the configuration that
the CNN gates selected.

The "best baseline" of G1 is the baseline with the highest mean IoU on the fires it shares
with the R1/R2 winner (a tie goes to the lower mean ASSD). The G1 rule against every other
baseline is reported too.

G1 by period (report only). The key `g1_by_period` gives the G1 rule of
the R1/R2 winner, and of the selected arm when it is another scored arm, on the development
fires before the smallest and after the largest year of `splits.holdout_years`, and the same
comparison by ignition year (`g1_by_period`). If the training years of the ready-made models
B6 and B7 (`caveat`) are all before the hold-out years, those models can have seen
fires of the earlier period only. This block decides no gate and changes no other key; an
error in it gives a not-applicable block, and the gate file is still written. The command
prints one or two lines of it for the period after the hold-out years.

Sentinel-2 platform. When `RUNS/platforms.parquet` exists (`burnmap.train.platforms`), or
`--platforms <path>` is given, its `platform_pre` and `platform_post` are joined in memory to
the OOF table of every arm and to every baseline table on (Event_ID, pair). The arm and
baseline summaries then also give the metrics by platform of the pre image and of the post
image (`by_platform_pre`, `by_platform_post`; a fire without a value is "none"), and G6 gives
the ASSD comparison by platform of the post image. The gate file records the path and the
SHA-256 of the table under `platforms`. A table that cannot be read or used is noted there and
the gates go on without the platform results; a fire that the table lacks is listed there and
counted as "none". Without the table the gate file has no `platforms` key and no platform
breakdown. The subcommands `parent`, `g8` and `experiment` do not read the table.

OOF scores are optimistic and are never reported as the accuracy of the shipped ensemble.
"""

import argparse
import datetime as dt
import hashlib
import io
import json
import math
import sys
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from burnmap.config import load_config
from burnmap.train import neg_eval, oof, platforms
from burnmap.train.evaluate import summarize
from burnmap.train.onnx_eval import CAVEAT, ONNX_CONFIG

SPECTRAL_IDS = {"dnbr42": "B1", "rbr35": "B2", "dnbr_otsu": "B3"}  # baselines.METHODS
G1_BASELINES = ("B1", "B2", "B3", "B5", "B6", "B7")
PARENT_ARCHS = ("fcsiamconc", "fcsiamdiff")  # the R1/R2 arms
CNN_PAIR = ("R1", "R2")
NULL_SWAP_ABLATION = "R3"  # G4
GATED_ARMS = {"G3": "R8", "G5": "R9", "G6": "R10", "G11": "R12"}
VIT_ARMS = ("R11", "R11c")  # G8, G9, G10
GATE_FILE_KEYS = ("G1", "G3", "G4", "G5", "G6", "G8", "G9", "G10", "G11")
G7_REPORT = Path("g7") / "g7_report.json"
FUEL_LOG_PREFIX = "fuel_macro_iou"  # prefix of the fuel IoU keys in the run_log.json of R12
RUN_LOG = oof.RUN_LOG_FILE
PLATFORM_COLUMN = platforms.POST_COLUMN  # Sentinel-2 platform of the post image (G6)
PLATFORM_COLUMNS = (platforms.PRE_COLUMN, platforms.POST_COLUMN)  # joined from the table


# ---------------------------------------------------------------------------- arms and tables


@dataclass
class Arm:
    """One arm as found under RUNS. `oof` is its OOF table, or None when it is not usable."""

    name: str
    folder: Path | None
    stretch: bool
    started: list[int] = field(default_factory=list)
    scored: list[int] = field(default_factory=list)
    stopped: dict[str, Any] | None = None
    oof: pd.DataFrame | None = None
    complete: bool = False
    note: str = ""
    after_cutoff: list[int] = field(default_factory=list)
    fold_counts: dict[str, dict[str, int | None]] = field(default_factory=dict)

    def listing(self, k: int) -> dict[str, Any]:
        """The arm's entry in the gate file (without the metric summaries)."""
        return {
            "folder": None if self.folder is None else str(self.folder),
            "stretch": self.stretch,
            "folds_started": self.started,
            "folds_scored": self.scored,
            "folds_after_cutoff": self.after_cutoff,
            "missing_folds": [f for f in range(k) if f not in self.scored],
            "fold_fire_counts": self.fold_counts,
            "stopped": self.stopped,
            "scored": self.complete,
            "note": self.note,
        }


def fold_finished(folder: Path, fold: int) -> dt.datetime:
    """Local time at which fold run f finished: the modification time of its run_log.json,
    which the loop writes last (after the held-out fires and the held-out no-fire scenes), as
    `oof.fold_scored` counts it. The run log holds no end time of its own."""
    return dt.datetime.fromtimestamp((Path(folder) / f"fold{int(fold)}" / RUN_LOG).stat().st_mtime)


def fold_fire_counts(folder: Path, fold: int) -> dict[str, int | None]:
    """Training and held-out fire counts of one fold run, from its run_log.json."""
    path = folder / f"fold{fold}" / RUN_LOG
    if not path.is_file():
        return {"train": None, "heldout": None}
    log = json.loads(path.read_text())
    count = {}
    for key, ids in (("train", "train_ids"), ("heldout", "heldout_ids")):
        value = log.get(f"n_{key}")
        count[key] = int(value) if value is not None else len(log.get(ids) or []) or None
    return count


def load_arms(
    runs: Path,
    train_cfg: Mapping[str, Any],
    k: int,
    holdout_years: Sequence[int],
    cutoff: dt.datetime | None = None,
) -> dict[str, Arm]:
    """Every arm of `runs` in configs/train_v1.yaml and every arm folder under `runs`.

    With `cutoff` (naive local time, `gates.cutoff`), a fold counts as scored only when its
    held-out file was written by then; later folds are listed in `after_cutoff`, and their
    rows are removed from the arm's OOF table. Raises ValueError when an OOF table holds a
    fire with a hold-out ignition year.
    """
    found = oof.arm_folders(runs)
    names = list(dict.fromkeys([*train_cfg["runs"], *found]))
    arms: dict[str, Arm] = {}
    years = {int(y) for y in holdout_years}
    for name in names:
        folder = found.get(name)
        spec = train_cfg["runs"].get(name, {})
        arm = Arm(name, folder, bool(spec.get("stretch", False)))
        if folder is None:
            arm.note = "not started"
            arms[name] = arm
            continue
        arm.stretch = oof.is_stretch(folder)
        arm.started, present = oof.started_folds(folder), oof.scored_folds(folder)
        if cutoff is not None:
            arm.after_cutoff = [f for f in present if fold_finished(folder, f) > cutoff]
        arm.scored = [f for f in present if f not in arm.after_cutoff]
        arm.fold_counts = {str(f): fold_fire_counts(folder, f) for f in arm.started}
        stopped = folder / oof.STOPPED_FILE
        if stopped.is_file():
            arm.stopped = json.loads(stopped.read_text())
        path = folder / "oof.parquet"
        if path.is_file():
            table = pd.read_parquet(path)
            leaked = table["year"].isin(years)
            if leaked.any():
                ids = sorted(set(table.loc[leaked, "Event_ID"]))
                raise ValueError(f"{path}: fires with a hold-out ignition year: {ids[:5]}")
            folds = sorted(int(f) for f in table["fold"].unique())
            if folds != present:
                arm.note = f"oof.parquet holds folds {folds}, held-out files exist for {present}"
            else:
                arm.oof = table[table["fold"].isin(arm.scored)].reset_index(drop=True)
                if arm.oof.empty:
                    arm.oof = None
                if arm.after_cutoff:
                    arm.note = f"folds {arm.after_cutoff} finished after the cut-off"
        else:
            arm.note = "no oof.parquet"
        arm.complete = arm.oof is not None and arm.scored == list(range(k)) and arm.stopped is None
        if not arm.complete and not arm.note:
            arm.note = "stopped (G8)" if arm.stopped is not None else "fewer than k folds"
        arms[name] = arm
    return arms


def fire_lookup(arms: Mapping[str, Arm]) -> pd.DataFrame:
    """Event_ID -> cluster, unit, split_group, year, fold and ref_area_m2, from the canonical
    rows of every scored arm (they come from one folds table, so they agree)."""
    columns = ["Event_ID", "cluster", "unit", "split_group", "year", "fold", "ref_area_m2"]
    frames = [
        arm.oof.loc[arm.oof["pair"] == "canonical", columns]
        for arm in arms.values()
        if arm.oof is not None
    ]
    if not frames:
        return pd.DataFrame(columns=columns).set_index("Event_ID")
    table = pd.concat(frames, ignore_index=True).drop_duplicates()
    if table["Event_ID"].duplicated().any():
        ids = sorted(set(table.loc[table["Event_ID"].duplicated(), "Event_ID"]))
        raise ValueError(f"OOF tables disagree on the fold columns of {ids[:5]}")
    return table.set_index("Event_ID")


def baseline_ids(onnx_cfg: Mapping[str, Any]) -> dict[str, str]:
    """Method name -> baseline ID: B1 to B3 for the spectral methods, B6 and B7 from the
    `baseline` field of configs/baselines_onnx_v1.yaml."""
    ids = dict(SPECTRAL_IDS)
    for name, entry in onnx_cfg["models"].items():
        if entry.get("baseline"):
            ids[str(name)] = str(entry["baseline"])
    return ids


def missing_pinned(onnx_cfg: Mapping[str, Any], baselines: Mapping[str, pd.DataFrame]) -> list[str]:
    """Baseline IDs of the models of configs/baselines_onnx_v1.yaml that have a `baseline` ID
    and a pinned `sha256` (not null) but no rows in the baseline tables (`load_baselines`).

    Such a baseline is part of G1 but was not scored yet, for example while the ONNX
    table is still computed. A model with `sha256: null` is not listed.
    """
    out = []
    for entry in onnx_cfg["models"].values():
        key = entry.get("baseline")
        if key and entry.get("sha256") and len(baselines.get(str(key), ())) == 0:
            out.append(str(key))
    return sorted(out)


def load_baselines(
    tables: Sequence[pd.DataFrame],
    ids: Mapping[str, str],
    lookup: pd.DataFrame,
    ev_cfg: Mapping[str, Any],
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Baseline ID -> its rows, with pair names "canonical" and "delay" and the fold columns
    of `lookup`. Rows of fires that are not development fires of the OOF tables are left out
    and counted. Returns (tables, notes)."""
    out: dict[str, pd.DataFrame] = {}
    notes: dict[str, Any] = {"ignored_methods": [], "rows_outside_oof": {}}
    for table in tables:
        if "method" not in table.columns:
            raise ValueError("a baseline table has no method column")
        normal = oof.normalize_pairs(table, ev_cfg)
        for method, rows in normal.groupby("method", sort=True):
            if method not in ids:
                notes["ignored_methods"].append(str(method))
                continue
            key = ids[method]
            if key in out:
                raise ValueError(f"baseline {key} ({method}) is in two tables")
            rows = rows.drop(columns=[c for c in lookup.columns if c in rows.columns])
            inside = rows["Event_ID"].isin(lookup.index)
            notes["rows_outside_oof"][key] = int((~inside).sum())
            joined = rows[inside].join(lookup, on="Event_ID")
            out[key] = joined.assign(method=method).reset_index(drop=True)
    return out, notes


def read_platforms(
    path: Path, ev_cfg: Mapping[str, Any]
) -> tuple[pd.DataFrame | None, dict[str, Any]]:
    """The platforms table (`burnmap.train.platforms`) and its entry in the gate file.

    The entry holds the path, the SHA-256 of the file bytes, `used` and a `note`. The table is
    None, with the reason in `note`, when the file cannot be read, lacks a column of
    `platforms.COLUMNS`, has an unknown pair name, has a platform value that is not text or
    null, or has more than one row for a fire and pair. These problems never stop the gates."""
    info: dict[str, Any] = {"path": str(path), "sha256": None, "used": False, "note": None}
    try:
        raw = Path(path).read_bytes()
    except OSError as error:
        info["note"] = f"cannot be read ({type(error).__name__}: {error})"
        return None, info
    info["sha256"] = hashlib.sha256(raw).hexdigest()
    try:
        table = pd.read_parquet(io.BytesIO(raw))
    except Exception as error:  # any parquet or Arrow error: the gates go on without the table
        info["note"] = f"cannot be read as parquet ({type(error).__name__}: {error})"
        return None, info
    missing = [c for c in platforms.COLUMNS if c not in table.columns]
    if missing:
        info["note"] = f"missing columns {missing}"
        return None, info
    try:
        table = oof.normalize_pairs(table[list(platforms.COLUMNS)], ev_cfg)
    except ValueError as error:
        info["note"] = str(error)
        return None, info
    for column in PLATFORM_COLUMNS:
        values = table[column]
        bad = ~(values.isna() | values.map(lambda v: isinstance(v, str)))
        if bad.any():
            info["note"] = f"{column} holds values that are not text or null"
            return None, info
    table["Event_ID"] = table["Event_ID"].astype(str)
    twice = table.duplicated(["Event_ID", "pair"])
    if twice.any():
        ids = sorted(set(table.loc[twice, "Event_ID"]))
        info["note"] = f"more than one row for a fire and pair: {ids[:5]}"
        return None, info
    info["used"] = True
    info["rows"] = len(table)
    return table.reset_index(drop=True), info


def add_platforms(rows: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """`rows` (an OOF or a baseline table, pair names "canonical" and "delay") with the
    columns PLATFORM_COLUMNS of `table` joined on (Event_ID, pair). A row that the table lacks
    gets no value. The row order does not change."""
    rows = rows.drop(columns=[c for c in PLATFORM_COLUMNS if c in rows.columns])
    keys = rows[["Event_ID", "pair"]].astype({"Event_ID": str})
    values = keys.merge(table, on=["Event_ID", "pair"], how="left", validate="many_to_one")
    if len(values) != len(rows):
        raise RuntimeError("the platform join changed the row count")
    out = rows.copy()
    for column in PLATFORM_COLUMNS:
        out[column] = values[column].to_numpy()
    return out


def platform_gaps(tables: Sequence[pd.DataFrame], table: pd.DataFrame) -> dict[str, list[str]]:
    """Pair name -> sorted Event_IDs of `tables` (with pair names) that `table` lacks."""
    have = set(zip(table["Event_ID"], table["pair"], strict=True))
    gaps: dict[str, set[str]] = {}
    for rows in tables:
        for event_id, pair in zip(rows["Event_ID"].astype(str), rows["pair"], strict=True):
            if (event_id, pair) not in have:
                gaps.setdefault(str(pair), set()).add(event_id)
    return {pair: sorted(ids) for pair, ids in sorted(gaps.items())}


# ------------------------------------------------------------------------------- comparisons


def metric_diff(
    a: pd.DataFrame, b: pd.DataFrame, metric: str, ev_cfg: Mapping[str, Any], pair="canonical"
) -> dict[str, Any]:
    """Paired comparison a - b of one metric over the fires both tables scored.

    Returns the bootstrap result (n, dropped, mean, ci_low, ci_high, n_groups) plus mean_a and
    mean_b over the fires where both values are finite, the folds used, and only_a / only_b
    (fires one table lacks).
    """
    table = oof.paired_table(a, b, metric, pair)
    va = table[f"{metric}_a"].to_numpy(dtype=np.float64, na_value=np.nan)
    vb = table[f"{metric}_b"].to_numpy(dtype=np.float64, na_value=np.nan)
    keep = np.isfinite(va) & np.isfinite(vb)
    boot = oof.paired_group_bootstrap(va, vb, table[oof.group_column(ev_cfg)].to_numpy(), ev_cfg)
    return {
        "metric": metric,
        "mean_a": float(va[keep].mean()) if keep.any() else math.nan,
        "mean_b": float(vb[keep].mean()) if keep.any() else math.nan,
        **boot,
        "folds": table.attrs["folds"],
        "only_a": table.attrs["only_a"],
        "only_b": table.attrs["only_b"],
    }


def empty_counts(a: pd.DataFrame, b: pd.DataFrame, pair="canonical") -> dict[str, int]:
    """Empty predictions of a and of b on the fires both tables scored."""
    table = oof.paired_table(a, b, "empty", pair)
    return {
        "a": int(table["empty_a"].astype(bool).sum()),
        "b": int(table["empty_b"].astype(bool).sum()),
        "fires": len(table),
    }


def relative_gain(diff: Mapping[str, Any]) -> float:
    """(mean_b - mean_a) / mean_b: the share by which a lowers the metric of b."""
    mean_a, mean_b = diff["mean_a"], diff["mean_b"]
    if not (math.isfinite(mean_a) and math.isfinite(mean_b)) or mean_b <= 0:
        return math.nan
    return (mean_b - mean_a) / mean_b


def compare(
    a: pd.DataFrame,
    b: pd.DataFrame,
    ev_cfg: Mapping[str, Any],
    metrics: Sequence[str] = ("iou", "assd_m", "hd95_m", "omission", "commission"),
) -> dict[str, Any]:
    """Paired comparisons of a and b on the canonical pair, and the empty counts."""
    out: dict[str, Any] = {m: metric_diff(a, b, m, ev_cfg) for m in metrics}
    out["empty"] = empty_counts(a, b)
    out["assd_gain"] = relative_gain(out["assd_m"])
    return out


def assd_rule(diff: Mapping[str, Any], min_gain: float) -> dict[str, Any]:
    """Mean ASSD of a at least `min_gain` lower than that of b, CI of a - b excluding 0."""
    gain = relative_gain(diff)
    checks = {
        "assd_gain": bool(math.isfinite(gain) and gain >= min_gain),
        "assd_ci_below_0": bool(math.isfinite(diff["ci_high"]) and diff["ci_high"] < 0.0),
    }
    return {"pass": all(checks.values()), "checks": checks, "assd_gain": gain}


def g1_rule(
    a: pd.DataFrame, b: pd.DataFrame, ev_cfg: Mapping[str, Any], g1_cfg: Mapping[str, Any]
) -> dict[str, Any]:
    """The G1 rule of a against b: mean ASSD at least `min_assd_gain` lower with the CI of the
    difference excluding 0; CI lower bound of the mean IoU difference above
    `min_iou_diff_ci_low`; empty predictions not more than b's."""
    comparison = compare(a, b, ev_cfg)
    rule = assd_rule(comparison["assd_m"], float(g1_cfg["min_assd_gain"]))
    iou_low = comparison["iou"]["ci_low"]
    rule["checks"]["iou_ci_low"] = bool(
        math.isfinite(iou_low) and iou_low > float(g1_cfg["min_iou_diff_ci_low"])
    )
    rule["checks"]["empty_not_more"] = comparison["empty"]["a"] <= comparison["empty"]["b"]
    rule["pass"] = all(rule["checks"].values())
    return rule | {"comparison": comparison}


def _try(function, *args) -> tuple[Any, str | None]:
    """Run a comparison; a table pair without a shared fire gives (None, reason)."""
    try:
        return function(*args), None
    except ValueError as error:
        return None, str(error)


def not_applicable(reason: str, **extra: Any) -> dict[str, Any]:
    return {"applicable": False, "pass": None, "decision": None, "reason": reason, **extra}


# ------------------------------------------------------------------------------------ gates


def choose_winner(arms: Mapping[str, Arm]) -> dict[str, Any]:
    """The R1/R2 arm with the higher OOF mean per-fire IoU (canonical pair); a tie keeps R1.
    An arm that is not scored cannot win; with one scored arm it wins by default."""
    means = {}
    for name in CNN_PAIR:
        arm = arms.get(name)
        if arm is not None and arm.complete:
            rows = arm.oof[arm.oof["pair"] == "canonical"].to_dict("records")
            means[name] = summarize(rows)["mean_iou"]
    if not means:
        return {"winner": None, "mean_iou": {}, "reason": "neither R1 nor R2 is scored"}
    winner = max(means, key=lambda n: (means[n], -CNN_PAIR.index(n)))
    reason = "higher OOF mean per-fire IoU" if len(means) == 2 else "the only scored arm"
    return {"winner": winner, "mean_iou": means, "reason": reason}


def best_baseline(
    winner: pd.DataFrame, baselines: Mapping[str, pd.DataFrame], ev_cfg: Mapping[str, Any]
) -> dict[str, Any]:
    """The baseline of G1_BASELINES with the highest mean IoU on the fires it shares with the
    winner; a tie goes to the lower mean ASSD. Returns its ID and the ranking."""
    ranking = []
    for key in G1_BASELINES:
        if key not in baselines:
            continue
        iou, reason = _try(metric_diff, winner, baselines[key], "iou", ev_cfg)
        assd, _ = _try(metric_diff, winner, baselines[key], "assd_m", ev_cfg)
        if iou is None:
            ranking.append({"baseline": key, "reason": reason})
            continue
        ranking.append(
            {
                "baseline": key,
                "mean_iou": iou["mean_b"],
                "mean_assd_m": assd["mean_b"] if assd else math.nan,
                "fires": iou["n"],
            }
        )
    scored = [r for r in ranking if "mean_iou" in r and math.isfinite(r["mean_iou"])]
    if not scored:
        return {"best": None, "ranking": ranking}
    best = max(
        scored,
        key=lambda r: (
            r["mean_iou"],
            -r["mean_assd_m"] if math.isfinite(r["mean_assd_m"]) else -math.inf,
        ),
    )
    return {"best": best["baseline"], "ranking": ranking}


def gate_g1(
    candidate: str,
    table: pd.DataFrame,
    baselines: Mapping[str, pd.DataFrame],
    best: str | None,
    ev_cfg: Mapping[str, Any],
    g1_cfg: Mapping[str, Any],
) -> dict[str, Any]:
    """The G1 rule of one arm against the best baseline, and against every other baseline."""
    if best is None:
        return not_applicable("no baseline is available", candidate=candidate)
    against = {}
    for key in G1_BASELINES:
        if key in baselines:
            result, reason = _try(g1_rule, table, baselines[key], ev_cfg, g1_cfg)
            against[key] = result if result is not None else {"pass": None, "reason": reason}
    main = against[best]
    if main.get("pass") is None:
        return not_applicable(main.get("reason", "no shared fire"), candidate=candidate)
    return {
        "applicable": True,
        "candidate": candidate,
        "baseline": best,
        "pass": main["pass"],
        "rule": dict(g1_cfg),
        "result": main,
        "against_each_baseline": {k: {"pass": v.get("pass")} for k, v in against.items()},
    }


def gate_g4(arms: Mapping[str, Arm], winner: str, ev_cfg: Mapping[str, Any]) -> dict[str, Any]:
    """G4: null and swap pairs are kept if the winner, against R3, has a mean ASSD not worse
    (the CI of winner - R3 includes 0 or lies below it) and a lower mean commission fraction.
    R3 is used on the folds it finished (the one exception to the 5-fold rule)."""
    r3 = arms.get(NULL_SWAP_ABLATION)
    if r3 is None or r3.oof is None:
        return not_applicable("R3 has no usable OOF table", decision_if_pending="keep")
    comparison, reason = _try(compare, arms[winner].oof, r3.oof, ev_cfg)
    if comparison is None:
        return not_applicable(reason)
    assd, commission = comparison["assd_m"], comparison["commission"]
    checks = {
        "assd_not_worse": bool(math.isfinite(assd["ci_low"]) and assd["ci_low"] <= 0.0),
        "commission_lower": bool(commission["mean_a"] < commission["mean_b"]),
    }
    keep = all(checks.values())
    return {
        "applicable": True,
        "candidate": winner,
        "against": NULL_SWAP_ABLATION,
        "r3_folds": r3.scored,
        "r3_complete": r3.complete,
        "pass": keep,
        "decision": "keep null and swap pairs" if keep else "ship the R3 fold models",
        "checks": checks,
        "comparison": comparison,
    }


def gate_ablation(
    gate: str,
    arms: Mapping[str, Arm],
    parent: str,
    ev_cfg: Mapping[str, Any],
    min_gain: float,
    null_swap_kept: bool,
    requires_null_swap: bool,
) -> dict[str, Any]:
    """G3 (R8), G5 (R9), G6 (R10): the arm replaces its parent only if its mean ASSD is at
    least `min_gain` lower, CI of the difference excluding 0."""
    name = GATED_ARMS[gate]
    arm = arms.get(name)
    if requires_null_swap and not null_swap_kept:
        return not_applicable("G4 dropped the null and swap pairs", candidate=name)
    if arm is None or not arm.complete:
        return not_applicable(f"{name} is not scored", candidate=name)
    comparison, reason = _try(compare, arm.oof, arms[parent].oof, ev_cfg)
    if comparison is None:
        return not_applicable(reason, candidate=name)
    rule = assd_rule(comparison["assd_m"], min_gain)
    out = {
        "applicable": True,
        "candidate": name,
        "against": parent,
        "pass": rule["pass"],
        "replaces_parent": rule["pass"] and null_swap_kept,
        "rule": {"min_assd_gain": min_gain},
        "checks": rule["checks"],
        "assd_gain": rule["assd_gain"],
        "comparison": comparison,
    }
    if gate == "G6":
        out["by_platform"] = by_platform(arm.oof, arms[parent].oof, ev_cfg)
    return out


def by_platform(a: pd.DataFrame, b: pd.DataFrame, ev_cfg: Mapping[str, Any]) -> dict[str, Any]:
    """G6 also reports ASSD by Sentinel-2 platform of the post image, from the column
    PLATFORM_COLUMN that the platforms table adds (`add_platforms`). The fires are grouped by
    the platform of the canonical post image of the candidate `a`; a fire without a value is
    "none". Without the column the gate file says so."""
    if PLATFORM_COLUMN not in a.columns:
        return {"available": False, "reason": f"the OOF tables have no {PLATFORM_COLUMN} column"}
    out: dict[str, Any] = {"available": True}
    canonical = a[a["pair"] == "canonical"]
    for platform, rows in canonical.groupby(PLATFORM_COLUMN, sort=True, dropna=False):
        diff, reason = _try(metric_diff, rows, b, "assd_m", ev_cfg)
        out[oof._key(platform)] = diff if diff is not None else {"reason": reason}
    return out


def fuel_macro_iou(arm: Arm | None, aux_cfg: Mapping[str, Any]) -> dict[str, Any]:
    """The fuel macro IoU of each R12 fold from its run_log.json (report only)."""
    if arm is None or arm.folder is None:
        return {"folds": {}, "min_macro_iou": aux_cfg["min_macro_iou"]}
    folds = {}
    for fold in arm.started:
        log = arm.folder / f"fold{fold}" / RUN_LOG
        if log.is_file():
            values = json.loads(log.read_text())
            folds[str(fold)] = {k: v for k, v in values.items() if k.startswith(FUEL_LOG_PREFIX)}
    limit = float(aux_cfg["min_macro_iou"])
    below = [
        f for f, v in folds.items() for x in v.values() if isinstance(x, int | float) and x < limit
    ]
    return {"folds": folds, "min_macro_iou": limit, "folds_below": sorted(set(below))}


def gate_g11(
    arms: Mapping[str, Arm],
    parent: str,
    baselines: Mapping[str, pd.DataFrame],
    best: str | None,
    ev_cfg: Mapping[str, Any],
    gates_cfg: Mapping[str, Any],
    aux_cfg: Mapping[str, Any],
    null_swap_kept: bool,
) -> dict[str, Any]:
    """G11: R12 replaces its parent only if R12 passes the G1 rule on its own; its mean ASSD
    is lower than the parent's with the CI of the difference below 0; the CI lower bound of
    the IoU difference is above `g11.min_iou_diff_ci_low`; the CI upper bound of the
    commission difference is below `g11.max_commission_diff_ci_high`."""
    name = GATED_ARMS["G11"]
    arm, fuel = arms.get(name), fuel_macro_iou(arms.get(name), aux_cfg)
    if arm is None or not arm.complete:
        return not_applicable(f"{name} is not scored", candidate=name, fuel_macro_iou=fuel)
    comparison, reason = _try(compare, arm.oof, arms[parent].oof, ev_cfg)
    if comparison is None:
        return not_applicable(reason, candidate=name, fuel_macro_iou=fuel)
    g1 = gate_g1(name, arm.oof, baselines, best, ev_cfg, gates_cfg["g1"])
    g11 = gates_cfg["g11"]
    checks = {
        "passes_g1": g1.get("pass") is True,
        "assd_ci_below_0": bool(comparison["assd_m"]["ci_high"] < 0.0),
        "iou_ci_low": bool(comparison["iou"]["ci_low"] > float(g11["min_iou_diff_ci_low"])),
        "commission_ci_high": bool(
            comparison["commission"]["ci_high"] < float(g11["max_commission_diff_ci_high"])
        ),
    }
    passed = all(checks.values())
    return {
        "applicable": True,
        "candidate": name,
        "against": parent,
        "pass": passed,
        "replaces_parent": passed and null_swap_kept,
        "rule": dict(g11),
        "checks": checks,
        "g1": g1,
        "comparison": comparison,
        "fuel_macro_iou": fuel,
    }


def fold0_means(folder: Path, shared: set[str] | None = None) -> dict[str, float]:
    """Mean IoU and mean ASSD (m) of the canonical fold-0 rows of a run, optionally on
    `shared` fires only."""
    rows = pd.read_parquet(oof.heldout_path(folder, 0))
    rows = rows[rows["pair"] == "canonical"]
    if shared is not None:
        rows = rows[rows["Event_ID"].isin(shared)]
    stats = summarize(rows.to_dict("records"))
    return {
        "fires": stats["fires"],
        "mean_iou": stats["mean_iou"],
        "mean_assd_m": stats["mean_assd_m"],
    }


def gate_g8(runs: Path) -> dict[str, Any]:
    """G8, the early stop: if R11 fold 0 is worse than the fold-0 run of the R1/R2 arm
    with the higher fold-0 mean IoU on both mean IoU and mean ASSD, folds 1 to 4 of R11 and
    R11c are cancelled; R11c continues only if its fold-0 mean ASSD is below R11's. Means are
    over the fold-0 fires that all compared runs scored. An early stop, not a selection."""
    found = oof.arm_folders(runs)
    need = [
        n for n in (*CNN_PAIR, VIT_ARMS[0]) if n not in found or 0 not in oof.scored_folds(found[n])
    ]
    if need:
        return not_applicable(f"fold 0 is not scored for {need}")
    ids = []
    for name in (*CNN_PAIR, *VIT_ARMS):
        if name in found and 0 in oof.scored_folds(found[name]):
            rows = pd.read_parquet(oof.heldout_path(found[name], 0))
            ids.append(set(rows.loc[rows["pair"] == "canonical", "Event_ID"]))
    shared = set.intersection(*ids)
    means = {
        n: fold0_means(found[n], shared)
        for n in (*CNN_PAIR, *VIT_ARMS)
        if n in found and 0 in oof.scored_folds(found[n])
    }
    reference = max(CNN_PAIR, key=lambda n: (means[n]["mean_iou"], -CNN_PAIR.index(n)))
    vit, ref = means[VIT_ARMS[0]], means[reference]
    worse = vit["mean_iou"] < ref["mean_iou"] and vit["mean_assd_m"] > ref["mean_assd_m"]
    stop = {VIT_ARMS[0]: worse}
    if VIT_ARMS[1] in means:
        stop[VIT_ARMS[1]] = worse and not means[VIT_ARMS[1]]["mean_assd_m"] < vit["mean_assd_m"]
    return {
        "applicable": True,
        "reference": reference,
        "fires": len(shared),
        "fold0": means,
        "pass": not worse,
        "stop": stop,
        "decision": "cancel folds 1 to 4 of the stopped arms" if worse else "continue",
    }


def write_stopped(runs: Path, g8: Mapping[str, Any]) -> list[Path]:
    """Write RUNS/stretch/<arm>/stopped.json for every arm that G8 stops."""
    written = []
    for name, stop in g8.get("stop", {}).items():
        if not stop:
            continue
        folder = Path(runs) / oof.STRETCH_DIR / name
        folder.mkdir(parents=True, exist_ok=True)
        payload = {
            "rule": "G8: fold 0 worse than the reference on mean IoU and "
            "mean ASSD; R11c continues only if its fold-0 mean ASSD is below R11's",
            "reference": g8["reference"],
            "fires": g8["fires"],
            "fold0": {n: g8["fold0"][n] for n in (name, g8["reference"])},
        }
        path = folder / oof.STOPPED_FILE
        path.write_text(json.dumps(neg_eval.plain(payload), indent=2) + "\n")
        written.append(path)
    return written


def gate_g10(arms: Mapping[str, Arm], ev_cfg: Mapping[str, Any], gates_cfg) -> dict[str, Any]:
    """G10: keep the Canon mixers (R11c) only if R11c beats R11 on mean ASSD by at least
    `g10.min_assd_gain`, CI excluding 0, with the CI lower bound of the IoU difference above
    `g9.min_iou_diff_ci_low`. Otherwise R11 enters G9."""
    r11, r11c = arms.get(VIT_ARMS[0]), arms.get(VIT_ARMS[1])
    usable = [a.name for a in (r11, r11c) if a is not None and a.complete]
    if VIT_ARMS[1] not in usable:
        kept = VIT_ARMS[0] if VIT_ARMS[0] in usable else None
        return not_applicable("R11c is not scored", kept=kept)
    if VIT_ARMS[0] not in usable:
        return {
            **not_applicable("R11 is not scored"),
            "kept": VIT_ARMS[1],
        }
    comparison, reason = _try(compare, r11c.oof, r11.oof, ev_cfg)
    if comparison is None:
        return not_applicable(reason, kept=VIT_ARMS[0])
    rule = assd_rule(comparison["assd_m"], float(gates_cfg["g10"]["min_assd_gain"]))
    low = float(gates_cfg["g9"]["min_iou_diff_ci_low"])
    rule["checks"]["iou_ci_low"] = bool(comparison["iou"]["ci_low"] > low)
    passed = all(rule["checks"].values())
    return {
        "applicable": True,
        "candidate": VIT_ARMS[1],
        "against": VIT_ARMS[0],
        "pass": passed,
        "kept": VIT_ARMS[1] if passed else VIT_ARMS[0],
        "checks": rule["checks"],
        "assd_gain": rule["assd_gain"],
        "comparison": comparison,
    }


def gate_g9(
    arms: Mapping[str, Arm],
    kept: str | None,
    selected: str | None,
    baselines: Mapping[str, pd.DataFrame],
    best: str | None,
    ev_cfg: Mapping[str, Any],
    gates_cfg: Mapping[str, Any],
    k: int,
    null_swap_kept: bool,
) -> dict[str, Any]:
    """G9: the ViT arm kept by G10 replaces the selected configuration only if, on the fires
    both scored: mean ASSD lower with the CI of the difference below 0; CI lower bound of the
    IoU difference above `g9.min_iou_diff_ci_low`; empty predictions not more; all k folds
    complete; and the ViT arm passes the G1 rule against the best baseline. If G4 dropped the
    null and swap pairs, the ViT arms replace nothing."""
    if kept is None:
        return not_applicable("no ViT arm is scored")
    if selected is None:
        return not_applicable("the CNN gates selected no configuration", candidate=kept)
    if not null_swap_kept:
        return not_applicable("G4 dropped the null and swap pairs", candidate=kept)
    arm = arms[kept]
    comparison, reason = _try(compare, arm.oof, arms[selected].oof, ev_cfg)
    if comparison is None:
        return not_applicable(reason, candidate=kept)
    g1 = gate_g1(kept, arm.oof, baselines, best, ev_cfg, gates_cfg["g1"])
    checks = {
        "assd_ci_below_0": bool(comparison["assd_m"]["ci_high"] < 0.0),
        "iou_ci_low": bool(
            comparison["iou"]["ci_low"] > float(gates_cfg["g9"]["min_iou_diff_ci_low"])
        ),
        "empty_not_more": comparison["empty"]["a"] <= comparison["empty"]["b"],
        "all_folds": arm.scored == list(range(k)),
        "passes_g1": g1.get("pass") is True,
    }
    passed = all(checks.values())
    return {
        "applicable": True,
        "candidate": kept,
        "against": selected,
        "pass": passed,
        "decision": f"ship the {kept} fold models" if passed else "ship the CNN fold models",
        "checks": checks,
        "g1": g1,
        "comparison": comparison,
    }


def experiment_decision(
    name: str,
    base: pd.DataFrame,
    variant: pd.DataFrame,
    ev_cfg: Mapping[str, Any],
    exp_cfg: Mapping[str, Any],
) -> dict[str, Any]:
    """Decision rule of an experiment without training: test-time flips, or
    the mean-logit ensemble of the selected CNN and the ViT arm. `base` and `variant` are
    per-fire tables in the OOF form (canonical rows of the same fires; columns Event_ID, pair,
    cluster, unit, fold, year, iou, assd_m, empty). Adopted only if the paired bootstrap of
    variant - base gives an IoU CI lower bound above `experiments.min_iou_gain_ci_low`, the
    mean ASSD of the variant is not above that of the base, and the variant has no more empty
    predictions than the base on the fires both scored (the rule of G1 and G9)."""
    iou = metric_diff(variant, base, "iou", ev_cfg)
    assd = metric_diff(variant, base, "assd_m", ev_cfg)
    empty = empty_counts(variant, base)
    checks = {
        "iou_gain_ci_low": bool(iou["ci_low"] > float(exp_cfg["min_iou_gain_ci_low"])),
        "assd_not_worse": bool(assd["mean_a"] <= assd["mean_b"]),
        "empty_not_more": empty["a"] <= empty["b"],
    }
    adopt = all(checks.values())
    return {
        "experiment": name,
        "adopt": adopt,
        "rule": dict(exp_cfg),
        "checks": checks,
        "iou": iou,
        "assd_m": assd,
        "empty": empty,
        "note": oof.NOTE,
    }


# ------------------------------------------------------------------ G1 by period (report only)


PERIODS = ("before_holdout", "after_holdout")
BY_PERIOD_METRICS = ("iou", "assd_m")  # the metrics of the report by period and by year


def period_years(years: Collection[int], holdout_years: Collection[int]) -> dict[str, list[int]]:
    """The ignition years of each period of the G1 report, from `splits.holdout_years` only.

    `years` are the ignition years in the tables. before_holdout: the years below the smallest
    hold-out year; after_holdout: the years above the largest one. A year between two hold-out
    years is in no period (`in_no_period`); a hold-out year is never in a period.
    `holdout_years` must not be empty."""
    held = sorted({int(y) for y in holdout_years})
    seen = sorted({int(y) for y in years} - set(held))
    return {
        "before_holdout": [y for y in seen if y < held[0]],
        "after_holdout": [y for y in seen if y > held[-1]],
        "in_no_period": [y for y in seen if held[0] < y < held[-1]],
    }


def not_reported(reason: str, **extra: Any) -> dict[str, Any]:
    """A part of the G1 report by period that has no result. It decides no gate."""
    return {"applicable": False, "rule_met": None, "reason": reason, **extra}


def _of_years(rows: pd.DataFrame, years: Collection[int]) -> pd.DataFrame:
    return rows[rows["year"].isin([int(y) for y in years])]


def _fires(rows: pd.DataFrame) -> int:
    return int(rows.loc[rows["pair"] == "canonical", "Event_ID"].nunique())


def _baseline_rows(
    baselines: Mapping[str, pd.DataFrame], years: Collection[int], where: str
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """The canonical-pair rows of each baseline of G1_BASELINES on the fires of `years`, and a
    not-applicable entry for each baseline without such rows."""
    rows, missing = {}, {}
    for key in G1_BASELINES:
        if key not in baselines:
            continue
        part = _of_years(baselines[key], years)
        if (part["pair"] == "canonical").any():
            rows[key] = part
        else:
            missing[key] = not_reported(f"{key} has no rows {where}")
    return rows, missing


def g1_rule_report(
    a: pd.DataFrame, b: pd.DataFrame, ev_cfg: Mapping[str, Any], g1_cfg: Mapping[str, Any]
) -> dict[str, Any]:
    """`g1_rule` of a against b in the short form of the report: `rule_met`, the checks, the
    ASSD gain, the empty counts, and the paired IoU and ASSD (m) comparisons (`metric_diff`)."""
    rule = g1_rule(a, b, ev_cfg, g1_cfg)
    comparison = rule["comparison"]
    return {
        "applicable": True,
        "rule_met": rule["pass"],
        "checks": rule["checks"],
        "assd_gain": rule["assd_gain"],
        "empty": comparison["empty"],
        **{metric: comparison[metric] for metric in BY_PERIOD_METRICS},
    }


def subset_g1(
    table: pd.DataFrame,
    baselines: Mapping[str, pd.DataFrame],
    years: Collection[int],
    where: str,
    ev_cfg: Mapping[str, Any],
    g1_cfg: Mapping[str, Any],
) -> dict[str, Any]:
    """The G1 rule of one candidate on its fires of `years` (report only): the fire count, the
    best baseline of that subset (`best_baseline`), `rule_met` against it, and `g1_rule_report`
    against every baseline with rows there. `where` names the subset in the reasons."""
    rows = _of_years(table, years)
    fires = _fires(rows)
    if fires == 0:
        return not_reported(f"the candidate has no fire {where}", fires=0)
    parts, against = _baseline_rows(baselines, years, where)
    for key, part in parts.items():
        result, reason = _try(g1_rule_report, rows, part, ev_cfg, g1_cfg)
        against[key] = result if result is not None else not_reported(reason)
    best = best_baseline(rows, parts, ev_cfg)
    out: dict[str, Any] = {"applicable": True, "fires": fires, "best_baseline": best["best"]}
    if best["best"] is None:
        out |= {"rule_met": None, "reason": f"no baseline has a shared fire {where}"}
    else:
        out["rule_met"] = against[best["best"]].get("rule_met")
    return out | {"ranking": best["ranking"], "against": dict(sorted(against.items()))}


def by_period_note(holdout_years: Sequence[int], ready_made: Sequence[str]) -> str:
    """The note of the G1 report by period, in plain English. Years come from the config."""
    held = ", ".join(str(y) for y in holdout_years)
    models = " and ".join(ready_made) if ready_made else "the ready-made models"
    return (
        "Report only. This block decides no gate. The G1 decision is gates.G1, on all "
        "development fires. Here the G1 rule is applied to the development fires of two "
        f"periods. The periods come from splits.holdout_years ({held}). before_holdout: the "
        f"ignition year is before {holdout_years[0]}. after_holdout: the ignition year is after "
        f"{holdout_years[-1]}. The hold-out fires are not used. rule_met is the result of the "
        "G1 rule on one period. It is not a gate decision. Why this block: the caveat of this "
        f"file gives the years of the fires that {models} were trained on. We did not check "
        "this statement. If that statement holds, and all "
        f"those years are before {holdout_years[0]}, then {models} can have seen fires of "
        "before_holdout and no fire of after_holdout. Then their scores on before_holdout can "
        "be too high, and the comparison on after_holdout is the fairer one. This block does "
        "not compare the years of the caveat with the periods: check them against `periods`. "
        "by_year gives the same comparison for each ignition year. A year has fewer fires, so "
        "its confidence intervals are wider."
    )


def g1_by_period(
    arms: Mapping[str, Arm],
    choice: Mapping[str, Any],
    sel: Mapping[str, Any],
    baselines: Mapping[str, pd.DataFrame],
    lookup: pd.DataFrame,
    holdout_years: Sequence[int],
    ev_cfg: Mapping[str, Any],
    g1_cfg: Mapping[str, Any],
    ready_made: Sequence[str] = (),
) -> dict[str, Any]:
    """The G1 comparison of the development fires before and after the hold-out years, and by
    ignition year (report only; it decides no gate and changes no other part of the gate file).

    Candidates: the R1/R2 winner, and the selected arm (`selection`) when it is another arm
    and it is scored. For each candidate, `subset_g1` on each period (`period_years`) and on
    each ignition year of the tables (`lookup`). Differences are a - b, where a is the
    candidate; ASSD in metres (fire UTM CRS), IoU unitless; bootstrap over the groups of
    `evaluator.bootstrap.unit`. No winner, or no hold-out year in the config, gives a
    not-applicable block with the reason."""
    held = sorted({int(y) for y in holdout_years})
    years = sorted({int(y) for y in lookup["year"].dropna()}) if "year" in lookup else []
    out: dict[str, Any] = {
        "report_only": True,
        "holdout_years": held,
        "rule": dict(g1_cfg),
        "differences": "a - b: a is the candidate, b the baseline; ASSD in metres, IoU unitless",
        "ready_made_baselines": list(ready_made),
    }
    if not held:
        reason = "splits.holdout_years is empty, so there are no periods"
        note = "Report only. This block decides no gate."
        return out | {"note": note, "applicable": False, "reason": reason, "candidates": {}}
    out["note"] = by_period_note(held, ready_made)
    periods = period_years(years, held)
    out["periods"] = periods
    winner = choice.get("winner")
    selected = sel.get("arm")
    out["selected"] = {"arm": selected, "status": sel.get("status"), "compared": False}
    if winner is None:
        reason = str(choice.get("reason") or "no R1/R2 winner")
        return out | {"applicable": False, "reason": reason, "candidates": {}}
    roles = {winner: ["r1_r2_winner"]}
    if selected == winner:
        roles[winner].append("selected")
        out["selected"]["compared"] = True
    elif selected is not None:
        arm = arms.get(selected)
        if arm is not None and arm.complete:
            roles[selected] = ["selected"]
            out["selected"]["compared"] = True
        else:
            out["selected"]["reason"] = f"{selected} is not scored"
    candidates = {}
    for name, role in roles.items():
        table = arms[name].oof
        entry: dict[str, Any] = {"roles": role, "periods": {}, "by_year": {}}
        for period in PERIODS:
            where = f"in {period} (years {periods[period]})"
            entry["periods"][period] = subset_g1(
                table, baselines, periods[period], where, ev_cfg, g1_cfg
            )
        for year in years:
            part = subset_g1(table, baselines, [year], f"in {year}", ev_cfg, g1_cfg)
            period = next((p for p in PERIODS if year in periods[p]), None)
            entry["by_year"][str(year)] = {"period": period, **part}
        candidates[name] = entry
    return out | {"applicable": True, "candidates": candidates}


def by_period_lines(block: Mapping[str, Any], ci: float) -> list[str]:
    """One or two lines of the command output for the R1/R2 winner after the hold-out years
    (report only): fires, the best baseline of that period, rule_met, and the IoU and ASSD
    differences with their confidence intervals."""
    head = "report only (no gate), G1 rule after the hold-out years"
    if not block.get("applicable"):
        return [f"{head}: n/a ({block.get('reason')})"]
    name = next(n for n, c in block["candidates"].items() if "r1_r2_winner" in c["roles"])
    entry = block["candidates"][name]["periods"][PERIODS[1]]
    years = block["periods"][PERIODS[1]]
    if not entry.get("applicable"):
        return [f"{head} {years}: {name}: n/a ({entry['reason']})"]
    best = entry["best_baseline"]
    first = f"{head} {years}: {name}, {entry['fires']} fires, best baseline {best}"
    if best is None:
        return [f"{first} ({entry['reason']})"]
    lines = [f"{first}, rule met: {entry['rule_met']}"]
    result = entry["against"][best]
    if not result.get("applicable"):
        return lines
    level = f"{100 * float(ci):g}% CI"

    def number(value: Any, digits: int) -> str:
        if value is None or not math.isfinite(float(value)):
            return "n/a"
        return f"{float(value):+.{digits}f}"

    iou, assd = result["iou"], result["assd_m"]
    lines.append(
        f"{head}: {name} - {best}: IoU {number(iou['mean'], 4)} ({level} "
        f"{number(iou['ci_low'], 4)} to {number(iou['ci_high'], 4)}); ASSD "
        f"{number(assd['mean'], 1)} m ({level} {number(assd['ci_low'], 1)} to "
        f"{number(assd['ci_high'], 1)} m); {iou['n']} fires, {iou['n_groups']} bootstrap groups"
    )
    return lines


# --------------------------------------------------------------------------------- gate file


def pair_summary(rows: pd.DataFrame, pair: str) -> dict[str, Any]:
    """`oof.summary` of one pair. When `rows` has the columns PLATFORM_COLUMNS (a platforms
    table was joined), it also gives the metrics by platform of the pre and of the post image
    (`by_platform_pre`, `by_platform_post`), in the form of the other breakdowns of
    `oof.summary`: string keys, "none" for a fire without a value. Without those columns the
    result is `oof.summary` unchanged."""
    out = oof.summary(rows, pair)
    if not all(c in rows.columns for c in PLATFORM_COLUMNS):
        return out
    note = out.pop("note")
    part = rows[rows["pair"] == pair]
    for column in PLATFORM_COLUMNS:
        # oof._key and oof._metrics: the same keys and metrics as the breakdowns of oof.summary.
        out[f"by_{column}"] = {
            oof._key(key): oof._metrics(group)
            for key, group in part.groupby(column, sort=True, dropna=False)
        }
    out["note"] = note
    return out


def arm_summaries(arm: Arm) -> dict[str, Any]:
    if arm.oof is None:
        return {}
    out = {"canonical": pair_summary(arm.oof, "canonical")}
    if (arm.oof["pair"] == "delay").any():
        out["delay"] = pair_summary(arm.oof, "delay")
    return out


def baseline_summary(rows: pd.DataFrame) -> dict[str, Any]:
    out = {"method": str(rows["method"].iloc[0]) if len(rows) else None}
    for pair in oof.PAIRS:
        if (rows["pair"] == pair).any():
            out[pair] = pair_summary(rows, pair)
    return out


def selection(
    winner: str | None, g4: Mapping[str, Any], cnn_gates: Mapping[str, Mapping[str, Any]]
) -> dict[str, Any]:
    """The configuration that the CNN gates select (before G9)."""
    if winner is None:
        return {"status": "pending", "arm": None, "reason": "no R1/R2 winner"}
    base = winner
    if g4.get("applicable") and g4["pass"] is False:
        base = NULL_SWAP_ABLATION
    passed = [cnn_gates[g]["candidate"] for g in cnn_gates if cnn_gates[g].get("replaces_parent")]
    if not passed:
        return {"status": "decided", "arm": base, "replacements_passed": []}
    if len(passed) == 1:
        return {"status": "decided", "arm": passed[0], "replacements_passed": passed}
    return {
        "status": "needs_decision",
        "arm": base,
        "replacements_passed": passed,
        "reason": "more than one arm passed its gate; their combination was never trained",
    }


def open_arms(
    arms: Mapping[str, Arm], train_cfg: Mapping[str, Any], skipped: Collection[str] = ()
) -> list[str]:
    """The arms that can still add scored folds before the cut-off: each arm of
    `gates.arm_order` and each arm with arch b5 (R0) that is not complete, not stopped by G8
    and not named in `skipped` (arms the caller knows will not run, for example after a failed
    smoke run). R11c is not open when R11 was stopped by G8 and R11c never started: it starts
    only when R11 passes G8."""
    names = [str(a) for a in train_cfg["gates"]["arm_order"]]
    names += [n for n, s in train_cfg["runs"].items() if s.get("arch") == "b5"]
    first = arms.get(VIT_ARMS[0])
    out = []
    for name in dict.fromkeys(names):
        arm = arms.get(name)
        if name in skipped or (arm is not None and (arm.complete or arm.stopped is not None)):
            continue
        never_started = arm is None or not arm.started
        stopped_first = first is not None and first.stopped is not None
        if name == VIT_ARMS[1] and never_started and stopped_first:
            continue
        out.append(name)
    return out


def build_gate_file(
    runs: Path,
    baseline_tables: Sequence[pd.DataFrame],
    data_cfg: Mapping[str, Any],
    train_cfg: Mapping[str, Any],
    onnx_cfg: Mapping[str, Any],
    neg_cfg: Mapping[str, Any],
    neg_tables: Sequence[pd.DataFrame] = (),
    now: dt.datetime | None = None,
    skipped: Collection[str] = (),
    platforms_path: Path | None = None,
) -> dict[str, Any]:
    """Every arm with its folds, the baselines, the R1/R2 choice, G1 to G11 and the no-fire
    false-positive fractions, as one JSON-ready dict.

    The file is preliminary while an arm can still add folds before the cut-off (`open_arms`;
    `skipped` names arms that will not run), and while a pinned ONNX baseline has no rows in
    the baseline tables (`missing_pinned`: then `baseline_notes.missing_pinned` and
    `gates.G1.missing_baselines` list it; G1 is computed as before on the other baselines). It
    is final when neither holds: the cut-off has passed, or every arm of `gates.arm_order` and
    R0 is complete, stopped or skipped, and every pinned baseline has rows.

    The platforms table is `platforms_path`, else `runs`/platforms.parquet when that file
    exists. With a table, the dict has the key `platforms` (`read_platforms`, plus `missing`:
    pair -> Event_IDs of the arm and baseline tables that the table lacks); without one it has
    no such key and no platform breakdown."""
    ev_cfg, gates_cfg = train_cfg["evaluator"], train_cfg["gates"]
    k = int(data_cfg["folds"]["k"])
    # The cut-off has no time zone in the config; it is read as local time of the machine that
    # builds the gate file. `now` is naive local time too.
    now = now or dt.datetime.now()
    cutoff = dt.datetime.fromisoformat(str(gates_cfg["cutoff"]))
    arms = load_arms(runs, train_cfg, k, data_cfg["splits"]["holdout_years"], cutoff)
    lookup = fire_lookup(arms)
    baselines, base_notes = load_baselines(baseline_tables, baseline_ids(onnx_cfg), lookup, ev_cfg)
    missing = missing_pinned(onnx_cfg, baselines)
    if missing:
        base_notes["missing_pinned"] = missing
    if platforms_path is None and (Path(runs) / platforms.PLATFORMS_FILE).is_file():
        platforms_path = Path(runs) / platforms.PLATFORMS_FILE
    platform_info = None
    if platforms_path is not None:
        platform_table, platform_info = read_platforms(Path(platforms_path), ev_cfg)
        if platform_table is not None:
            for arm in arms.values():
                if arm.oof is not None:
                    arm.oof = add_platforms(arm.oof, platform_table)
            baselines = {key: add_platforms(t, platform_table) for key, t in baselines.items()}
            scored = [arm.oof for arm in arms.values() if arm.oof is not None]
            platform_info["missing"] = platform_gaps([*scored, *baselines.values()], platform_table)
    b5 = [n for n, s in train_cfg["runs"].items() if s.get("arch") == "b5"]
    for name in b5:
        if name in arms and arms[name].complete:
            baselines["B5"] = arms[name].oof.assign(method=name)

    choice = choose_winner(arms)
    winner = choice["winner"]
    gates: dict[str, Any] = {}
    best: dict[str, Any] = {"best": None, "ranking": []}
    if winner is None:
        for key in GATE_FILE_KEYS:
            gates[key] = not_applicable(choice["reason"])
        gates["G8"] = gate_g8(runs)
        null_swap_kept = True
        sel = selection(None, {}, {})
    else:
        best = best_baseline(arms[winner].oof, baselines, ev_cfg)
        gates["G1"] = gate_g1(
            winner, arms[winner].oof, baselines, best["best"], ev_cfg, gates_cfg["g1"]
        )
        gates["G4"] = gate_g4(arms, winner, ev_cfg)
        null_swap_kept = gates["G4"]["pass"] is not False
        gates["G3"] = gate_ablation(
            "G3",
            arms,
            winner,
            ev_cfg,
            float(gates_cfg["g3"]["min_assd_gain"]),
            null_swap_kept,
            False,
        )
        gates["G5"] = gate_ablation(
            "G5",
            arms,
            winner,
            ev_cfg,
            float(gates_cfg["g5"]["min_assd_gain"]),
            null_swap_kept,
            True,
        )
        gates["G6"] = gate_ablation(
            "G6",
            arms,
            winner,
            ev_cfg,
            float(gates_cfg["g6"]["min_assd_gain"]),
            null_swap_kept,
            False,
        )
        gates["G11"] = gate_g11(
            arms,
            winner,
            baselines,
            best["best"],
            ev_cfg,
            gates_cfg,
            train_cfg["aux"]["fuel"],
            null_swap_kept,
        )
        cnn = {g: gates[g] for g in ("G3", "G5", "G6", "G11")}
        sel = selection(winner, gates["G4"], cnn)
        gates["G8"] = gate_g8(runs)
        gates["G10"] = gate_g10(arms, ev_cfg, gates_cfg)
        selected = sel["arm"] if sel["status"] == "decided" else None
        gates["G9"] = gate_g9(
            arms,
            gates["G10"].get("kept"),
            selected,
            baselines,
            best["best"],
            ev_cfg,
            gates_cfg,
            k,
            null_swap_kept,
        )
        if gates["G9"].get("pass"):
            sel = sel | {"arm": gates["G9"]["candidate"], "by": "G9"}
    if winner is not None and gates["G1"].get("pass") is False:
        sel = sel | {"g1_failed": True, "release": f"the best baseline {best['best']}"}
    if missing:
        # G1 is computed as before, on the baselines that have rows; the file is not final.
        gates["G1"]["missing_baselines"] = missing
    # Report only: computed after every gate and the selection, from the same tables, which it
    # does not change.
    ready_made = sorted(set(baseline_ids(onnx_cfg).values()) - set(SPECTRAL_IDS.values()))
    try:
        by_period = g1_by_period(
            arms,
            choice,
            sel,
            baselines,
            lookup,
            data_cfg["splits"]["holdout_years"],
            ev_cfg,
            gates_cfg["g1"],
            ready_made,
        )
    except Exception as error:
        # A broad catch is right for this one call only: this block decides nothing, and an
        # error in it must not stop the gate file. The gates and the selection above are
        # already computed and are always written; the error goes into the block. Every gate
        # computation stays outside this catch, so an error there still stops the program.
        by_period = {
            "report_only": True,
            "applicable": False,
            "reason": f"the report failed ({type(error).__name__}: {error})",
            "candidates": {},
        }

    g7_path = Path(runs) / G7_REPORT
    still_open = open_arms(arms, train_cfg, skipped) if now < cutoff else []
    reasons = []
    if still_open:
        reasons.append(
            f"written before the cut-off {gates_cfg['cutoff']}; arms still open: "
            + ", ".join(still_open)
        )
    if missing:
        reasons.append(
            "pinned baselines without rows in the baseline tables: "
            + ", ".join(missing)
            + " (G1 compares with the best of B1, B2, B3, B5, B6, B7; it is computed here "
            "without them)"
        )
    out = {
        "version": "v1",
        "generated_local": now.strftime("%Y-%m-%dT%H:%M:%S"),
        "cutoff": str(gates_cfg["cutoff"]),
        "preliminary": bool(reasons),
        "open_arms": still_open,
        "skipped_arms": sorted(str(s) for s in skipped),
        "preliminary_note": "; ".join(reasons) if reasons else None,
        "k": k,
        "note": oof.NOTE,
        "caveat": CAVEAT,
        "bootstrap": dict(ev_cfg["bootstrap"]) | {"group_column": oof.group_column(ev_cfg)},
        "arm_order": list(gates_cfg["arm_order"]),
        "arms": {n: a.listing(k) | {"summary": arm_summaries(a)} for n, a in arms.items()},
        "baselines": {key: baseline_summary(rows) for key, rows in sorted(baselines.items())},
        "baseline_notes": base_notes,
        "r1_r2": choice,
        "best_baseline": best,
        "gates": gates,
        "selection": sel,
        "g1_by_period": by_period,
        "g7_report": json.loads(g7_path.read_text()) if g7_path.is_file() else None,
        "no_fire": neg_eval.report(runs, neg_tables, k, ev_cfg, str(neg_cfg["sets"]["dev"])),
    }
    if platform_info is not None:
        out["platforms"] = platform_info
    return out


def _split_paths(values: Sequence[str]) -> list[Path]:
    return [Path(p.strip()) for v in values for p in v.split(",") if p.strip()]


def _gate_file(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Gates G1 to G11 on OOF scores.")
    parser.add_argument("--runs", required=True)
    parser.add_argument("--baselines", action="append", default=[], help="comma list of tables")
    parser.add_argument(
        "--neg-baselines", action="append", default=[], help="neg_eval score tables"
    )
    parser.add_argument("--out", required=True, help="RUNS/gates_v1.json")
    parser.add_argument("--config", default="configs/data_v1.yaml")
    parser.add_argument("--train-config", default="configs/train_v1.yaml")
    parser.add_argument("--onnx-config", default=ONNX_CONFIG)
    parser.add_argument("--negatives-config", default=neg_eval.NEGATIVES_CONFIG)
    parser.add_argument(
        "--skipped",
        action="append",
        default=[],
        metavar="ARMS",
        help="comma list of arms that will not run (they do not keep the file preliminary)",
    )
    parser.add_argument(
        "--platforms",
        default=None,
        help=f"platforms table (burnmap.train.platforms); default: RUNS/{platforms.PLATFORMS_FILE} "
        "when it exists",
    )
    args = parser.parse_args(argv)
    data_cfg, train_cfg = load_config(args.config), load_config(args.train_config)
    onnx_cfg, neg_cfg = load_config(args.onnx_config), load_config(args.negatives_config)
    skipped = {n.strip() for value in args.skipped for n in value.split(",") if n.strip()}
    paths = _split_paths(args.baselines)
    missing = [str(p) for p in [*paths, *_split_paths(args.neg_baselines)] if not p.is_file()]
    if missing:
        print(f"FAILED: missing tables {missing}")
        return 1
    neg_tables = [pd.read_parquet(p) for p in _split_paths(args.neg_baselines)]
    dev_set = str(neg_cfg["sets"]["dev"])
    for table in neg_tables:
        if "set" not in table.columns or (table["set"] != dev_set).any():
            print(f"FAILED: a no-fire baseline table holds rows of a set other than {dev_set}")
            return 1
    try:
        result = build_gate_file(
            Path(args.runs),
            [pd.read_parquet(p) for p in paths],
            data_cfg.values,
            train_cfg.values,
            onnx_cfg.values,
            neg_cfg.values,
            neg_tables,
            skipped=skipped,
            platforms_path=Path(args.platforms) if args.platforms else None,
        )
    except ValueError as error:
        print(f"FAILED: {error}")
        return 1
    result["config_sha256"] = {
        "data": data_cfg.sha256,
        "train": train_cfg.sha256,
        "onnx": onnx_cfg.sha256,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(neg_eval.plain(result), indent=2, allow_nan=False) + "\n")
    print(f"R1/R2 winner: {result['r1_r2']['winner']} ({result['r1_r2']['reason']})")
    print(f"best baseline: {result['best_baseline']['best']}")
    if result["baseline_notes"].get("missing_pinned"):
        print(
            "missing baselines: "
            + ", ".join(result["baseline_notes"]["missing_pinned"])
            + " (pinned in configs/baselines_onnx_v1.yaml, no rows in the baseline tables; G1 "
            "is computed without them and the gate file is preliminary)"
        )
    for key in GATE_FILE_KEYS:
        gate = result["gates"][key]
        state = "n/a" if not gate.get("applicable") else ("PASS" if gate["pass"] else "FAIL")
        print(f"{key}: {state}" + (f" ({gate['reason']})" if gate.get("reason") else ""))
    for line in by_period_lines(result["g1_by_period"], result["bootstrap"]["ci"]):
        print(line)
    for name, arm in result["arms"].items():
        print(
            f"arm {name}: scored folds {arm['folds_scored']}, scored {arm['scored']} {arm['note']}"
        )
    print(f"selection: {json.dumps(neg_eval.plain(result['selection']))}")
    if "platforms" in result:
        info = result["platforms"]
        state = "used" if info["used"] else f"not used ({info['note']})"
        gaps = sum(len(ids) for ids in info.get("missing", {}).values())
        print(f"platforms: {info['path']} {state}; fire-pairs without a row: {gaps}")
    if result["preliminary"]:
        print(f"note: preliminary: {result['preliminary_note']}")
    print(f"wrote {out}")
    return 0


def _g8(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="G8: early stop of the ViT arms.")
    parser.add_argument("--runs", required=True)
    parser.add_argument("--write-stopped", action="store_true", help="write stopped.json files")
    args = parser.parse_args(argv)
    result = gate_g8(Path(args.runs))
    print(json.dumps(neg_eval.plain(result), indent=2))
    if args.write_stopped and result.get("applicable"):
        for path in write_stopped(Path(args.runs), result):
            print(f"wrote {path}")
    return 0 if result.get("applicable") else 1


PARENT_BASIS = "comparison"  # the only basis on which `gates parent` names a parent


def strict_parent(arms: Mapping[str, Arm], k: int) -> dict[str, Any]:
    """The parent of the arms with `arch: parent` (the R1/R2 arm with the higher OOF mean
    per-fire IoU), only from a comparison of both arms. Each arm of CNN_PAIR must have all k
    folds finished (`oof.fold_scored`), an OOF table that holds exactly those folds, and that
    table must not be older than the fold results it is built from (the held-out tables and
    run logs). Otherwise `winner` is None and `reason` says why: a win by default (one arm
    missing) is never a parent. With both arms ready, `choose_winner` decides (a tie keeps R1).
    """
    problems = []
    for name in CNN_PAIR:
        arm = arms.get(name)
        if arm is None or arm.folder is None:
            problems.append(f"{name} has no run folder")
            continue
        missing = [f for f in range(k) if f not in arm.scored]
        if missing:
            problems.append(f"{name} has no finished run for folds {missing}")
            continue
        if not arm.complete:
            problems.append(f"{name}: {arm.note or 'no complete OOF table'}")
            continue
        results = [oof.heldout_path(arm.folder, f) for f in range(k)]
        results += [arm.folder / f"fold{f}" / RUN_LOG for f in range(k)]
        newest = max(p.stat().st_mtime for p in results)
        if (arm.folder / "oof.parquet").stat().st_mtime < newest:
            problems.append(f"{name}: oof.parquet is older than its fold results; run oof again")
    if problems:
        return {"winner": None, "basis": None, "mean_iou": {}, "reason": "; ".join(problems)}
    return choose_winner(arms) | {"basis": PARENT_BASIS}


def _parent(argv: list[str]) -> int:
    """The parent of the arms with `arch: parent` (`strict_parent`), for a training script,
    which needs the parent arch to start R3, R8, R9, R10 and R12. The arms are read without
    `gates.cutoff`: the cut-off decides what the gate file scores, not which arch the parent
    arms train. With a parent, the output ends with `basis: comparison`, `means: R1=<iou>
    R2=<iou>` and `parent: <arm> <arch>`; without one with `parent: none (<reason>)`, exit 1.
    """
    parser = argparse.ArgumentParser(description="The R1/R2 winner: the parent arch.")
    parser.add_argument("--runs", required=True)
    parser.add_argument("--config", default="configs/data_v1.yaml")
    parser.add_argument("--train-config", default="configs/train_v1.yaml")
    args = parser.parse_args(argv)
    data_cfg = load_config(args.config).values
    train_cfg = load_config(args.train_config).values
    k = int(data_cfg["folds"]["k"])
    try:
        arms = load_arms(Path(args.runs), train_cfg, k, data_cfg["splits"]["holdout_years"])
    except ValueError as error:
        print(f"FAILED: {error}")
        return 1
    for name in CNN_PAIR:
        arm = arms.get(name)
        note = arm.note if arm is not None else "not in the config"
        print(
            f"arm {name}: scored folds {arm.scored if arm else []}, complete "
            f"{bool(arm and arm.complete)} {note}"
        )
    choice = strict_parent(arms, k)
    print(json.dumps(neg_eval.plain(choice)))
    if choice["winner"] is None:
        print(f"parent: none ({choice['reason']})")
        return 1
    print(f"reason: {choice['reason']}")
    print(f"basis: {choice['basis']}")
    print("means: " + " ".join(f"{n}={choice['mean_iou'][n]:.6f}" for n in CNN_PAIR))
    print(f"parent: {choice['winner']} {train_cfg['runs'][choice['winner']]['arch']}")
    return 0


def _experiment(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Decision rule of an experiment without training.")
    parser.add_argument("--name", required=True, help="for example tta_flips or cnn_vit_ensemble")
    parser.add_argument(
        "--base", required=True, help="per-fire table of the selected configuration"
    )
    parser.add_argument("--variant", required=True, help="per-fire table of the experiment")
    parser.add_argument("--out", required=True)
    parser.add_argument("--train-config", default="configs/train_v1.yaml")
    args = parser.parse_args(argv)
    train_cfg = load_config(args.train_config).values
    try:
        result = experiment_decision(
            args.name,
            pd.read_parquet(args.base),
            pd.read_parquet(args.variant),
            train_cfg["evaluator"],
            train_cfg["gates"]["experiments"],
        )
    except ValueError as error:
        print(f"FAILED: {error}")
        return 1
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(neg_eval.plain(result), indent=2, allow_nan=False) + "\n")
    print(f"{args.name}: adopt {result['adopt']} {result['checks']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "g8":
        return _g8(argv[1:])
    if argv and argv[0] == "parent":
        return _parent(argv[1:])
    if argv and argv[0] == "experiment":
        return _experiment(argv[1:])
    return _gate_file(argv)


if __name__ == "__main__":
    sys.exit(main())
