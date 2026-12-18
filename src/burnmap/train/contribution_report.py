"""Report MTBS perimeter agreement from saved results. Distances are in metres."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from burnmap.config import load_config
from burnmap.train import neg_eval, oof
from burnmap.train.onnx_eval import file_sha256


def historical(path: Path) -> str:
    """Render the saved hold-out decision report (2022 fires) without evaluating a model."""
    data = json.loads(path.read_text(encoding="utf-8"))
    lines = [
        "## Historical 2022 evaluation",
        "",
        "The early post-fire comparison was used to choose between R11 and R2. "
        "Treat the selected model's ASSD advantage as an upper estimate. "
        "The reference is the MTBS perimeter. These scores measure spatial agreement.",
        "",
        "| Method | Post image | Fires | Mean IoU | Mean ASSD (m) | Fires with ASSD |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for method, pairs in data["summaries"]["all"].items():
        if method.endswith("_now"):
            continue
        for pair, row in pairs.items():
            lines.append(
                f"| {method} | {pair} | {row['fires']} | {row['mean_iou']:.4f} "
                f"| {row['mean_assd_m']:.1f} | {row['n_assd_m']} |"
            )
    lines += [
        "",
        "| Method | No-fire scenes with false positives | Scored scenes |",
        "| --- | ---: | ---: |",
    ]
    for method, row in data["no_fire"].items():
        if not method.endswith("_now"):
            lines.append(f"| {method} | {row['scenes_with_fp']} | {row['n_scored']} |")
    if "prithvi_burnscars" not in data["summaries"]["all"]:
        lines += ["", "The historical evaluation has no score for Prithvi BurnScars (B7)."]
    if any(m in data["summaries"]["all"] for m in ("bmb_small", "prithvi_burnscars")):
        lines += [
            "",
            "The project records supervised HLS Burn Scars training on US fires "
            "from 2018 to 2021 for the ready-made models. These years overlap the "
            "development pool. The historical evaluation uses 2022 fires.",
        ]
    paired = data["c33"]
    lines += ["", "Paired R11 minus R2 differences on the early pair (95% spatial bootstrap CI):"]
    for key, precision in (("iou", 4), ("assd_m", 1)):
        stat = paired[key]
        lines.append(
            f"- {key}: {stat['mean']:.{precision}f} "
            f"[{stat['ci_low']:.{precision}f}, {stat['ci_high']:.{precision}f}], "
            f"{stat['n']} fires."
        )
    arm_file = path.parent / "test_arms.parquet"
    if arm_file.is_file():
        table = pd.read_parquet(arm_file)
        if table.duplicated(["method", "pair", "Event_ID"]).any():
            raise ValueError(f"{arm_file}: duplicate fire, method and pair")
        table = with_misses(table[table.method.isin(["R11", "R2"])])
        lines += [
            "",
            "| Arm | Pair | Complete misses | Fires with scored burn |",
            "| --- | --- | ---: | ---: |",
        ]
        for (arm, pair), rows in table.groupby(["method", "pair"], sort=True):
            lines.append(
                f"| {arm} | {pair} | {int(rows.miss_rate.sum())} | {rows.miss_rate.count()} |"
            )
    return "\n".join(lines)


def read_nested(root, arm, k, hashes):
    records, fires, negatives = [], [], []
    for fold in range(k):
        folder = root / arm / f"fold{fold}"
        info = json.loads((folder / "run_log.json").read_text(encoding="utf-8"))
        if info["arm"] != arm or info["outer_fold"] != fold:
            raise ValueError(f"{folder}: unexpected arm or fold")
        if any(info[key] != value for key, value in hashes.items()):
            raise ValueError(f"{folder}: config differs from the report configuration")
        for file, key, target in (
            ("heldout.parquet", "heldout_sha256", fires),
            ("heldout_neg.parquet", "heldout_neg_sha256", negatives),
        ):
            path = folder / file
            if info[key] != file_sha256(path):
                raise ValueError(f"{path}: file digest differs from the run record")
            frame = pd.read_parquet(path)
            if not frame["fold"].eq(fold).all():
                raise ValueError(f"{path}: contains a row from another fold")
            target.append(frame)
        fields = (
            "inner_fold",
            "seed",
            "folds_sha256",
            "cache_manifest_sha256",
            "partition_sha256",
            "inner_pair_ids_sha256",
            "outer_pair_ids_sha256",
            "norm_stats",
            "pos_weight",
            "crops_per_epoch",
            "fit_batches_per_epoch",
            "negatives_config_sha256",
            "lock_sha256",
            "source_sha256",
        )
        records.append({key: info[key] for key in fields})
    return records, pd.concat(fires, ignore_index=True), pd.concat(negatives, ignore_index=True)


def with_misses(frame):
    counts = frame[["tp_px", "fn_px"]]
    if counts.isna().any().any() or (counts < 0).any().any():
        raise ValueError("complete-miss rates require valid TP and FN counts")
    positive = (frame.tp_px + frame.fn_px) > 0
    return frame.assign(miss_rate=frame.tp_px.eq(0).astype(float).where(positive))


def compare_fires(reference, other, ev, name):
    reference, other = with_misses(reference), with_misses(other)
    keys = ["Event_ID", "pair"]
    ref_burn = reference.set_index(keys, verify_integrity=True).sort_index()
    cmp_burn = other.set_index(keys, verify_integrity=True).sort_index()
    if not ref_burn.index.equals(cmp_burn.index):
        raise ValueError(f"{name}: evaluated fire IDs differ")
    if not np.array_equal(ref_burn.tp_px + ref_burn.fn_px, cmp_burn.tp_px + cmp_burn.fn_px):
        raise ValueError(f"{name}: scored reference burn counts differ")
    lines = []
    for pair in oof.PAIRS:
        for metric in ("iou", "assd_m", "miss_rate"):
            paired = oof.paired_table(reference, other, metric, pair)
            a = paired[f"{metric}_a"].to_numpy(float)
            b = paired[f"{metric}_b"].to_numpy(float)
            valid = np.isfinite(a) & np.isfinite(b)
            stats = oof.paired_group_bootstrap(a, b, paired[oof.group_column(ev)], ev)
            precision = 1 if metric == "assd_m" else 4
            fmt = f"{{:.{precision}f}}".format
            mean_a = fmt(a[valid].mean()) if valid.any() else "NA"
            mean_b = fmt(b[valid].mean()) if valid.any() else "NA"
            lines.append(
                f"| {name} | {pair} | {metric} | {stats['n']}/{len(a)} | {mean_a} | {mean_b} "
                f"| {fmt(stats['mean'])} [{fmt(stats['ci_low'])}, {fmt(stats['ci_high'])}] |"
            )
    return lines


def compare_negatives(reference, other, ev, name):
    keys = ["Event_ID", "pair"]
    left = reference.set_index(keys, verify_integrity=True).sort_index()
    right = other.set_index(keys, verify_integrity=True).sort_index()
    if not left.index.equals(right.index) or not np.array_equal(left.scored_px, right.scored_px):
        raise ValueError(f"{name}: scored no-fire scenes or pixel counts differ")
    scored = left.scored_px > 0
    stats = neg_eval.compare(reference, other, ev)
    if not scored.any():
        return f"| {name} | 0 | NA | NA | NA |"
    return (
        f"| {name} | {scored.sum()} | {(left.fp_px[scored] > 0).sum()} "
        f"| {(right.fp_px[scored] > 0).sum()} | {stats['mean']:.5f} "
        f"[{stats['ci_low']:.5f}, {stats['ci_high']:.5f}] |"
    )


def matched_external(reference, external):
    """Restrict the independent B7 run to the development cohort used by the experiment."""
    keys = ["Event_ID", "pair"]
    if external.duplicated(keys).any():
        raise ValueError("B7 repeats a fire or scene and pair")
    matched = reference[keys].merge(external, on=keys, validate="one_to_one")
    if len(matched) != len(reference):
        raise ValueError("B7 has missing predictions for the nested evaluation cohort")
    return matched, len(external) - len(matched)


def nested_report(args) -> str:
    data = load_config(args.data_config)
    train = load_config(args.train_config)
    exp = load_config(args.experiment_config)
    hashes = {
        "data_config_sha256": data.sha256,
        "train_config_sha256": train.sha256,
        "experiment_config_sha256": exp.sha256,
    }
    k, ev = int(data["folds"]["k"]), train["evaluator"]
    records, base, neg = read_nested(args.runs, "r11", k, hashes)
    lines = [
        "## Nested development comparison",
        "",
        "Each outer spatial fold was scored after checkpoint selection. The reference arm "
        "is R11 trained under the same nested protocol. Differences are R11 minus comparator. "
        "Intervals are marginal paired bootstrap intervals over spatial units "
        f"({100 * ev['bootstrap']['ci']:g}%). A complete miss has TP = 0 and FN > 0. "
        "Its rate uses fires with at least one scored burned pixel. "
        "Boundary distances use fires with two finite measurements.",
        "",
        "| Comparator | Pair | Metric | Paired/total | R11 | Comparator | Difference [CI] |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    no_fire = [
        "",
        "| Comparator | Scored no-fire scenes | R11 with FP | Comparator with FP "
        "| Difference in mean FP fraction [scene bootstrap CI] |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for arm in args.arms:
        log, other, other_neg = read_nested(args.runs, arm, k, hashes)
        if log != records:
            raise ValueError(f"{arm}: partitions, seeds or input provenance differ from R11")
        lines += compare_fires(base, other, ev, arm)
        no_fire.append(compare_negatives(neg, other_neg, ev, arm))
    if args.b7:
        info = json.loads((args.b7 / "run.json").read_text(encoding="utf-8"))
        if (
            info["method"] != "prithvi_burnscars"
            or info["split"] != "train"
            or any(
                info[key] != hashes[key] for key in ("data_config_sha256", "train_config_sha256")
            )
        ):
            raise ValueError("B7 provenance differs from the nested evaluation")
        for key, filename in (("fires", "fires.parquet"), ("no_fire", "no_fire.parquet")):
            if file_sha256(args.b7 / filename) != info["table_sha256"][key]:
                raise ValueError(f"B7 {filename} digest differs from the run record")
        other = oof.normalize_pairs(pd.read_parquet(args.b7 / "fires.parquet"), ev)
        other, extra_fires = matched_external(base, other)
        other_neg, extra_neg = matched_external(neg, pd.read_parquet(args.b7 / "no_fire.parquet"))
        lines += compare_fires(base, other, ev, "B7")
        no_fire.append(compare_negatives(neg, other_neg, ev, "B7"))
        no_fire += [
            "",
            f"B7 had {extra_fires} additional fire-pair rows and {extra_neg} "
            "additional no-fire rows outside the nested cohort.",
        ]
    lines += no_fire
    lines += [
        "",
        "The post-only contrast estimates the value of supplying the first image "
        "under the same paired-data training recipe. B7 is an external pretrained "
        "comparison. Its supervised training fires can overlap development data. "
        "These metrics measure MTBS perimeter agreement and false alarms. They do "
        "not measure burn severity.",
    ]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    hist = sub.add_parser("historical", help="read the saved hold-out decision report only")
    hist.add_argument("--c33", type=Path, required=True)
    new = sub.add_parser("nested", help="compare complete runs on matched development folds")
    new.add_argument("--runs", type=Path, required=True)
    new.add_argument(
        "--arms",
        nargs="+",
        choices=("overlap", "fuel", "post-only"),
        default=["overlap", "fuel", "post-only"],
    )
    new.add_argument("--b7", type=Path, help="completed burnscars_baseline output folder")
    new.add_argument("--data-config", default="configs/data_v1.yaml")
    new.add_argument("--train-config", default="configs/train_v1.yaml")
    new.add_argument("--experiment-config", default="configs/vit_experiments_v1.yaml")
    for command in (hist, new):
        command.add_argument("--out", type=Path, help="new Markdown file; default is stdout")
    args = parser.parse_args(argv)
    report = historical(args.c33) if args.mode == "historical" else nested_report(args)
    if args.out is None:
        print(report)
    else:
        with args.out.open("x", encoding="utf-8") as stream:
            stream.write(report + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
