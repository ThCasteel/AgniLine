"""R11 paired crop diagnostics on held-out development fires.

Both commands score the same source pixels across all variants of a fire and pair.
`phase` moves both dates together in integer pixels and aligns the logits to the reference.
One-patch translations retain patch alignment but change token position and tile context.
`context` fixes the core at the same model coordinates and changes only its surroundings.
Scores describe these crops. Tile-wide cleanup can depend on objects outside the core.

    uv run --group train python -m burnmap.train.patch_diagnostics phase \
        --root DATA --runs RUNS --cache CACHE --weights WEIGHTS --event-id ID \
        --pair delay --out phase.json

Replace `phase` with `context` and provide a new output path for the second command.
Sizes, origins and offsets are in pixels of the per-fire UTM north grid, EPSG:326zz.
"""

import argparse
import hashlib
import json
import os
from collections.abc import Callable, Iterator
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from scipy.special import expit

from burnmap.config import data_root, load_config
from burnmap.data.folds import FOLDS_FILE
from burnmap.data.stage import git_commit
from burnmap.imagery.radiometry import valid_mask
from burnmap.train import dataset, evaluate
from burnmap.train.cache import FIRE, Cache
from burnmap.train.selection import logit_threshold


def phase_shifts(offsets: list[int], patch: int) -> list[tuple[int, int]]:
    """All subpatch row/column combinations followed by equal-phase translations."""
    if 0 not in offsets or len(set(offsets)) != len(offsets):
        raise ValueError("phase_offsets_px must include zero and have unique offsets")
    if any(int(x) != x or not 0 <= x < patch for x in offsets):
        raise ValueError("phase_offsets_px must be integers inside one patch")
    return [*product(sorted(offsets), repeat=2), (patch, 0), (0, patch), (patch, patch)]


def reflected_axis(start: int, size: int, length: int) -> tuple[np.ndarray, np.ndarray]:
    """Source indices and in-scene mask, including repeated reflections of short axes."""
    coords = np.arange(start, start + size)
    period = max(1, 2 * (length - 1))
    pos = coords % period
    return np.minimum(pos, period - pos), (coords >= 0) & (coords < length)


def center_pixel(label, observable, burned, chosen) -> tuple[int, int]:
    """Use an explicit in-scene centre or the labelled burn pixel closest to the burn centroid."""
    if chosen is not None:
        r, c = chosen
        if not (0 <= r < label.shape[0] and 0 <= c < label.shape[1]):
            raise ValueError(f"centre {chosen} outside scene {label.shape}")
        return int(r), int(c)
    r, c = np.nonzero((label == burned) & observable)
    if not r.size:
        raise ValueError("no observable labelled burn pixel; supply --center-px ROW COL")
    index = np.argmin((r - r.mean()) ** 2 + (c - c.mean()) ** 2)
    return int(r[index]), int(c[index])


def context_variants(
    tile: np.ndarray,
    valid: np.ndarray,
    core: tuple[slice, slice],
    fractions: list[float],
    seed: int,
    nodata: float,
) -> Iterator[tuple[str, np.ndarray, np.ndarray, float | None]]:
    """Preserve the core of both dates. Missing fractions apply to pair-valid surround pixels."""
    if any(not 0 < f <= 1 for f in fractions) or len(set(fractions)) != len(fractions):
        raise ValueError("context_missing_fractions must be unique fractions in (0, 1]")
    yield "original", tile, valid, None
    surround = np.ones_like(valid)
    surround[core] = False
    rotated = tile[:, ::-1, ::-1].copy()
    rotated[:, ~surround] = tile[:, ~surround]
    rotated_valid = np.where(surround, valid[::-1, ::-1], valid)
    yield "rotated_surround", rotated, rotated_valid, None
    pad = [(s.start, n - s.stop) for s, n in zip(core, valid.shape, strict=True)]
    for mode in ("edge", "reflect"):
        x = np.pad(tile[(slice(None), *core)], [(0, 0), *pad], mode=mode)
        yield f"{mode}_surround", x, np.pad(valid[core], pad, mode=mode), None
    order = np.random.default_rng(seed).permutation(np.flatnonzero(surround & valid))
    for fraction in fractions:
        indices = order[: round(fraction * order.size)]
        x = tile.copy(order="C")
        x.reshape(tile.shape[0], -1)[:, indices] = nodata
        keep = valid.copy()
        keep.flat[indices] = False
        yield "missing_surround", x, keep, fraction


def stage_scores(logits, observable, label, core, cut, ev_cfg, labels_cfg) -> dict[str, Any]:
    """Postprocess on the full tile. Score only observed, labelled source pixels in the core."""
    if logits.shape != label.shape or not np.isfinite(logits).all():
        raise ValueError(f"invalid logits for tile {label.shape}")
    truth = label[core].copy()
    truth[~observable[core]] = labels_cfg["ignore"]
    scored = truth != labels_cfg["ignore"]
    if not scored.any():
        raise ValueError("the common core contains no observable labelled pixel")
    values = logits[core][scored]
    burned = truth[scored] == labels_cfg["burned"]
    prob = expit(values.astype(np.float64))
    soft_tp = float(prob[burned].sum())
    soft_union = float(burned.sum() + prob[~burned].sum())
    result = {
        "scored_px": int(scored.sum()),
        "reference_burned_px": int(burned.sum()),
        "raw": {
            "max_logit": float(values.max()),
            "max_observable_tile_logit": float(logits[observable].max()),
            "max_reference_logit": float(values[burned].max()) if burned.any() else None,
            "mean_reference_logit": float(values[burned].mean()) if burned.any() else None,
            "soft_tp_px": soft_tp,
            "soft_iou": soft_tp / soft_union if soft_union else None,
        },
        "stages": {},
    }
    mask = (logits >= cut) & observable
    min_px = int(ev_cfg["min_component_px"])
    conn = int(ev_cfg["connectivity"])
    operations = (
        ("threshold", lambda x: x),
        ("majority", lambda x: evaluate.majority(x, ev_cfg)),
        ("components", lambda x: evaluate.remove_small_components(x, min_px, conn)),
        ("holes", lambda x: evaluate.fill_small_holes(x, min_px, conn)),
    )
    for name, operation in operations:
        mask = operation(mask)
        metrics = evaluate.raster_metrics(mask[core], truth, labels_cfg)
        result["stages"][name] = {
            "tile_pred_px": int(mask.sum()),
            "pred_px": metrics["tp_px"] + metrics["fp_px"],
            **{k: metrics[k] for k in ("iou", "tp_px", "fp_px", "fn_px")},
        }
    return result


def diagnose_crop(
    command: str,
    x: np.ndarray,
    valid: np.ndarray,
    in_scene: np.ndarray,
    label: np.ndarray,
    predict: Callable[[np.ndarray], np.ndarray],
    train: dict,
    labels: dict,
    settings: dict,
) -> list[dict]:
    """Score one union window. Its unshifted tile is at the southeast of the window."""
    tile = int(train["selection"]["tile_px"])
    patch = int(train["model"]["vit"]["patch_px"])
    size = int(settings["core_px"])
    margin = (tile - size) // 2
    shifts = [(0, 0)]
    pad = 0
    if command == "phase":
        shifts = phase_shifts(settings["phase_offsets_px"], patch)
        pad = patch
    if not 0 < size < tile or margin < pad or tile % patch:
        raise ValueError("core must fit every translated tile, with tile_px a multiple of patch_px")
    if x.shape[-2:] != (tile + pad, tile + pad) or valid.shape != x.shape[-2:]:
        raise ValueError("union window dimensions differ from tile_px plus the control shift")
    rows = []
    cut = logit_threshold(train["threshold"])
    baseline = None
    for dy, dx in shifts:
        oy, ox = pad - dy, pad - dx
        window = (slice(oy, oy + tile), slice(ox, ox + tile))
        core = (slice(margin + dy, margin + dy + size), slice(margin + dx, margin + dx + size))
        orig = x[(slice(None), *window)]
        original_valid = valid[window]
        obs = original_valid & in_scene[window]
        variants = [("phase", orig, original_valid, None)]
        if command == "context":
            variants = context_variants(
                orig,
                original_valid,
                core,
                settings["context_missing_fractions"],
                int(settings["context_seed"]),
                float(train["input"]["nodata_after_standardization"]),
            )
        for kind, data, input_valid, fraction in variants:
            logits = predict(data)
            metrics = stage_scores(
                logits,
                input_valid & in_scene[window],
                label[window],
                core,
                cut,
                train["evaluator"],
                labels,
            )
            support = obs[core] & (label[window][core] != labels["ignore"])
            aligned = logits[core][support]
            if baseline is None:
                baseline = aligned.copy()
            change = aligned.astype(np.float64) - baseline
            outside = np.ones_like(obs)
            outside[core] = False
            rows.append(
                {
                    "variant": kind,
                    "shift_row_px": dy,
                    "shift_col_px": dx,
                    "full_patch_control": bool(dy == patch or dx == patch),
                    "core_tile_origin_px": [core[0].start, core[1].start],
                    "missing_fraction_requested": fraction,
                    "surround_input_missing_fraction": float((~input_valid)[outside].mean()),
                    "tile_outside_scene_fraction": float((~in_scene[window]).mean()),
                    "mean_abs_logit_change": float(np.abs(change).mean()),
                    "max_abs_logit_change": float(np.abs(change).max()),
                    "threshold_flips_px": int(
                        np.count_nonzero((aligned >= cut) != (baseline >= cut))
                    ),
                    **metrics,
                }
            )
    return rows


def diagnose_fire(args, cache, fold_row, train, data, norm, settings, predict) -> dict:
    """Read only the required reflectance window from the immutable event arrays."""
    event = fold_row.Event_ID
    pair = args.pair
    grid = cache.grid(event)
    roles = dataset.pair_roles(train, pair)
    label = cache.load(event, f"pair_{pair}_label")
    observable = cache.load(event, f"pair_{pair}_observable")
    if label.shape != grid.shape or observable.shape != grid.shape:
        raise ValueError(f"{event}: labels or observability differ from the cached grid")
    center = center_pixel(label, observable, data["labels"]["burned"], args.center_px)
    tile = int(train["selection"]["tile_px"])
    pad = int(train["model"]["vit"]["patch_px"]) if args.command == "phase" else 0
    origin = [v - tile // 2 for v in center]
    rr, row_ok = reflected_axis(origin[0] - pad, tile + pad, grid.height)
    cc, col_ok = reflected_axis(origin[1] - pad, tile + pad, grid.width)
    indices = np.ix_(rr, cc)
    refl = data["conventions"]["reflectance"]
    images = []
    for role in roles:
        stored = cache.load(event, role)
        if stored.shape != (train["input"]["bands_per_date"], *grid.shape):
            raise ValueError(f"{event}: {role} shape {stored.shape} differs from the cached grid")
        window = stored[(slice(None), *indices)]
        images.append(dataset.to_reflectance(window, valid_mask(window, refl), refl))
    x = dataset.standardize(np.stack(images), norm)
    real = row_ok[:, None] & col_ok
    tile_valid = observable[indices].astype(bool)
    tile_label = label[indices]
    readings = diagnose_crop(
        args.command,
        x,
        tile_valid,
        real,
        tile_label,
        predict,
        train,
        data["labels"],
        settings,
    )
    core_origin = [v + (tile - settings["core_px"]) // 2 for v in origin]
    core_start = pad + (tile - settings["core_px"]) // 2
    s = slice(core_start, core_start + settings["core_px"])
    support = real[s, s] & tile_valid[s, s] & (tile_label[s, s] != data["labels"]["ignore"])
    return {
        "Event_ID": event,
        "year": int(fold_row.year),
        "split": fold_row.split,
        "fold": int(fold_row.fold),
        "pair": pair,
        "roles": {role: cache.entry(event)["roles"][role]["day"] for role in roles},
        "crs": grid.crs,
        "res_m": grid.res_m,
        "grid_affine_m": list(grid.transform)[:6],
        "center_px": center,
        "unshifted_tile_origin_px": origin,
        "core_origin_px": core_origin,
        "core_upper_left_utm_m": grid.transform @ tuple(reversed(core_origin)),
        "core_input_f32_sha256": hashlib.sha256(x[:, s, s].tobytes()).hexdigest(),
        "core_support_bool_sha256": hashlib.sha256(support.astype(bool).tobytes()).hexdigest(),
        "readings": readings,
    }


def development_rows(path, events, data):
    """Read requested development rows only, before opening any imagery or weights."""
    pool = data["folds"]["pool"]
    years = data["splits"]["holdout_years"]
    if pool != ["train"] or 2022 not in years or data["splits"]["holdout_split"] != "test":
        raise ValueError(
            "diagnostics require the development split train and the 2022 test holdout"
        )
    rows = pq.read_table(
        path,
        columns=["Event_ID", "year", "split", "fold"],
        filters=[("split", "in", pool), ("year", "not in", years), ("Event_ID", "in", events)],
    ).to_pandas()
    if rows.Event_ID.duplicated().any() or set(rows.Event_ID) != set(events):
        raise ValueError("requested ID missing or duplicated among development fires")
    if not rows.fold.isin(range(int(data["folds"]["k"]))).all():
        raise ValueError("requested fire has no valid development fold")
    return rows.sort_values(["fold", "Event_ID"])


def check_evidence(log, fold: int, events, train_sha: str, norm_sha: str) -> None:
    """Each selected ID must be on the checkpoint's held-out list and outside its train list."""
    if (
        log.get("run") != "R11"
        or log.get("arch") != "vitsiam"
        or log.get("config_sha256") != train_sha
        or log.get("norm_stats_sha256") != norm_sha
    ):
        raise ValueError(f"R11 fold {fold}: run, training config or normalization hash mismatch")
    if set(events) & set(log["train_ids"]) or not set(events) <= set(log["heldout_ids"]):
        raise ValueError(f"R11 fold {fold}: selected fires were not held out by this checkpoint")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("phase", "context"))
    parser.add_argument("--root", help="data root; defaults to BURNMAP_DATA")
    parser.add_argument("--runs", required=True, type=Path, help="parent of stretch/R11")
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--folds-table", type=Path)
    parser.add_argument("--event-id", action="append", required=True)
    parser.add_argument("--pair", required=True, choices=("canonical", "delay"))
    parser.add_argument("--center-px", nargs=2, type=int, metavar=("ROW", "COL"))
    parser.add_argument("--weights", default=os.environ.get("BURNMAP_WEIGHTS"))
    parser.add_argument("--device", help="torch device, defaults to CUDA if available")
    parser.add_argument("--config", default="configs/train_v1.yaml", help="original R11 config")
    parser.add_argument("--data-config", default="configs/data_v1.yaml")
    parser.add_argument("--experiment-config", default="configs/vit_experiments_v1.yaml")
    parser.add_argument("--out", required=True, type=Path, help="new JSON file")
    args = parser.parse_args(argv)
    if args.out.exists() or args.out.suffix.lower() != ".json":
        parser.error("--out must name a new JSON file")
    if not args.weights:
        parser.error("give --weights or set BURNMAP_WEIGHTS to the pinned local base directory")

    import torch

    from burnmap.train import experiments
    from burnmap.train.export import build_members, file_sha256

    base = load_config(args.config)
    data = load_config(args.data_config)
    experiment = load_config(args.experiment_config)
    settings = experiment["diagnostics"]
    table = args.folds_table or data_root(args.root) / "splits" / FOLDS_FILE
    rows = development_rows(table, args.event_id, data.values)
    cache = Cache(args.cache)
    norm, norm_sha = cache.norm_stats(base["input"]["bands_per_date"])
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    train = experiments.arm_config(base, "R11").values
    folder = experiments.arm_folder(args.runs, "R11", train)
    logs = {}
    for fold, group in rows.groupby("fold"):
        ckpt = folder / f"fold{fold}" / experiments.CHECKPOINT
        if not ckpt.is_file():
            raise FileNotFoundError(f"missing R11 checkpoint: {ckpt}")
        logs[fold] = experiments.read_fold_log(folder, int(fold), "R11", train["seeds"], norm_sha)
        check_evidence(logs[fold], int(fold), group.Event_ID, base.sha256, norm_sha)
    for event in rows.Event_ID:
        entry = cache.events.get(event, {})
        if entry.get("kind") != FIRE or args.pair not in entry["pairs"]:
            raise ValueError(f"{event}: no cached {args.pair} fire pair")

    result = {
        "command": args.command,
        "arm": "R11",
        "git_commit": git_commit(),
        "device": str(device),
        "torch_version": str(torch.__version__),
        "config_sha256": base.sha256,
        "data_config_sha256": data.sha256,
        "experiment_config_sha256": experiment.sha256,
        "settings": settings,
        "cache": str(args.cache.resolve()),
        "cache_index_sha256": cache.index_sha256,
        "norm_stats_sha256": norm_sha,
        "folds_table": str(table.resolve()),
        "selected_fold_rows_sha256": hashlib.sha256(
            rows.to_json(orient="records").encode("utf-8")
        ).hexdigest(),
        "cut_logit": logit_threshold(train["threshold"]),
        "evaluator": train["evaluator"],
        "tile_px": train["selection"]["tile_px"],
        "patch_px": train["model"]["vit"]["patch_px"],
        "checkpoints": {},
        "fires": [],
    }
    for fold, group in rows.groupby("fold"):
        ckpt = folder / f"fold{fold}" / experiments.CHECKPOINT
        members, info = build_members(logs[fold]["arch"], train, [ckpt], norm, args.weights)
        network = members.pop().to(device).eval()
        result["checkpoints"][str(fold)] = {
            "path": str(ckpt.resolve()),
            "sha256": file_sha256(ckpt),
            "run_log_sha256": file_sha256(ckpt.with_name("run_log.json")),
            "training_git_commit": logs[fold].get("git_commit"),
            "training_cache_index_sha256": logs[fold].get("cache_index_sha256"),
            "base_sha256": info["base_sha256"],
        }

        def predict(tile, model=network):
            batch = torch.from_numpy(np.ascontiguousarray(tile)).unsqueeze(0).to(device)
            with torch.inference_mode():
                return model(batch)[0, 0].float().cpu().numpy()

        for row in group.itertuples(index=False):
            result["fires"].append(
                diagnose_fire(args, cache, row, train, data.values, norm, settings, predict)
            )
        del predict, network

    serialized = json.dumps(result, allow_nan=False, indent=2) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        stream.write(serialized)
    print(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
