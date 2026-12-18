"""Train one development-only ViT experiment on one nested spatial split.

The outer fold is scored once, after the inner checkpoint is fixed. Whole fires
use their native UTM grid in metres. Input statistics are unitless reflectance.
See `python -m burnmap.train.nested --help` for the required inputs.

`--extend-from` continues a completed fold that ran to `optimizer.max_epochs` in a new
folder, up to the limit of `--extend-config`. Only the epoch limit changes. The source
fold and its outer scores stay as they are.
"""

import argparse
import hashlib
import json
import math
import os
import shutil
from collections.abc import Iterable, Mapping, Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any

import lightning as L
import numpy as np
import pandas as pd
import torch
from filelock import FileLock
from lightning.pytorch.callbacks import ModelCheckpoint

from burnmap.config import load_config
from burnmap.data import normstats
from burnmap.data.stage import git_commit, lock_sha256
from burnmap.train import dataset as ds
from burnmap.train import evaluate, loop, selection
from burnmap.train.cache import FIRE, NEGATIVE, Cache
from burnmap.train.loss import TrainingLoss
from burnmap.train.model import VIT_ARCH, build_model
from burnmap.train.vit import fetch_pretrained, file_sha256
from burnmap.train.vit_ablations import ARMS, configure_arm, score_inner_fuel

PAIRS = ("canonical", "delay")
FOLD_COLUMNS = ["Event_ID", "cluster", "unit", "split_group", "split", "year", "fold"]
INNER_MONITOR = "val/inner_score"


def digest(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def partition(
    table: pd.DataFrame, cache: Cache, data: dict, outer: int, offset: int, neg_set: str
) -> tuple[int, dict[str, list[str]]]:
    """Remove whole validation fold units and their assigned no-fire scenes from fitting."""
    k = int(data["folds"]["k"])
    if not (0 <= outer < k and 0 < offset < k and k >= 3):
        raise ValueError("need distinct outer, inner and fit folds")
    inner = (outer + offset) % k
    if table[FOLD_COLUMNS].isna().any().any() or not table["Event_ID"].is_unique:
        raise ValueError("missing fold data or duplicate fire IDs")
    if (
        not table["split"].isin(data["folds"]["pool"]).all()
        or table["year"].isin(data["splits"]["holdout_years"]).any()
    ):
        raise ValueError("a fire is outside the development pool")
    if set(table["fold"]) != set(range(k)):
        raise ValueError("the development fold table has unexpected or missing fold numbers")
    if (table.groupby("unit")["fold"].nunique() != 1).any():
        raise ValueError("a spatial unit belongs to more than one fold")
    part = {key: [] for key in ("fit", "inner", "outer", "fit_neg", "inner_neg", "outer_neg")}
    fold_of = table.set_index("Event_ID")["fold"]

    def role(fold: int) -> str:
        return "outer" if fold == outer else "inner" if fold == inner else "fit"

    for key in cache.ids(FIRE):
        if key not in fold_of:
            raise ValueError(f"cached fire {key} is outside the development fold table")
        part[role(fold_of[key])].append(key)
    for key in cache.ids(NEGATIVE):
        entry = cache.entry(key)
        if entry["set"] != neg_set or entry["fold"] not in range(k) or key in fold_of:
            raise ValueError(f"{key}: invalid development no-fire scene assignment")
        part[role(entry["fold"]) + "_neg"].append(key)
    for group in ("fit", "inner", "outer", "fit_neg"):
        if not part[group]:
            raise ValueError(f"{group} has no cached event")
    return inner, part


def fitting_norm(cache: Cache, ids: Sequence[str], values: dict, data: dict) -> dict:
    """Fit per-band reflectance mean and population SD from valid fitting-fire pixels."""
    sums = []
    roles = values["input"]["norm_roles"]
    for event_id in ids:
        for role in roles:
            count, total, squares = normstats.image_sums(
                cache.load(event_id, role), data["conventions"]["reflectance"]
            )
            sums.append({"n": count, "sum": total, "sumsq": squares})
    mean, sd, count = normstats.combine(sums)
    normstats.check_statistics(mean, sd, int(values["input"]["bands_per_date"]))
    return {"mean": mean, "sd": sd, "valid_pixels": count, "roles": list(roles)}


class FirePairs:
    """All available requested fire pairs, sorted by fire and pair, on their native grids."""

    def __init__(
        self,
        cache: Cache,
        ids: Sequence[str],
        table: pd.DataFrame,
        norm,
        values,
        data,
        *,
        require_delay: bool = False,
    ):
        self.cache, self.norm, self.values, self.data = cache, norm, values, data
        self.rows = table.set_index("Event_ID").loc[list(ids)].to_dict("index")
        self.keys = []
        for event_id in ids:
            available = cache.entry(event_id)["pairs"]
            if "canonical" not in available:
                raise ValueError(f"{event_id} lacks the canonical pair")
            self.keys.extend((event_id, pair) for pair in PAIRS if pair in available)
        if require_delay and not any(pair == "delay" for _, pair in self.keys):
            raise ValueError("no available delay pair in the fold")

    def __len__(self) -> int:
        return len(self.keys)

    def __getitem__(self, index: int) -> dict:
        event_id, pair = self.keys[index]
        return ds.heldout_fire(
            self.cache, event_id, pair, self.rows[event_id], self.norm, self.values, self.data
        )


def inner_score(rows: list[dict], cfg: Mapping[str, Any]) -> dict:
    """Equal pair weights. Complete misses are zero true positives with positive reference.

    ASSD is in metres. An empty prediction has zero boundary utility. An epoch outside
    the cap on either pair receives the negative of its largest excess miss rate.
    """
    weight, scale = float(cfg["boundary_weight"]), float(cfg["boundary_scale_m"])
    cap = float(cfg["max_complete_miss_rate"])
    if not (0 < weight < 1 and math.isfinite(scale) and scale > 0 and 0 <= cap <= 1):
        raise ValueError("invalid inner score settings")
    pair_stats = {}
    for pair in PAIRS:
        available = [row for row in rows if row["pair"] == pair]
        scored = [r for r in available if r["tp_px"] + r["fn_px"] > 0]
        if not scored:
            raise ValueError(f"no inner {pair} fire has scorable reference burn")
        ious = np.asarray([r["iou"] for r in scored])
        if not np.all(np.isfinite(ious) & (ious >= 0) & (ious <= 1)):
            raise ValueError(f"{pair}: invalid inner IoU")
        distances = [r["assd_m"] for r in scored if not r["empty"]]
        if any(not math.isfinite(d) or d < 0 for d in distances):
            raise ValueError(f"{pair}: nonempty prediction with invalid ASSD in metres")
        boundary = sum(scale / (scale + d) for d in distances) / len(scored)
        misses = sum(int(r["tp_px"] == 0) for r in scored)
        pair_stats[pair] = {
            "n_available": len(available),
            "n_scorable": len(scored),
            "complete_misses": misses,
            "miss_rate": misses / len(scored),
            "mean_iou": float(ious.mean()),
            "boundary_utility": boundary,
            "mean_assd_m_nonempty": float(np.mean(distances)) if distances else None,
            "utility": (1 - weight) * float(ious.mean()) + weight * boundary,
        }
    excess = max(p["miss_rate"] for p in pair_stats.values()) - cap
    utility = float(np.mean([p["utility"] for p in pair_stats.values()]))
    return {
        "eligible": excess <= 0,
        "score": utility if excess <= 0 else -excess,
        "by_pair": pair_stats,
    }


class NestedModule(loop.BurnmapModule):
    """Use the same inner statistic for the schedule, stopping, and best checkpoint."""

    monitor = INNER_MONITOR

    def __init__(self, *args, rule: dict, fold_seed: int, **kwargs):
        super().__init__(*args, **kwargs)
        self.rule = rule
        self.fold_seed = fold_seed
        self.cut = selection.logit_threshold(self.train_cfg["threshold"])

    def on_train_epoch_start(self):
        super().on_train_epoch_start()
        # A resumed epoch gets the same dropout masks and token windows as an uninterrupted one.
        stream = np.random.SeedSequence([self.fold_seed, int(self.current_epoch)])
        torch.manual_seed(int(stream.generate_state(1)[0]))

    def transfer_batch_to_device(self, batch, device, dataloader_idx):
        if "grid" in batch:  # whole-fire numpy arrays and UTM geometry stay on the CPU
            return batch
        return super().transfer_batch_to_device(batch, device, dataloader_idx)

    def validation_step(self, batch, batch_idx):
        row, _, _ = evaluate.evaluate_fire(
            self.predict_fire(batch["x"]) >= self.cut,
            batch["observable"],
            batch["label"],
            batch["reference"],
            batch["grid"],
            self.train_cfg,
            self.labels_cfg,
        )
        self.fire_rows.append(row | {"pair": batch["pair"]})

    def on_validation_epoch_end(self):
        report = inner_score(self.fire_rows, self.rule)
        self.record_epoch(report["score"])
        if not self.trainer.sanity_checking:
            # The base loop counts rows. A nested fire can contribute two pairs.
            self.history[-1]["fires"] = report["by_pair"]["canonical"]["n_available"]
            self.history[-1].update(report)


class EligibleCheckpoint(ModelCheckpoint):
    """Save the winning checkpoint only when both complete-miss constraints hold."""

    def on_validation_end(self, trainer: L.Trainer, pl_module: NestedModule) -> None:
        if pl_module.history and pl_module.history[-1]["eligible"]:
            super().on_validation_end(trainer, pl_module)


def selected_epoch(result: Mapping[str, Any]) -> dict:
    """Refuse access to the outer fold without a checkpoint of a feasible inner epoch."""
    winner = next((r for r in result["history"] if r["epoch"] == result["best_epoch"]), None)
    if (
        not result["best_model_path"]
        or winner is None
        or not winner["eligible"]
        or winner[INNER_MONITOR] != result["best_score"]
    ):
        raise RuntimeError("no eligible inner checkpoint; the outer fold was not scored")
    return winner


def no_fire_items(cache, ids, norm, values, data) -> Iterable[dict]:
    for event_id in ids:
        entry = cache.entry(event_id)
        yield ds.whole_item(cache, event_id, "canonical", norm, values, data) | {
            "scene_group": entry["scene_group"],
            "fold": entry["fold"],
        }


def _write_json(path: Path, value: Any) -> None:
    # Called under the run lock. A completed marker appears only after all its bytes are written.
    part = path.with_suffix(".json.partial")
    part.write_text(
        json.dumps(loop._plain(value), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    part.replace(path)


# run_inputs.json keys that a continuation can change. All other inputs must equal the source.
EXTENSION_FREE_KEYS = ("effective_train_sha256", "git_commit", "source_sha256")


def extension_values(
    values: Mapping[str, Any],
    source: Path,
    extend: Mapping[str, Any],
    arm: str,
    outer_fold: int,
) -> tuple[dict, dict, dict]:
    """Return the training values with the higher epoch limit of `extend`, the continuation
    record and the input record of the source fold.

    The source must be a completed fold of the same arm and outer fold that ran to the epoch
    limit with these training values. A fold that stopped early would stop at the same epoch
    again, because early stopping and the plateau schedule do not use the limit.
    """
    inputs_path, log_path = source / "run_inputs.json", source / loop.RUN_LOG_FILE
    if not log_path.is_file():
        raise ValueError(f"{source}: the source fold has no {loop.RUN_LOG_FILE}")
    source_inputs = json.loads(inputs_path.read_text(encoding="utf-8"))
    source_log = json.loads(log_path.read_text(encoding="utf-8"))
    if (source_inputs["arm"], source_inputs["outer_fold"]) != (arm, outer_fold):
        raise ValueError(
            f"{source} is arm {source_inputs['arm']!r}, outer fold {source_inputs['outer_fold']}"
        )
    if source_inputs["effective_train_sha256"] != digest(values):
        raise ValueError(f"{source}: the source fold used other training values")
    limit = int(values["optimizer"]["max_epochs"])
    new_limit = extend["max_epochs"]
    if type(new_limit) is not int or new_limit <= limit:
        raise ValueError(f"max_epochs must be an integer above {limit}, got {new_limit!r}")
    if source_log["stopped_epoch"] is not None or source_log["epochs_run"] != limit:
        raise ValueError(f"{source}: the source fold stopped early; a higher limit repeats it")
    if file_sha256(source / source_log["best_model_path"]) != source_log["best_model_sha256"]:
        raise ValueError(f"{source}: the best checkpoint changed after outer scoring")
    out = deepcopy(dict(values))
    out["optimizer"]["max_epochs"] = new_limit
    record = {
        "max_epochs": new_limit,
        "source_max_epochs": limit,
        "source_run_inputs_sha256": file_sha256(inputs_path),
        "source_run_log_sha256": file_sha256(log_path),
        "source_best_model_sha256": source_log["best_model_sha256"],
        "source_last_sha256": file_sha256(source / "checkpoints" / f"{loop.LAST_NAME}.ckpt"),
    }
    return out, record, source_inputs


def _moved(path: str, old: str, new: str) -> str:
    if not path:
        return path
    if os.path.dirname(path) != old:
        raise ValueError(f"{path} is outside the checkpoint folder {old}")
    return os.path.join(new, os.path.basename(path))


def move_checkpoint_dirs(state: dict, folder: Path) -> int:
    """Point every ModelCheckpoint state of a Lightning checkpoint at `folder`.

    Lightning restores the best score and the file paths of a ModelCheckpoint only when its
    folder did not change. Without them, the next eligible epoch would replace the best
    checkpoint even with a lower score. Returns the number of moved callback states.
    """
    new = os.path.realpath(folder)  # ModelCheckpoint keeps the real path of its folder
    moved = 0
    for callback in state["callbacks"].values():
        if not isinstance(callback, dict) or "dirpath" not in callback:
            continue
        old = callback["dirpath"]
        for key in ("best_model_path", "kth_best_model_path", "last_model_path"):
            if key in callback:
                callback[key] = _moved(callback[key], old, new)
        if "best_k_models" in callback:
            callback["best_k_models"] = {
                _moved(path, old, new): score for path, score in callback["best_k_models"].items()
            }
        callback["dirpath"] = new
        moved += 1
    return moved


def prepare_extension(source: Path, out: Path, best_sha256: str) -> None:
    """Copy the best checkpoint of `source` and its last checkpoint, moved to the new folder,
    into `out/checkpoints`. The source files do not change."""
    src, dst = source / "checkpoints", out / "checkpoints"
    dst.mkdir(parents=True, exist_ok=True)
    best = dst / f"{loop.BEST_NAME}.ckpt"
    part = best.with_suffix(".ckpt.partial")
    shutil.copyfile(src / best.name, part)
    if file_sha256(part) != best_sha256:
        raise ValueError(f"{src / best.name}: the copy differs from the scored best checkpoint")
    part.replace(best)
    last = dst / f"{loop.LAST_NAME}.ckpt"
    state = torch.load(src / last.name, map_location="cpu", weights_only=True)
    if move_checkpoint_dirs(state, dst) != 2:
        raise ValueError(f"{src / last.name}: expected the best and the last checkpoint states")
    part = last.with_suffix(".ckpt.partial")
    torch.save(state, part)
    part.replace(last)


def _run(args: argparse.Namespace) -> int:
    out = args.out
    if (out / loop.RUN_LOG_FILE).exists():
        raise ValueError(f"{out}: outer scoring is complete")
    train, data, experiment, negatives = (
        load_config(path)
        for path in (args.config, args.data_config, args.experiment_config, args.negatives_config)
    )
    rule = experiment["nested"]
    values = configure_arm(train.values, args.arm, experiment.values)
    extension = None
    if args.extend_from is not None:
        extend = load_config(args.extend_config)
        values, record, source_inputs = extension_values(
            values, args.extend_from, extend.values, args.arm, args.outer_fold
        )
        extension = (record | {"extend_config_sha256": extend.sha256}, source_inputs)
    cache = Cache(args.data)
    if cache.index["config_sha256"]["data"] != data.sha256:
        raise ValueError("cache data configuration differs from the requested configuration")
    table = pd.read_parquet(
        args.folds,
        columns=FOLD_COLUMNS,
        filters=[
            ("split", "in", data["folds"]["pool"]),
            ("year", "not in", data["splits"]["holdout_years"]),
        ],
    )
    inner, part = partition(
        table,
        cache,
        data.values,
        args.outer_fold,
        rule["inner_fold_offset"],
        negatives["sets"]["dev"],
    )
    seed = loop.run_seed(values, args.outer_fold)
    package = Path(__file__).resolve().parents[1]
    inputs = {
        "arm": args.arm,
        "outer_fold": args.outer_fold,
        "inner_fold": inner,
        "seed": seed,
        "data_config_sha256": data.sha256,
        "train_config_sha256": train.sha256,
        "experiment_config_sha256": experiment.sha256,
        "negatives_config_sha256": negatives.sha256,
        "folds_sha256": file_sha256(args.folds),
        "cache_index_sha256": cache.index_sha256,
        "cache_manifest_sha256": digest(cache.events),
        "effective_train_sha256": digest(values),
        "partition_sha256": {key: digest(ids) for key, ids in part.items()},
        "partition_ids": part,
        "uncached_fire_ids": sorted(set(table["Event_ID"]) - set(cache.ids(FIRE))),
        "git_commit": git_commit(),
        "source_sha256": digest(
            {p.relative_to(package).as_posix(): file_sha256(p) for p in package.rglob("*.py")}
        ),
        "lock_sha256": lock_sha256(),
        "monitor": INNER_MONITOR,
    }
    if extension is not None:
        record, source_inputs = extension
        if {k: v for k, v in inputs.items() if k not in EXTENSION_FREE_KEYS} != {
            k: v for k, v in source_inputs.items() if k not in EXTENSION_FREE_KEYS
        }:
            raise ValueError("the continuation differs from its source fold in more than the limit")
        inputs["extends"] = record
    manifest = out / "run_inputs.json"
    if args.resume:
        if json.loads(manifest.read_text(encoding="utf-8")) != inputs:
            raise ValueError("run inputs changed since the saved checkpoint")
    else:
        _write_json(manifest, inputs)
    if extension is not None and not (out / "checkpoints" / f"{loop.LAST_NAME}.ckpt").is_file():
        prepare_extension(args.extend_from, out, extension[0]["source_best_model_sha256"])
    marker = out / "scoring_started.json"
    if marker.exists():
        frozen = json.loads(marker.read_text(encoding="utf-8"))
        path = out / frozen["best_model_path"]
        if file_sha256(path) != frozen["best_model_sha256"] or frozen[
            "run_inputs_sha256"
        ] != file_sha256(manifest):
            raise ValueError("the frozen checkpoint or inputs changed before outer scoring")
        # The full state, including the frozen base, is already in the fitted checkpoint.
        net = build_model(VIT_ARCH, values, norm_stats=frozen["norm_stats"], encoder_weights=None)
        module = NestedModule(
            net,
            values,
            data["labels"],
            TrainingLoss(values, data["labels"], frozen["pos_weight"]["pos_weight"]),
            rule=rule,
            fold_seed=seed,
        )
        loop.load_best(module, path)
        device = L.Trainer(
            accelerator=args.accelerator, devices=1, logger=False, enable_checkpointing=False
        ).strategy.root_device
        module.to(device)
    else:
        module, frozen = _fit(args, cache, table, data.values, values, part, seed, rule)
        frozen["run_inputs_sha256"] = file_sha256(manifest)
        _write_json(marker, frozen)
    norm = frozen["norm_stats"]
    outer = FirePairs(cache, part["outer"], table, norm, values, data.values)
    fires = loop.score_heldout(module, outer, values, data["labels"])
    neg = loop.score_heldout_neg(
        module,
        no_fire_items(cache, part["outer_neg"], norm, values, data.values),
        values,
        data["labels"],
    )
    fire_path = loop.write_heldout(out, fires)
    negative_path = loop.write_heldout_neg(out, neg)
    _write_json(
        out / loop.RUN_LOG_FILE,
        {
            **inputs,
            **frozen,
            "outer_pair_ids_sha256": digest(outer.keys),
            "heldout_sha256": file_sha256(fire_path),
            "heldout_neg_sha256": file_sha256(negative_path),
        },
    )
    print(
        f"{args.arm}, outer fold {args.outer_fold}: saved {len(fires)} fire pairs and "
        f"{len(neg)} no-fire scores from epoch {frozen['best_epoch']}"
    )
    return 0


def _fit(args, cache, table, data, values, part, seed, rule) -> tuple[NestedModule, dict]:
    out = args.out
    weights = args.weights or os.getenv("BURNMAP_WEIGHTS")
    if not weights:
        raise ValueError("give --weights or set BURNMAP_WEIGHTS to the local weight directory")
    checkpoint = fetch_pretrained(values["model"]["vit"]["weights"], weights)
    norm = fitting_norm(cache, part["fit"], values, data)
    loop.seed_run(seed)
    source = ds.CropSource(cache, values, data, part["fit"], part["fit_neg"], norm, seed)
    batch = int(values["optimizer"]["batch"])
    if len(source) < batch:
        raise ValueError("fewer fitting crops than one complete batch")
    loop.require_fuel_layers(values, cache, [*part["fit"], *part["fit_neg"]])
    estimator = ds.CropSource(cache, values, data, part["fit"], [], norm, seed, augment=False)
    pos = ds.estimate_pos_weight(
        estimator, values["loss"]["pos_weight_crops"], values["loss"]["pos_weight_clip"]
    )
    net = build_model(VIT_ARCH, values, norm_stats=norm, checkpoint=checkpoint)
    # The fuel head consumes additional initialization draws. Start the fit stream identically.
    loop.seed_run(seed)
    module = NestedModule(
        net,
        values,
        data["labels"],
        TrainingLoss(values, data["labels"], pos["pos_weight"]),
        rule=rule,
        fold_seed=seed,
    )
    checkpoints = out / "checkpoints"
    last = checkpoints / "last.ckpt"
    # A continuation starts from the moved last checkpoint of its source fold.
    resume_fit = (args.resume or args.extend_from is not None) and last.is_file()
    trainer = loop.build_trainer(
        values,
        checkpoints,
        accelerator=args.accelerator,
        devices=1,
        resume=resume_fit,
        monitor=INNER_MONITOR,
        checkpoint_type=EligibleCheckpoint,
        callbacks=[loop.last_checkpoint_callback(checkpoints)],
        num_sanity_val_steps=0,
        enable_progress_bar=False,
    )
    inner_data = FirePairs(cache, part["inner"], table, norm, values, data, require_delay=True)
    result = loop.fit_run(
        module,
        trainer,
        ds.make_train_loader(source, batch, args.workers),
        ds.make_fire_loader(inner_data, args.workers, loop.collate_fire),
        last if resume_fit else None,
    )
    _write_json(out / "inner_history.json", result["history"])
    winner = selected_epoch(result)
    loop.load_best(module, result["best_model_path"])
    module.to(trainer.strategy.root_device)
    fuel = {}
    if values["aux"]["fuel"]["enabled"]:
        fuel = score_inner_fuel(module.model, cache, part["inner"], norm, values, data)
    frozen = {
        **fuel,
        "best_epoch": winner["epoch"],
        "best_score": result["best_score"],
        "best_model_path": str(Path(result["best_model_path"]).relative_to(out.resolve())),
        "best_model_sha256": file_sha256(result["best_model_path"]),
        "norm_stats": norm,
        "pos_weight": pos,
        "inner_pair_ids_sha256": digest(inner_data.keys),
        "history": result["history"],
        "epochs_run": result["epochs_run"],
        "stopped_epoch": result["stopped_epoch"],
        "crops_per_epoch": len(source),
        "fit_batches_per_epoch": len(source) // batch,
    }
    return module, frozen


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/train_v1.yaml"))
    parser.add_argument(
        "--experiment-config", type=Path, default=Path("configs/vit_experiments_v1.yaml")
    )
    parser.add_argument("--data-config", type=Path, default=Path("configs/data_v1.yaml"))
    parser.add_argument("--negatives-config", type=Path, default=Path("configs/negatives_v1.yaml"))
    parser.add_argument("--data", type=Path, required=True, help="development cache directory")
    parser.add_argument("--folds", type=Path, required=True, help="development folds parquet")
    parser.add_argument("--outer-fold", type=int, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--weights", type=Path, help="local pinned Prithvi weight directory")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--accelerator", default="auto")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="resume the interrupted fit or repeat scoring its frozen checkpoint",
    )
    parser.add_argument(
        "--extend-from",
        type=Path,
        help="completed fold of the same arm and outer fold that ran to max_epochs; continue "
        "it in --out to the limit of --extend-config (a repeat resumes; --resume not needed)",
    )
    parser.add_argument("--extend-config", type=Path, default=Path("configs/vit_extend.yaml"))
    args = parser.parse_args(argv)
    args.out = args.out.resolve()
    if args.extend_from is not None:
        args.extend_from = args.extend_from.resolve()
        if args.extend_from == args.out:
            raise ValueError("--out must be a new folder, not the source fold")
        # The continuation resumes once its own input record exists.
        args.resume = (args.out / "run_inputs.json").is_file()
        args.out.mkdir(parents=True, exist_ok=True)
    elif not args.resume:
        args.out.mkdir(parents=True, exist_ok=False)
    elif not (args.out / "run_inputs.json").is_file():
        raise ValueError("--resume needs the input record of an interrupted run")
    with FileLock(args.out / "run.lock", timeout=0):
        return _run(args)


if __name__ == "__main__":
    raise SystemExit(main())
