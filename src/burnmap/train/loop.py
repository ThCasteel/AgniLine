"""Training loop with early stopping.

One run trains one arm on the training fires of fold f, with seed f, and selects on the
held-out fires of fold f. The caller calls `seed_run(run_seed(train_cfg, f))` BEFORE
`model.build_model`, so the decoder initialisation of the fold f run is seeded by f. After
each epoch the module predicts every held-out fire whole (canonical pair,
`tiling.predict_whole_fire`, fp32) and logs the mean per-fire gate IoU
(`selection.selection_metric`) as `val/mean_fire_iou`, a float64 tensor, so the callbacks
compare the same values as the run history. Three rules watch this metric with the
mode of `selection.plateau`, the threshold `selection.min_delta` and a strict `>`, so a tie
keeps the first best epoch:

- ReduceLROnPlateau (`plateau.factor`, `plateau.patience`) cuts the learning rate;
- EarlyStopping stops after `selection.stop_patience` epochs without improvement;
- ModelCheckpoint keeps one file, `<out>/best.ckpt`.

With best epoch b, plateau patience p and stop patience s, the learning rate is cut at the
end of epochs b + p + 1 and b + 2 (p + 1), and the run stops at the end of epoch b + s.

Batch contract (the dataset of `burnmap.train.dataset`):

- Training batch: dict with "x", a float tensor (B, 12, H, W), and "y", a tensor (B, H, W)
  in which 255 means ignore; also "fuel" (long (B, H, W), 0 to K - 1 or 255), "fuel_on" (bool
  (B, 2)) and, in run R8, "bdist" (float (B, H, W)). The loss is injected. A plain
  `loss_fn(logits, y)` takes the logits (B, 1, H, W) and returns a scalar tensor. A loss with
  `takes_batch = True` (`loss.TrainingLoss`) is called as `loss_fn(output, batch)` with the
  whole model output (the logits, or (logits, fuel_logits) with `aux.fuel.enabled`) and
  returns (total, parts); each part is logged as "train/<part>".
- Validation item, one whole fire per batch (`batch_size=1`, `collate_fn=collate_fire`):
  dict with "event_id" (str), "x" (np.float32 (12, H, W), standardized, nodata 0),
  "observable" (bool (H, W), valid on both dates, from the stored int16) and "label"
  (uint8 (H, W), the pair label). The arrays stay numpy on the CPU.
- Held-out fire for `score_heldout` (one dict per fire and pair): a validation item plus
  "cluster", "unit", "split_group", "year", "tier" ("s2l2a" or "hls", from meta.json),
  "baseline_class" (`baselines.pair_baseline_class` of this pair: "lt04", "ge04",
  "ge04,lt04", or None when the pair has no Sentinel-2 baseline), "fold", "pair"
  ("canonical" or "delay"), "reference" (shapely geometry in the fire UTM CRS, EPSG:326zz,
  metres) and "grid" (`burnmap.data.grids.Grid`). All arrays are on the fire grid (30 m
  pixels).

Run folder `RUNS/<arm>/fold<f>` (empty at the start; stretch arms `RUNS/stretch/<arm>/fold<f>`):
`pos_weight.json` (written after the trainer has checked the folder), `last.ckpt` (after every
validation, for resume), `best.ckpt`, `heldout.parquet` (the columns of `oof.HELDOUT_COLUMNS`,
written from the best checkpoint by `score_best`), `heldout_neg.parquet` (`NEG_COLUMNS`)
and, last, `run_log.json`. A fresh run refuses a folder that is not empty; an epoch with fewer
crops than one batch is refused before any file is written.

Command line (`main`):

    uv run python -m burnmap.train.loop --config configs/train_v1.yaml --data <cache> \
        --folds <folds_v1.parquet> --fold f --arch fcsiamconc --seed f --out RUNS/<arm>/fold<f> \
        [--max-epochs N] [--overfit-fires N] [--fast-dev-run]
    uv run python -m burnmap.train.loop --config configs/train_v1.yaml --data <cache> \
        --folds <folds_v1.parquet> --fold f --run R3 --parent fcsiamconc --runs RUNS

`--run <arm>` reads `runs.<arm>` of the config: its arch (`parent` = the R1/R2 winner, given
with `--parent`) and its declared differences `set` (dotted keys), applied in memory and
recorded in the run log; the config hash stays the hash of the file. A run folder with
`last.ckpt` and no `run_log.json` is resumed (the job limit is 24 h); a folder with
`run_log.json` is a finished run and is left alone. `--overfit-fires N` trains and validates
on the first N cached fires (sorted by Event_ID), with early stopping off, no no-fire crops and
`sampling.overfit_crops_per_fire` crops per fire (a required key); it writes
`run_log.json` with `mode` "overfit". `--fast-dev-run` writes no checkpoint and no held-out
file; without `--folds` it trains on every cached fire and validates on the first one.

Checkpoints hold no hyperparameters: torch 2.11 loads them with `weights_only=True`.

Every history row records the wall time of its epoch (`seconds`) and the card that ran it
(`device`, for example "NVIDIA L4"; "cpu" without a GPU); `run_log.json` records `device`, the
card of the job that finished the run (a resumed run can use other cards for earlier epochs).
On a GPU, `main` prints the peak GPU memory (`gpu_peak_line`) after the fit.
"""

import argparse
import copy
import json
import math
import os
import shutil
import sys
import tempfile
import time
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

import lightning as L
import numpy as np
import pandas as pd
import shapely
import torch
from lightning.pytorch.callbacks import (
    Callback,
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
)
from lightning.pytorch.callbacks.early_stopping import EarlyStoppingReason
from lightning.pytorch.trainer.states import TrainerFn
from torch import Tensor, nn

from burnmap.config import Config
from burnmap.data.stage import git_commit, lock_sha256
from burnmap.train import evaluate, selection, tiling
from burnmap.train.oof import HELDOUT_COLUMNS, PAIRS

MONITOR = "val/mean_fire_iou"  # metric name: "val/" + selection.metric
TRAIN_LOSS = "train/loss"
BEST_NAME = "best"  # ModelCheckpoint file name without the .ckpt suffix
LAST_NAME = "last"  # Lightning's name of the last checkpoint (ModelCheckpoint.CHECKPOINT_NAME_LAST)
HISTORY_KEY = "burnmap_history"  # checkpoint key of the per-epoch history (resume)
PLATEAU_KEY = "burnmap_plateau"  # checkpoint key of the ReduceLROnPlateau state (resume)
HELDOUT_FILE = "heldout.parquet"
HELDOUT_NEG_FILE = "heldout_neg.parquet"
RUN_LOG_FILE = "run_log.json"
POS_WEIGHT_FILE = "pos_weight.json"
STRETCH_DIR = "stretch"  # run folder of a stretch arm: RUNS/stretch/<arm>/fold<f>
DEVICE_KEY = "device"  # run_log.json and history rows: the card that trained, e.g. "NVIDIA L4"
EPOCH_SECONDS_KEY = "seconds"  # history rows: wall time of the epoch (training and validation)
PARENT_ARCH = "parent"  # runs.<arm>.arch of the arms built on the R1/R2 winner
PARENT_RUNS = ("R1", "R2")  # the arms whose archs a parent can be
NEG_COLUMNS = (  # one row per held-out no-fire scene of the fold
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
HELDOUT_FIRE_KEYS = (  # keys of one held-out fire dict for score_heldout
    "event_id",
    "cluster",
    "unit",
    "split_group",
    "year",
    "tier",
    "baseline_class",
    "fold",
    "pair",
    "x",
    "observable",
    "label",
    "reference",
    "grid",
)

LossFn = Callable[[Tensor, Tensor], Tensor]


def run_seed(train_cfg: Config | Mapping[str, Any], fold: int) -> int:
    """Seed of the fold `fold` run: train_cfg["seeds"][fold].

    Call `seed_run(run_seed(train_cfg, fold))` before `model.build_model`, so the decoder
    initialisation is seeded by the fold. Raises ValueError when the fold has no seed.
    """
    seeds = list(train_cfg["seeds"])
    if isinstance(fold, bool) or not isinstance(fold, int | np.integer):
        raise ValueError(f"fold must be an integer, got {fold!r}")
    if not 0 <= int(fold) < len(seeds):
        raise ValueError(f"fold {fold} has no seed; seeds has {len(seeds)} entries")
    return int(seeds[int(fold)])


def seed_run(seed: int) -> None:
    """Seed Python, numpy and torch, and the data-loader workers (fold f uses seed f)."""
    L.seed_everything(int(seed), workers=True)


def device_name(device: torch.device) -> str:
    """The card of `device`: `torch.cuda.get_device_name` for a CUDA device (for example
    "NVIDIA L4"), else the device type ("cpu", "mps")."""
    if device.type == "cuda":
        return str(torch.cuda.get_device_name(device))
    return str(device.type)


def gpu_peak_line(device: torch.device) -> str | None:
    """One line with the peak GPU memory of this process on `device`
    (`torch.cuda.max_memory_allocated`, GiB), or None when `device` is not a CUDA device."""
    if device.type != "cuda":
        return None
    peak = torch.cuda.max_memory_allocated(device) / 2**30
    name = device_name(device)
    return f"peak GPU memory {peak:.2f} GiB ({name}, torch.cuda.max_memory_allocated)"


def collate_fire(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate one whole fire: return the single item unchanged, numpy on the CPU."""
    if len(batch) != 1:
        raise ValueError(f"validation loads one whole fire per batch, got {len(batch)} items")
    return batch[0]


def _selection(train_cfg: Config | Mapping[str, Any]) -> Mapping[str, Any]:
    """The `selection` section, after a check that its metric is the one MONITOR names."""
    sel = train_cfg["selection"]
    if f"val/{sel['metric']}" != MONITOR:
        raise ValueError(f"selection.metric {sel['metric']!r} does not match {MONITOR!r}")
    return sel


class BurnmapModule(L.LightningModule):
    """Lightning module of one fold run.

    `model` maps (B, 12, H, W) to logits (B, 1, H, W). `train_cfg` is configs/train_v1.yaml
    (a Config or a dict) and `labels_cfg` the `labels` section of configs/data_v1.yaml.
    `loss_fn(logits, y)` returns a scalar tensor; y holds 255 where a pixel is ignored.
    `fire_rows` holds the selection rows of the current validation epoch and `history` one
    row per finished epoch (never one for the sanity check).
    """

    monitor = MONITOR

    def __init__(
        self,
        model: nn.Module,
        train_cfg: Config | Mapping[str, Any],
        labels_cfg: Mapping[str, Any],
        loss_fn: LossFn,
    ) -> None:
        super().__init__()
        _selection(train_cfg)
        self.model = model
        self.train_cfg = train_cfg
        self.labels_cfg = labels_cfg
        self.loss_fn = loss_fn
        self.fire_rows: list[dict[str, Any]] = []
        self.history: list[dict[str, Any]] = []
        self._restored = False
        self.plateau: torch.optim.lr_scheduler.ReduceLROnPlateau | None = None
        self._plateau_state: dict[str, Any] | None = None
        self._epoch_start: float | None = None  # time.monotonic() at the start of the epoch

    def forward(self, x: Tensor) -> Any:
        return self.model(x)

    def on_fit_start(self) -> None:
        if not self._restored:  # a resumed fit keeps the history of its checkpoint
            self.history = []

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        checkpoint[HISTORY_KEY] = [dict(row) for row in self.history]
        if self.plateau is not None:
            checkpoint[PLATEAU_KEY] = self.plateau.state_dict()

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        if HISTORY_KEY in checkpoint:
            self.history = [dict(row) for row in checkpoint[HISTORY_KEY]]
            self._restored = True
        # Lightning calls this before configure_optimizers, which then loads the state.
        self._plateau_state = checkpoint.get(PLATEAU_KEY)

    def on_train_epoch_start(self) -> None:
        self._epoch_start = time.monotonic()
        if hasattr(self.loss_fn, "epoch"):
            self.loss_fn.epoch = int(self.current_epoch)  # boundary weight ramp (R8)

    def training_step(self, batch: dict[str, Tensor], batch_idx: int) -> Tensor:
        x = batch["x"]
        size = int(x.shape[0])
        output = self(x)
        if getattr(self.loss_fn, "takes_batch", False):
            loss, parts = self.loss_fn(output, batch)
            for name, value in parts.items():
                self.log(f"train/{name}", value, on_step=False, on_epoch=True, batch_size=size)
        else:
            if isinstance(output, tuple | list):
                raise ValueError("the model returned a tuple; use loss.TrainingLoss")
            loss = self.loss_fn(output, batch["y"])
        self.log(TRAIN_LOSS, loss, on_step=False, on_epoch=True, batch_size=size)
        return loss

    def predict_fire(self, x: np.ndarray, sel_cfg: Mapping[str, Any] | None = None) -> np.ndarray:
        """Logits of one whole fire, float32 (H, W), in fp32 on the module's device.

        `x` is the standardized float32 (12, H, W) input on the fire grid (fire UTM, 30 m
        pixels). Tiling follows `sel_cfg` (default: the module's `selection` section). The
        caller sets eval mode; the output keeps the input grid and transform.
        """
        sel_cfg = self.train_cfg["selection"] if sel_cfg is None else sel_cfg

        def predict_tiles(tiles: np.ndarray) -> np.ndarray:
            batch = torch.from_numpy(np.ascontiguousarray(tiles, dtype=np.float32))
            out = self(batch.to(device=self.device, dtype=torch.float32)).float()
            if out.ndim != 4 or out.shape[1] != 1:
                raise ValueError(f"the model must return (N, 1, H, W) logits, got {out.shape}")
            return out[:, 0].detach().cpu().numpy().astype(np.float32, copy=False)

        with torch.no_grad(), torch.autocast(device_type=self.device.type, enabled=False):
            return tiling.predict_whole_fire(np.asarray(x), predict_tiles, sel_cfg)

    def on_validation_epoch_start(self) -> None:
        self.fire_rows = []

    def validation_step(self, batch: dict[str, Any], batch_idx: int) -> None:
        logit = self.predict_fire(batch["x"])
        row = selection.fire_selection_row(
            logit, batch["observable"], batch["label"], self.train_cfg, self.labels_cfg
        )
        row["event_id"] = str(batch["event_id"])
        self.fire_rows.append(row)

    def on_validation_epoch_end(self) -> None:
        value = selection.selection_metric(self.fire_rows) if self.fire_rows else math.nan
        self.record_epoch(value)

    def record_epoch(self, value: float) -> None:
        """Log the selection metric; outside the sanity check also add a history row.

        The metric is logged as a float64 CPU tensor (MPS has no float64). A Python float
        would be stored as float32, and the callbacks would then miss an improvement smaller
        than the float32 spacing that the float64 history sees.
        """
        metric = torch.tensor(float(value), dtype=torch.float64, device="cpu")
        self.log(self.monitor, metric, prog_bar=True, batch_size=1)
        if self.trainer.sanity_checking:
            return
        optimizers = self.trainer.optimizers
        lr = float(optimizers[0].param_groups[0]["lr"]) if optimizers else None
        start = self._epoch_start
        self.history.append(
            {
                "epoch": int(self.current_epoch),
                self.monitor: float(value),
                "lr": lr,
                "fires": len(self.fire_rows),
                # Wall time of the epoch, training and validation: a slow data loader shows.
                EPOCH_SECONDS_KEY: None if start is None else time.monotonic() - start,
                DEVICE_KEY: device_name(self.device),
            }
        )
        if self.plateau is not None and self.trainer.state.fn == TrainerFn.FITTING:
            self.plateau.step(float(value))

    def configure_optimizers(self) -> torch.optim.Optimizer:
        """AdamW, and the ReduceLROnPlateau of `selection.plateau` as `self.plateau`.

        The module steps the scheduler itself, in `record_epoch`, right after the validation
        metric of an epoch is known: the same `step(metric)` once per epoch as Lightning's own
        epoch-end step, so the schedule is the same. Lightning would step it after last.ckpt is
        saved at validation end and does not repeat that step on resume, so a resumed run
        would cut the learning rate one epoch late. The scheduler state is saved in every
        checkpoint (`PLATEAU_KEY`) and loaded back here on resume.
        """
        opt_cfg, sel = self.train_cfg["optimizer"], _selection(self.train_cfg)
        if opt_cfg["name"] != "adamw":
            raise ValueError(f"optimizer.name must be 'adamw', got {opt_cfg['name']!r}")
        plateau = sel["plateau"]
        params = self.parameters()
        if "last_block_lr_scale" in opt_cfg:
            from burnmap.train.vit import base_state_keys

            encoder = self.model.siamese.encoder
            last_prefix = f"blocks.{len(encoder.blocks) - 1}."
            keys = base_state_keys(encoder)
            last = [
                p
                for name, p in encoder.named_parameters()
                if name.startswith(last_prefix) and name in keys
            ]
            if not last:
                raise ValueError("No pretrained final-block parameters found")
            last_ids = {id(p) for p in last}
            for p in last:
                p.requires_grad_(True)
            params = [
                {
                    "params": [
                        p for p in self.parameters() if p.requires_grad and id(p) not in last_ids
                    ]
                },
                {"params": last, "lr": float(opt_cfg["lr"]) * opt_cfg["last_block_lr_scale"]},
            ]
        optimizer = torch.optim.AdamW(
            params,
            lr=float(opt_cfg["lr"]),
            weight_decay=float(opt_cfg["weight_decay"]),
        )
        self.plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode=plateau["mode"],
            factor=float(plateau["factor"]),
            patience=int(plateau["patience"]),
            threshold=float(sel["min_delta"]),
            threshold_mode="abs",
        )
        if self._plateau_state is not None:
            self.plateau.load_state_dict(self._plateau_state)
        return optimizer


def build_callbacks(
    train_cfg: Config | Mapping[str, Any],
    out_dir: Path,
    early_stop: bool = True,
    use_logger: bool = False,
    monitor: str = MONITOR,
    checkpoint_type: type[ModelCheckpoint] = ModelCheckpoint,
) -> list[Callback]:
    """EarlyStopping (if `early_stop`), ModelCheckpoint to `<out_dir>/best.ckpt`, and a
    LearningRateMonitor when a logger is used. Stopping and checkpointing watch `monitor`."""
    sel = _selection(train_cfg)
    mode = sel["plateau"]["mode"]
    callbacks: list[Callback] = []
    if early_stop:
        callbacks.append(
            EarlyStopping(
                monitor=monitor,
                mode=mode,
                patience=int(sel["stop_patience"]),
                min_delta=float(sel["min_delta"]),
                check_on_train_epoch_end=False,
                strict=True,
            )
        )
    callbacks.append(
        checkpoint_type(
            dirpath=Path(out_dir),
            filename=BEST_NAME,
            monitor=monitor,
            mode=mode,
            save_top_k=1,
            save_on_train_epoch_end=False,
            enable_version_counter=False,
            save_last=False,
        )
    )
    if use_logger:
        callbacks.append(LearningRateMonitor(logging_interval="epoch"))
    return callbacks


def last_checkpoint_callback(out_dir: Path) -> ModelCheckpoint:
    """ModelCheckpoint that writes `<out_dir>/last.ckpt` after every validation, for resume.

    It has no monitor and keeps one file that it overwrites (`save_top_k=1`, file name
    `last`). Lightning 2.6 writes a `save_last=True` copy at validation end only when the same
    callback saved a top-k checkpoint in that step, so `save_top_k=0, save_last=True` writes
    last.ckpt only when the fit ends normally: a job killed at its time limit could not resume.
    Lightning runs checkpoint callbacks after the others and in list order, so give this one
    after the best-checkpoint callback: last.ckpt then holds the updated early-stopping and
    best-checkpoint state of the epoch.
    """
    return ModelCheckpoint(
        dirpath=Path(out_dir),
        filename=LAST_NAME,
        monitor=None,
        save_top_k=1,
        save_on_train_epoch_end=False,
        enable_version_counter=False,
    )


def build_trainer(
    train_cfg: Config | Mapping[str, Any],
    out_dir: Path,
    *,
    early_stop: bool = True,
    max_epochs: int | None = None,
    accelerator: str = "auto",
    precision: str | None = None,
    fast_dev_run: bool = False,
    logger: Any = False,
    resume: bool = False,
    monitor: str = MONITOR,
    checkpoint_type: type[ModelCheckpoint] = ModelCheckpoint,
    **extra: Any,
) -> L.Trainer:
    """Trainer of one fold run. `out_dir` must be absent or empty, so best.ckpt is never
    versioned, unless `resume` (then it must hold `last.ckpt`). max_epochs defaults to
    optimizer.max_epochs and precision to optimizer.precision. Extra keywords go to
    L.Trainer; extra callbacks are appended."""
    out_dir = Path(out_dir)
    if resume:
        if not (out_dir / f"{LAST_NAME}.ckpt").is_file():
            raise ValueError(f"resume needs {out_dir / (LAST_NAME + '.ckpt')}")
    elif out_dir.exists() and (not out_dir.is_dir() or any(out_dir.iterdir())):
        raise ValueError(f"the output folder must be absent or empty: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    opt_cfg = train_cfg["optimizer"]
    callbacks = build_callbacks(
        train_cfg,
        out_dir,
        early_stop=early_stop,
        use_logger=logger is not False,
        monitor=monitor,
        checkpoint_type=checkpoint_type,
    )
    callbacks.extend(extra.pop("callbacks", None) or [])
    return L.Trainer(
        max_epochs=int(opt_cfg["max_epochs"]) if max_epochs is None else int(max_epochs),
        accelerator=accelerator,
        precision=opt_cfg["precision"] if precision is None else precision,
        callbacks=callbacks,
        check_val_every_n_epoch=1,
        default_root_dir=out_dir,
        fast_dev_run=fast_dev_run,
        logger=logger,
        **extra,
    )


def _best(history: list[dict[str, Any]], monitor: str = MONITOR) -> tuple[int | None, float | None]:
    """(epoch, value) of the first finite maximum of the monitored metric."""
    best_epoch, best_value = None, None
    for row in history:
        value = row[monitor]
        if math.isfinite(value) and (best_value is None or value > best_value):
            best_epoch, best_value = int(row["epoch"]), float(value)
    return best_epoch, best_value


def fit_run(
    module: BurnmapModule,
    trainer: L.Trainer,
    train_loader: Iterable[Any],
    val_loader: Iterable[Any],
    ckpt_path: str | Path | None = None,
) -> dict[str, Any]:
    """Fit (from `ckpt_path` when given: a resume), then report the run.

    Keys: best_model_path ("" when no checkpoint was written, as in fast_dev_run),
    best_score and best_epoch (first epoch with the maximum metric in the history),
    stopped_epoch (EarlyStopping.stopped_epoch, None when it did not stop the run),
    epochs_run and history (one row per epoch: epoch, MONITOR, lr, fires, seconds = wall time of
    the epoch, device = the card that ran it).
    Raises RuntimeError when the best checkpoint holds another epoch than best_epoch.
    """
    trainer.fit(
        module,
        train_dataloaders=train_loader,
        val_dataloaders=val_loader,
        ckpt_path=None if ckpt_path is None else str(ckpt_path),
    )
    history = [dict(row) for row in module.history]
    best_epoch, best_score = _best(history, module.monitor)
    ckpt = trainer.checkpoint_callback
    best_path = str(ckpt.best_model_path) if ckpt is not None and ckpt.best_model_path else ""
    if best_path:
        saved = torch.load(best_path, map_location="cpu", weights_only=True)["epoch"]
        if best_epoch is None or int(saved) != best_epoch:
            raise RuntimeError(
                f"{best_path} holds epoch {saved}, but the best epoch of the history is "
                f"{best_epoch}"
            )
    stopper = trainer.early_stopping_callback
    stopped = None
    if stopper is not None and stopper.stopping_reason != EarlyStoppingReason.NOT_STOPPED:
        stopped = int(stopper.stopped_epoch)
    return {
        "best_model_path": best_path,
        "best_score": best_score,
        "best_epoch": best_epoch,
        "stopped_epoch": stopped,
        "epochs_run": int(trainer.fit_loop.epoch_progress.current.completed),
        "history": history,
    }


def load_best(module: nn.Module, path: str | Path) -> nn.Module:
    """Load the weights of a checkpoint into `module` (weights_only=True, on the CPU)."""
    if not str(path):
        raise ValueError("no checkpoint path (fast_dev_run writes none)")
    state = torch.load(Path(path), map_location="cpu", weights_only=True)["state_dict"]
    module.load_state_dict(state)
    return module


def score_heldout(
    module: BurnmapModule,
    fires: Iterable[dict[str, Any]],
    train_cfg: Config | Mapping[str, Any],
    labels_cfg: Mapping[str, Any],
) -> pd.DataFrame:
    """Gate-evaluator rows of the held-out fires (one per fire and pair), fp32, eval mode.

    It scores the weights the module holds now; after a fit use `score_best`. Each fire dict
    holds the keys of HELDOUT_FIRE_KEYS (see the module docstring); tier must be set and
    baseline_class may be None. The reference is in the fire UTM CRS (EPSG:326zz, metres);
    ref_area_m2 is its area in m2. The prediction is logit >= logit(threshold);
    `evaluate.evaluate_fire` gives the metrics. The module runs on its own device; move it
    first. Rows are sorted by (pair, Event_ID).
    """
    cut = selection.logit_threshold(train_cfg["threshold"])
    sel_cfg = train_cfg["selection"]
    was_training = module.training
    module.eval()
    rows = []
    try:
        for fire in fires:
            lacking = [key for key in HELDOUT_FIRE_KEYS if key not in fire]
            if lacking:
                raise ValueError(f"{fire.get('event_id')}: the held-out fire lacks {lacking}")
            pair, reference, grid = fire["pair"], fire["reference"], fire["grid"]
            if pair not in PAIRS:
                raise ValueError(f"{fire['event_id']}: pair {pair!r} is not one of {PAIRS}")
            if fire["tier"] is None:
                raise ValueError(f"{fire['event_id']}: a held-out fire needs a tier")
            if fire["label"] is None or reference is None or reference.is_empty:
                raise ValueError(f"{fire['event_id']}: a held-out fire needs label and reference")
            observable = np.asarray(fire["observable"]).astype(bool, copy=False)
            label = np.asarray(fire["label"])
            if observable.shape != grid.shape or label.shape != grid.shape:
                raise ValueError(f"{fire['event_id']}: arrays do not match the grid {grid.shape}")
            if not shapely.box(*grid.bounds).intersects(reference):
                raise ValueError(
                    f"{fire['event_id']}: the reference does not overlap the grid; "
                    f"it must be in the fire UTM CRS ({grid.crs}, metres)"
                )
            logit = module.predict_fire(fire["x"], sel_cfg)
            metrics = evaluate.evaluate_fire(
                logit >= cut, observable, label, reference, grid, train_cfg, labels_cfg
            )[0]
            rows.append(
                {
                    "Event_ID": str(fire["event_id"]),
                    "cluster": fire["cluster"],
                    "unit": fire["unit"],
                    "split_group": fire["split_group"],
                    "year": fire["year"],
                    "tier": str(fire["tier"]),
                    "baseline_class": fire["baseline_class"],
                    "fold": int(fire["fold"]),
                    "pair": pair,
                    "ref_area_m2": float(reference.area),
                    **metrics,
                }
            )
    finally:
        module.train(was_training)
    if not rows:
        raise ValueError("no held-out fires")
    table = pd.DataFrame(rows)
    duplicated = table.duplicated(["Event_ID", "pair"])
    if duplicated.any():
        raise ValueError(f"more than one row per fire and pair: {table['Event_ID'][duplicated]}")
    columns = [*HELDOUT_COLUMNS, *(c for c in table.columns if c not in HELDOUT_COLUMNS)]
    table = table[columns].sort_values(["pair", "Event_ID"], kind="stable")
    return table.reset_index(drop=True)


def score_best(
    module: BurnmapModule,
    result: Mapping[str, Any],
    fires: Iterable[dict[str, Any]],
    train_cfg: Config | Mapping[str, Any],
    labels_cfg: Mapping[str, Any],
) -> pd.DataFrame:
    """Load the best checkpoint of a fit into `module`, then `score_heldout` the fires.

    `result` is the output of fit_run. Raises ValueError when it has no checkpoint path (as
    after fast_dev_run). The weights are loaded on the CPU into the module's parameters.
    """
    path = str(result["best_model_path"] or "")
    if not path:
        raise ValueError("the run has no best checkpoint (fast_dev_run writes none)")
    load_best(module, path)
    return score_heldout(module, fires, train_cfg, labels_cfg)


def _partial(path: Path) -> Path:
    """The temporary name of a table: written there, checked, then renamed to `path`, so a job
    killed while it writes never leaves a table under the final name."""
    return path.with_name(path.name + ".partial")


def write_heldout(out_dir: Path, table: pd.DataFrame) -> Path:
    """Write `<out_dir>/heldout.parquet` (plain parquet, no geometry) under a temporary name,
    read it back, check, then rename it."""
    missing = [c for c in HELDOUT_COLUMNS if c not in table.columns]
    if missing:
        raise ValueError(f"the held-out table lacks columns {missing}")
    path = Path(out_dir) / HELDOUT_FILE
    part = _partial(path)
    table.to_parquet(part, index=False)
    back = pd.read_parquet(part)
    if list(back.columns) != list(table.columns) or len(back) != len(table):
        raise RuntimeError(f"{path}: read-back columns or row count differ")
    for column in ("Event_ID", "pair", "fold", "tier", "baseline_class"):
        before = [None if pd.isna(v) else v for v in table[column]]
        if [None if pd.isna(v) else v for v in back[column]] != before:
            raise RuntimeError(f"{path}: read-back {column} differs")
    if not np.allclose(back["iou"], table["iou"], rtol=0.0, atol=0.0, equal_nan=True):
        raise RuntimeError(f"{path}: read-back IoU differs")
    part.replace(path)
    return path


def _plain(value: Any) -> Any:
    """JSON-safe copy: numpy scalars to Python, non-finite floats to None, paths to str."""
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def write_run_log(
    out_dir: Path,
    train_cfg_config: Config,
    *,
    arch: str,
    seed: int,
    fold: int,
    train_ids: Iterable[str],
    heldout_ids: Iterable[str],
    result: Mapping[str, Any],
    extra: Mapping[str, Any] | None = None,
) -> Path:
    """Write `<out_dir>/run_log.json`, read it back and check it.

    `extra` adds keys (run, declared differences, no-fire IDs, pos_weight); it may not
    replace a key of the base log.

    It records the config hash, the uv.lock hash, the git commit, arch, seed, fold, the sorted
    training and held-out fire lists, the best and stop epochs, the best checkpoint path and
    the per-epoch history (metric, learning rate, fires, seconds, device). `result` is the output
    of fit_run.
    Non-finite numbers are written as null. Raises ValueError when `seed` is not
    `run_seed(train_cfg, fold)` (the fold f run uses seed f).
    """
    expected_seed = run_seed(train_cfg_config, fold)
    if isinstance(seed, bool) or int(seed) != seed or int(seed) != expected_seed:
        raise ValueError(f"seed {seed!r} for fold {fold}; the config gives seed {expected_seed}")
    train = sorted(str(i) for i in train_ids)
    heldout = sorted(str(i) for i in heldout_ids)
    shared = sorted(set(train) & set(heldout))
    if shared:
        raise ValueError(f"fires both in training and held out: {shared[:5]}")
    payload = _plain(
        {
            "config_path": str(train_cfg_config.path),
            "config_sha256": train_cfg_config.sha256,
            "lock_sha256": lock_sha256(),
            "git_commit": git_commit(),
            "arch": arch,
            "seed": int(seed),
            "fold": int(fold),
            "monitor": MONITOR,
            "n_train": len(train),
            "n_heldout": len(heldout),
            "train_ids": train,
            "heldout_ids": heldout,
            "best_epoch": result["best_epoch"],
            "best_score": result["best_score"],
            "stopped_epoch": result["stopped_epoch"],
            "epochs_run": result["epochs_run"],
            "best_model_path": result["best_model_path"],
            "history": result["history"],
        }
    )
    clash = sorted(set(extra or {}) & set(payload))
    if clash:
        raise ValueError(f"extra keys replace base keys of the run log: {clash}")
    payload.update(_plain(dict(extra or {})))
    return _write_run_log_file(Path(out_dir) / RUN_LOG_FILE, payload)


def _write_run_log_file(path: Path, payload: Mapping[str, Any]) -> Path:
    """Write run_log.json under a temporary name, read it back, then rename it. run_log.json
    is the "finished" mark of a run (oof.fold_scored), so a write that stops part way (a full
    quota, a kill) must never leave a file under the final name."""
    part = _partial(path)
    part.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    if json.loads(part.read_text()) != payload:
        raise RuntimeError(f"{path}: read-back content differs")
    part.replace(path)
    return path


def apply_overrides(values: Mapping[str, Any], declared: Mapping[str, Any]) -> dict[str, Any]:
    """A deep copy of the config values with the declared differences of a run applied.

    `declared` maps dotted keys ("loss.boundary.enabled") to values. Every key must exist
    already, so a typo never adds a key that no code reads.
    """
    out = copy.deepcopy(dict(values))
    for dotted, value in declared.items():
        parts = str(dotted).split(".")
        node: Any = out
        for part in parts[:-1]:
            if not isinstance(node, dict) or part not in node:
                raise KeyError(f"declared key {dotted!r}: {part!r} is not in the config")
            node = node[part]
        if not isinstance(node, dict) or parts[-1] not in node:
            raise KeyError(f"declared key {dotted!r} is not in the config")
        node[parts[-1]] = copy.deepcopy(value)
    return out


def resolve_run(
    values: Mapping[str, Any], run: str | None, arch: str | None, parent: str | None
) -> dict[str, Any]:
    """Arch, declared differences and folder kind of a run.

    With `run`, `runs.<run>` gives the arch (`parent`: the arch given in `parent`, which
    must be the arch of R1 or R2) and `set`; `arch`, when also given, must agree. Without
    `run`, the arch is `arch` or the first of `model.archs`, with no declared difference.
    """
    if run is None:
        if parent is not None:
            raise ValueError("--parent needs --run")
        chosen = arch or str(values["model"]["archs"][0])
        return {"run": None, "arch": chosen, "parent": None, "declared": {}, "stretch": False}
    runs = values["runs"]
    if run not in runs:
        raise ValueError(f"run {run!r} is not in runs: {sorted(runs)}")
    spec = runs[run]
    want = str(spec["arch"])
    if want == PARENT_ARCH:
        allowed = sorted({str(runs[r]["arch"]) for r in PARENT_RUNS})
        if parent not in allowed:
            raise ValueError(f"run {run} is built on the R1/R2 winner: give --parent {allowed}")
        want = str(parent)
    elif parent is not None:
        raise ValueError(f"run {run} has arch {want}; --parent applies to arch 'parent' only")
    if arch is not None and arch != want:
        raise ValueError(f"--arch {arch} differs from the arch {want} of run {run}")
    return {
        "run": run,
        "arch": want,
        "parent": parent,
        "declared": dict(spec.get("set") or {}),
        "stretch": bool(spec.get("stretch", False)),
    }


def score_heldout_neg(
    module: BurnmapModule,
    items: Iterable[dict[str, Any]],
    train_cfg: Config | Mapping[str, Any],
    labels_cfg: Mapping[str, Any],
) -> pd.DataFrame:
    """False-positive rows of the held-out no-fire scenes of a fold, fp32, eval mode.

    Each item is a validation item (`dataset.whole_item`, canonical pair) plus "scene_group"
    and "fold". The prediction is post-processed as for the gate IoU
    (`selection.fire_selection_row`). scored_px = pixels whose label is not ignore; fp_frac =
    fp_px / scored_px (NaN when no pixel is scored). Rows are sorted by Event_ID; the frame
    has the columns NEG_COLUMNS even when there is no scene.
    """
    was_training = module.training
    module.eval()
    rows = []
    try:
        for item in items:
            logit = module.predict_fire(item["x"], train_cfg["selection"])
            label = np.asarray(item["label"])
            row = selection.fire_selection_row(
                logit, item["observable"], label, train_cfg, labels_cfg
            )
            scored = int((label != labels_cfg["ignore"]).sum())
            rows.append(
                {
                    "Event_ID": str(item["event_id"]),
                    "scene_group": str(item["scene_group"]),
                    "fold": int(item["fold"]),
                    "pair": "canonical",
                    "scored_px": scored,
                    "pred_px": int(row["pred_px"]),
                    "fp_px": int(row["fp_px"]),
                    "fp_frac": row["fp_px"] / scored if scored else math.nan,
                    "empty": bool(row["empty"]),
                }
            )
    finally:
        module.train(was_training)
    table = pd.DataFrame(rows, columns=list(NEG_COLUMNS))
    return table.sort_values("Event_ID", kind="stable").reset_index(drop=True)


def write_heldout_neg(out_dir: Path, table: pd.DataFrame) -> Path:
    """Write `<out_dir>/heldout_neg.parquet` (plain parquet) under a temporary name, read it
    back, check, then rename it."""
    if list(table.columns) != list(NEG_COLUMNS):
        raise ValueError(f"the no-fire table needs the columns {NEG_COLUMNS}")
    if table["Event_ID"].duplicated().any():
        raise ValueError("more than one row per no-fire scene")
    path = Path(out_dir) / HELDOUT_NEG_FILE
    part = _partial(path)
    table.to_parquet(part, index=False)
    back = pd.read_parquet(part)
    if list(back.columns) != list(table.columns) or len(back) != len(table):
        raise RuntimeError(f"{path}: read-back columns or row count differ")
    if back["Event_ID"].tolist() != table["Event_ID"].tolist():
        raise RuntimeError(f"{path}: read-back Event_ID differs")
    part.replace(path)
    return path


def write_overfit_log(out_dir: Path, train_cfg_config: Config, payload: Mapping[str, Any]) -> Path:
    """Write `<out_dir>/run_log.json` of an overfit run (mode "overfit") under a temporary name,
    read it back, then rename it."""
    content = _plain(
        {
            "mode": "overfit",
            "config_path": str(train_cfg_config.path),
            "config_sha256": train_cfg_config.sha256,
            "lock_sha256": lock_sha256(),
            "git_commit": git_commit(),
            "monitor": MONITOR,
            **dict(payload),
        }
    )
    return _write_run_log_file(Path(out_dir) / RUN_LOG_FILE, content)


def _out_dir(args: argparse.Namespace, spec: Mapping[str, Any]) -> Path | None:
    """The run folder: --out, else RUNS/[stretch/]<arm>/fold<f> from --runs and --run."""
    if args.out:
        return Path(args.out)
    if args.runs and spec["run"] and args.fold is not None:
        base = Path(args.runs) / STRETCH_DIR if spec["stretch"] else Path(args.runs)
        return base / str(spec["run"]) / f"fold{int(args.fold)}"
    return None


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train one arm on one fold.")
    parser.add_argument("--config", required=True, help="configs/train_v1.yaml")
    parser.add_argument("--data-config", default="configs/data_v1.yaml")
    parser.add_argument("--data", required=True, help="cache folder (burnmap.train.cache)")
    parser.add_argument("--folds", default=None, help="splits/folds_v1.parquet")
    parser.add_argument("--fold", type=int, default=None)
    parser.add_argument("--arch", default=None)
    parser.add_argument("--run", default=None, help="arm of `runs` in the config, e.g. R1")
    parser.add_argument("--parent", default=None, help="arch of the R1/R2 winner")
    parser.add_argument("--seed", type=int, default=None, help="must equal seeds[fold]")
    parser.add_argument("--out", default=None, help="run folder")
    parser.add_argument("--runs", default=None, help="RUNS root; with --run gives the folder")
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--overfit-fires", type=int, default=None)
    parser.add_argument("--fast-dev-run", action="store_true")
    parser.add_argument("--workers", type=int, default=0, help="data-loader processes")
    parser.add_argument("--accelerator", default="auto")
    parser.add_argument(
        "--weights", default=None, help="folder of the pinned ViT file; default BURNMAP_WEIGHTS"
    )
    return parser


def require_fuel_layers(values: Mapping[str, Any], cache: Any, ids: Iterable[str]) -> int:
    """With `aux.fuel.enabled` (run R12), the number of training events that have a fuel layer.

    Raises SystemExit when none has one: every fuel slot would be off, the fuel loss 0, and the
    run would train the parent arm under another name. Returns 0 when the fuel head is
    off.
    """
    if not bool(values["aux"]["fuel"]["enabled"]):
        return 0
    ids = list(ids)
    with_fuel = sum(bool(cache.entry(i).get("fuel")) for i in ids)
    if with_fuel == 0:
        raise SystemExit(
            f"aux.fuel.enabled, but none of the {len(ids)} training events in the cache has a "
            "fuel layer: every fuel slot would be off. Stage the fuel layers (burnmap.data.fuel) "
            "and build the cache again."
        )
    print(f"fuel layers: {with_fuel} of {len(ids)} training events")
    return with_fuel


def _fold_lists(
    cache: Any, folds_table: pd.DataFrame, fold: int, pool: list[str]
) -> dict[str, list[str]]:
    """Training and held-out fires and no-fire scenes of fold `fold` that the cache holds.

    Fires come from `folds.fold_fires`; the listed fires without a cached stack are returned
    as `*_missing`. No-fire scenes: neg_dev scenes of another fold train, those of the fold
    are held out. The cache holds no neg_test scene.
    """
    from burnmap.data.folds import fold_fires
    from burnmap.train.cache import FIRE, NEGATIVE

    train_all, held_all = fold_fires(folds_table, fold, pool)
    cached = set(cache.ids(FIRE))
    negatives = cache.ids(NEGATIVE)
    neg_fold = {i: int(cache.entry(i)["fold"]) for i in negatives}
    return {
        "train": [i for i in train_all if i in cached],
        "held": [i for i in held_all if i in cached],
        "train_missing": [i for i in train_all if i not in cached],
        "held_missing": [i for i in held_all if i not in cached],
        "train_neg": [i for i in negatives if neg_fold[i] != fold],
        "held_neg": [i for i in negatives if neg_fold[i] == fold],
    }


def main(argv: list[str] | None = None) -> int:
    """Command line of one run; see the module docstring. Returns the exit status."""
    from burnmap.config import load_config
    from burnmap.train import dataset as ds
    from burnmap.train.cache import FIRE, NEGATIVE, Cache
    from burnmap.train.loss import TrainingLoss
    from burnmap.train.model import VIT_ARCH, build_model

    args = _parser().parse_args(argv)
    base = load_config(args.config)
    data_cfg = load_config(args.data_config).values
    labels_cfg = data_cfg["labels"]
    spec = resolve_run(base.values, args.run, args.arch, args.parent)
    values = apply_overrides(base.values, spec["declared"])
    train_cfg = Config(path=base.path, values=values, sha256=base.sha256)
    overfit = args.overfit_fires is not None
    if overfit and (args.folds or args.fold is not None or args.fast_dev_run):
        raise SystemExit("--overfit-fires takes no --folds, --fold or --fast-dev-run")
    if (args.folds is None) != (args.fold is None):
        raise SystemExit("--folds and --fold go together")
    if args.folds is None and not (overfit or args.fast_dev_run):
        raise SystemExit("a fold run needs --folds and --fold")

    cache = Cache(args.data)
    norm, norm_sha = cache.norm_stats(int(values["input"]["bands_per_date"]))
    fires = cache.ids(FIRE)
    folds_table, fold, crops_per_fire = None, None, None
    lists: dict[str, list[str]] = {"train_missing": [], "held_missing": [], "held_neg": []}
    if args.folds is not None:
        fold = int(args.fold)
        seed = run_seed(train_cfg, fold)
        if args.seed is not None and int(args.seed) != seed:
            raise SystemExit(f"--seed {args.seed}: fold {fold} uses seed {seed} (seeds[fold])")
        columns = ["Event_ID", "cluster", "unit", "split_group", "split", "year", "fold"]
        folds_table = pd.read_parquet(args.folds, columns=columns)
        pool = [str(s) for s in data_cfg["folds"]["pool"]]
        lists = _fold_lists(cache, folds_table, fold, pool)
        if not lists["train"] or not lists["held"]:
            raise SystemExit(f"fold {fold}: no cached training or held-out fire")
    elif overfit:
        if args.seed is None:
            raise SystemExit("--overfit-fires needs --seed")
        seed, count = int(args.seed), int(args.overfit_fires)
        if not 1 <= count <= len(fires):
            raise SystemExit(f"--overfit-fires {count}: the cache has {len(fires)} fires")
        lists |= {"train": fires[:count], "held": fires[:count], "train_neg": []}
        crops_per_fire = int(values["sampling"]["overfit_crops_per_fire"])
    else:  # fast dev run without folds: every cached fire trains, the first validates
        if not fires:
            raise SystemExit("the cache has no fire")
        seed = int(args.seed) if args.seed is not None else run_seed(train_cfg, 0)
        lists |= {"train": fires, "held": fires[:1], "train_neg": cache.ids(NEGATIVE)}
    train_ids, held_ids, train_neg = lists["train"], lists["held"], lists["train_neg"]
    source = ds.CropSource(
        cache, values, data_cfg, train_ids, train_neg, norm, seed, crops_per_fire=crops_per_fire
    )
    batch = int(values["optimizer"]["batch"])
    full_batches = len(source) // batch
    if full_batches == 0 and not args.fast_dev_run:  # checked before any file is written
        hint = " Give sampling.overfit_crops_per_fire a larger value." if overfit else ""
        raise SystemExit(
            f"an epoch has {len(source)} crops, fewer than one batch of {batch}: nothing would "
            f"train.{hint}"
        )
    require_fuel_layers(values, cache, [*train_ids, *train_neg])

    temporary = None
    out = _out_dir(args, spec)
    if out is None:
        if not args.fast_dev_run:
            raise SystemExit("give --out, or --runs with --run and --fold")
        temporary = out = Path(tempfile.mkdtemp(prefix="burnmap_fast_dev_"))
    if (out / RUN_LOG_FILE).is_file() and not args.fast_dev_run:
        print(f"{out}: {RUN_LOG_FILE} exists; the run is finished")
        return 0
    last = out / f"{LAST_NAME}.ckpt"
    resume = last.is_file() and not args.fast_dev_run
    if not resume and temporary is None and out.is_dir() and any(out.iterdir()):
        raise SystemExit(
            f"{out} holds files but no {last.name} and no {RUN_LOG_FILE}: a run that stopped "
            "before its first checkpoint, or the folder of another run. Look at it, delete it "
            "and submit again."
        )

    seed_run(seed)  # before the model is built: the fold f initialisation uses seed f
    build_kwargs: dict[str, Any] = {}
    if spec["arch"] == VIT_ARCH:
        from burnmap.train.vit import fetch_pretrained

        folder = args.weights or os.environ.get("BURNMAP_WEIGHTS")
        if not folder:
            raise SystemExit("vitsiam needs --weights or BURNMAP_WEIGHTS")
        weights_cfg = values["model"]["vit"]["weights"]
        build_kwargs = {"norm_stats": norm, "checkpoint": fetch_pretrained(weights_cfg, folder)}
    model = build_model(spec["arch"], train_cfg, **build_kwargs)

    extra_callbacks: list[Callback] = []
    if not args.fast_dev_run:  # last.ckpt after every validation, for resume
        extra_callbacks.append(last_checkpoint_callback(out))
    trainer = build_trainer(
        train_cfg,
        out,
        early_stop=not overfit,
        max_epochs=args.max_epochs,
        accelerator=args.accelerator,
        devices=1,
        fast_dev_run=args.fast_dev_run,
        resume=resume,
        callbacks=extra_callbacks,
        enable_progress_bar=False,
        num_sanity_val_steps=0,
    )  # a fresh run: the folder is checked empty and created here, before any file is written

    pw_path = out / POS_WEIGHT_FILE
    if resume and pw_path.is_file():
        pos = json.loads(pw_path.read_text())
    else:
        loss_cfg = values["loss"]
        estimator = ds.CropSource(cache, values, data_cfg, train_ids, [], norm, seed, augment=False)
        pos = ds.estimate_pos_weight(
            estimator, int(loss_cfg["pos_weight_crops"]), loss_cfg["pos_weight_clip"]
        )
        if not args.fast_dev_run:
            pw_path.write_text(json.dumps(_plain(pos), indent=2) + "\n")
    print(f"pos_weight {pos['pos_weight']:.4f} (ratio {pos['ratio']}) from {pos['crops']} crops")
    loss_fn = TrainingLoss(values, labels_cfg, float(pos["pos_weight"]))
    module = BurnmapModule(model, train_cfg, labels_cfg, loss_fn)

    # A fast dev run on fewer crops than one batch trains on one partial batch.
    train_loader = ds.make_train_loader(source, batch, args.workers, drop_last=full_batches > 0)
    val_loader = ds.make_fire_loader(
        ds.FireDataset(cache, held_ids, "canonical", norm, values, data_cfg),
        args.workers,
        collate_fire,
    )
    result = fit_run(module, trainer, train_loader, val_loader, last if resume else None)
    device = trainer.strategy.root_device
    print(
        f"best epoch {result['best_epoch']}, best {MONITOR} {result['best_score']}, "
        f"{result['epochs_run']} epochs on {device_name(device)}"
    )
    peak = gpu_peak_line(device)
    if peak is not None:
        print(peak)
    if not result["history"]:
        raise SystemExit("the fit ended without a validated epoch: no training batch ran")
    if args.fast_dev_run:
        if temporary is not None:
            shutil.rmtree(temporary, ignore_errors=True)
        print(f"fast dev run passed: {len(train_ids)} fires, {len(train_neg)} no-fire scenes")
        return 0

    common = {
        "run": spec["run"],
        "parent": spec["parent"],
        "stretch": spec["stretch"],
        "declared": spec["declared"],
        "pos_weight": pos,
        "norm_stats_sha256": norm_sha,
        "cache_index_sha256": cache.index_sha256,
        "resumed": bool(resume),
        DEVICE_KEY: device_name(device),  # the card of this job; history rows name each epoch's
    }
    if overfit:
        write_overfit_log(
            out,
            train_cfg,
            {
                **common,
                "arch": spec["arch"],
                "seed": seed,
                "overfit_ids": train_ids,
                "best_epoch": result["best_epoch"],
                "best_score": result["best_score"],
                "epochs_run": result["epochs_run"],
                "best_model_path": result["best_model_path"],
                "history": result["history"],
            },
        )
        return 0

    use_gpu = torch.cuda.is_available() and args.accelerator != "cpu"
    module.to(torch.device("cuda" if use_gpu else "cpu"))  # the fit ends with the module on CPU
    rows = folds_table.set_index("Event_ID")

    def heldout() -> Iterable[dict[str, Any]]:
        for event_id in held_ids:
            for pair in ds.PAIR_KEYS:
                if pair in cache.entry(event_id)["pairs"]:
                    row = rows.loc[event_id]
                    yield ds.heldout_fire(cache, event_id, pair, row, norm, values, data_cfg)

    def heldout_neg() -> Iterable[dict[str, Any]]:
        for event_id in lists["held_neg"]:
            entry = cache.entry(event_id)
            item = ds.whole_item(cache, event_id, "canonical", norm, values, data_cfg)
            yield item | {"scene_group": entry["scene_group"], "fold": entry["fold"]}

    write_heldout(out, score_best(module, result, heldout(), train_cfg, labels_cfg))
    write_heldout_neg(out, score_heldout_neg(module, heldout_neg(), train_cfg, labels_cfg))
    write_run_log(
        out,
        train_cfg,
        arch=spec["arch"],
        seed=seed,
        fold=fold,
        train_ids=train_ids,
        heldout_ids=held_ids,
        result=result,
        extra={
            "mode": "fold",
            **common,
            "train_neg_ids": train_neg,
            "train_control_ids": [i for i in train_ids if cache.entry(i).get("control")],
            "heldout_neg_ids": lists["held_neg"],
            "n_train_neg": len(train_neg),
            "n_heldout_neg": len(lists["held_neg"]),
            "train_ids_missing": lists["train_missing"],
            "heldout_ids_missing": lists["held_missing"],
        },
    )
    print(f"wrote {out / HELDOUT_FILE}, {out / HELDOUT_NEG_FILE} and {out / RUN_LOG_FILE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
