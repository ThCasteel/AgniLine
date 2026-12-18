"""ONNX models through the gate evaluator. No torch.

    uv run python -m burnmap.train.onnx_eval --root "$DATA" --split train \
        --models bmb_small,prithvi_burnscars --out "$RUNS/baselines_onnx_train.parquet"

`--threads N` gives the ONNX Runtime session N intra-op threads and 1 inter-op thread (default:
SLURM_CPUS_PER_TASK, else the ONNX Runtime default, the CPU count of the whole node). The
scores do not change with N.

Only ONNX Runtime runs the models. Every model value comes from
`configs/baselines_onnx_v1.yaml`; the files are in `$BURNMAP_WEIGHTS/<weights_subdir>/` (or
`--weights`), and a file is used only when its SHA-256 equals the configured value.

Three adapters, chosen by `models.<name>.input.units`:

- `dn` (B6, `bmb_small`, Blue Marble Burn small): a single-date model. DN = reflectance /
  `conventions.reflectance.scale` (10^4 x reflectance, the stored value), clipped at
  `clip_min`; a nodata pixel is DN 0 in every band. The 6 stack bands go to the positions
  `slots` of the 13-band input as (DN - mean) / sd; the other positions are 0.
- `reflectance` (B7, `prithvi_burnscars`, Prithvi-EO-2.0-300M-BurnScars): a single-date model.
  Reflectance clipped at `clip_min`, nodata 0, then (reflectance - mean) / sd for the 6 bands.
- `standardized` (`agniline_cnn` and `agniline_vit`, our own exports): the 12-band pair
  models. Each band is (reflectance - mean) / sd with the statistics of
  `stats/norm_stats_v1.json`, pre date first; nodata is `input.nodata_after_standardization`.
  The output is one logit.

A single-date model gives a burned probability P for each date (softmax over the 2 classes).
Burned = P_post x (1 - P_pre) >= `new_burn.threshold` and observable. The pair model gives
burned = logit >= logit(`threshold` of configs/train_v1.yaml) and observable. Each raster is
predicted with `tiling.predict_whole_fire` (the tiles of `selection`, reflect padding), with one
model call per tile, so the output is on the fire grid (fire UTM, EPSG:326zz, 30 m pixels,
metres). The mask then goes through `evaluate.evaluate_fire`. Rows have the columns of
`baselines.run_fire`; `method` is the model name. Areas in acres are geodesic on WGS 84.

Both ready-made models were trained on HLS Burn Scars (US fires of 2018 to 2021). They can
have seen our fires, so their scores on our fires can be too high (`caveat` in the config).
"""

import argparse
import hashlib
import json
import math
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import geopandas as gpd
import numpy as np
import onnxruntime as ort
import pandas as pd
from shapely.geometry.base import BaseGeometry

from burnmap.config import data_root, load_config
from burnmap.data.grids import Grid, reproject_geometry
from burnmap.data.labels import pair_label
from burnmap.data.stage import COMPLETE
from burnmap.imagery import cog
from burnmap.imagery.radiometry import valid_mask
from burnmap.train import baselines, selection, tiling
from burnmap.train.evaluate import evaluate_fire, summarize

WEIGHTS_ENV = "BURNMAP_WEIGHTS"
ONNX_CONFIG = "configs/baselines_onnx_v1.yaml"
NORM_STATS = "stats/norm_stats_v1.json"  # under the data root
SINGLE_DATE_UNITS = ("dn", "reflectance")
PAIR_UNITS = "standardized"
CPU_PROVIDER = "CPUExecutionProvider"
CAVEAT = (
    "caveat: the ready-made models were trained on HLS Burn Scars (US fires of 2018 to 2021). "
    "They can have seen these fires, so their scores can be too high."
)


class Predictor(Protocol):
    """Binary burned mask of one pre/post pair, before the evaluator's post-processing.

    `pre` and `post` are stored reflectance (bands, H, W) on the fire grid (int16 =
    round(reflectance / scale), nodata -32768); `observable` is True where both dates hold
    data. `roles` names the two images and `memo` is a dict that lives for one fire: a
    single-date model keeps the probability raster of a role there, so a role that two pairs
    share is predicted once. Returns (mask (H, W) bool, info for the row).
    """

    def __call__(
        self,
        pre: np.ndarray,
        post: np.ndarray,
        observable: np.ndarray,
        *,
        roles: tuple[str, str],
        memo: dict[Any, np.ndarray],
    ) -> tuple[np.ndarray, dict[str, float]]: ...


@dataclass(frozen=True)
class OnnxModel:
    """One loaded model: its config entry (`models.<name>`), its session and its file hash."""

    name: str
    cfg: Mapping[str, Any]
    session: ort.InferenceSession
    sha256: str


def weights_root(weights: str | Path | None = None) -> Path:
    """The weights folder from `--weights`, else from the environment variable BURNMAP_WEIGHTS."""
    value = weights if weights is not None else os.environ.get(WEIGHTS_ENV)
    if not value:
        raise SystemExit(f"Give --weights or set {WEIGHTS_ENV}; model files are never in git.")
    path = Path(value)
    if not path.is_dir():
        raise SystemExit(f"Weights folder does not exist: {path}")
    return path


def file_sha256(path: Path) -> str:
    """SHA-256 of a file as lower-case hex."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def model_file(name: str, onnx_cfg: Mapping[str, Any], weights: Path) -> Path:
    """Path of a model file: <weights>/<weights_subdir>/<models.name.file>."""
    return (
        Path(weights) / str(onnx_cfg["weights_subdir"]) / str(model_entry(name, onnx_cfg)["file"])
    )


def model_entry(name: str, onnx_cfg: Mapping[str, Any]) -> Mapping[str, Any]:
    """The config entry `models.<name>`; an unknown name raises ValueError."""
    models = onnx_cfg["models"]
    if name not in models:
        raise ValueError(f"unknown model {name!r}; the config has {sorted(models)}")
    return models[name]


def _check_layout(name: str, cfg: Mapping[str, Any], n_bands: int, tile_px: int) -> None:
    """Check the configured layout of one model. Raises ValueError."""
    inp, out = cfg["input"], cfg["output"]
    in_shape, out_shape = [int(v) for v in inp["shape"]], [int(v) for v in out["shape"]]
    units = inp["units"]
    if units not in (*SINGLE_DATE_UNITS, PAIR_UNITS):
        raise ValueError(f"{name}: input.units {units!r} is not known")
    if len(in_shape) != 4 or in_shape[0] != 1 or in_shape[2:] != [tile_px, tile_px]:
        raise ValueError(
            f"{name}: input.shape {in_shape} must be (1, C, {tile_px}, {tile_px}), the tile of "
            "selection.tile_px"
        )
    classes = 1 if units == PAIR_UNITS else 2
    if out_shape != [1, classes, tile_px, tile_px]:
        raise ValueError(
            f"{name}: output.shape {out_shape} must be (1, {classes}, {tile_px}, {tile_px})"
        )
    if units == PAIR_UNITS:
        if in_shape[1] != 2 * n_bands:
            raise ValueError(f"{name}: a pair model takes {2 * n_bands} bands, not {in_shape[1]}")
        return
    if int(out["burned_index"]) not in (0, 1):
        raise ValueError(f"{name}: output.burned_index must be 0 or 1")
    mean, sd = np.asarray(cfg["mean"], dtype=np.float64), np.asarray(cfg["sd"], dtype=np.float64)
    if mean.shape != (in_shape[1],) or sd.shape != mean.shape:
        raise ValueError(f"{name}: mean and sd need one value for each of {in_shape[1]} inputs")
    if not (np.isfinite(mean).all() and np.isfinite(sd).all() and (sd > 0).all()):
        raise ValueError(f"{name}: mean must be finite and sd finite and above 0")
    slots = cfg.get("slots")
    if slots is None:
        if in_shape[1] != n_bands:
            raise ValueError(f"{name}: without slots the model must take {n_bands} bands")
    elif (
        len(slots) != n_bands
        or len(set(slots)) != n_bands
        or not all(isinstance(s, int) and 0 <= s < in_shape[1] for s in slots)
    ):
        raise ValueError(
            f"{name}: slots must give {n_bands} different positions below {in_shape[1]}"
        )


def default_threads() -> int | None:
    """The default of --threads: SLURM_CPUS_PER_TASK when it is set, else None (ONNX Runtime
    chooses, which is the CPU count of the whole node). Raises ValueError for a bad value."""
    return baselines.slurm_cpus()


def add_threads_option(parser: argparse.ArgumentParser) -> None:
    """The option --threads of the commands that open a model session."""
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="intra-op threads of the ONNX Runtime session; default: "
        f"{baselines.CPUS_ENV}, else the ONNX Runtime default",
    )


def threads_from_args(parser: argparse.ArgumentParser, value: int | None) -> int | None:
    """The value of --threads, or its default; a value below 1 ends with a parser error."""
    source = ""
    if value is None:
        try:
            value = default_threads()
        except ValueError as error:
            parser.error(f"--threads: {error}")
        source = f" (from {baselines.CPUS_ENV})"
    if value is not None and value < 1:
        parser.error(f"--threads {value}{source}: give 1 or more")
    return value


def session_options(threads: int | None) -> ort.SessionOptions:
    """Session options: `threads` intra-op threads and 1 inter-op thread; None keeps the
    defaults of ONNX Runtime. Raises ValueError when `threads` is below 1."""
    options = ort.SessionOptions()
    if threads is not None:
        if threads < 1:
            raise ValueError(f"threads must be 1 or more, not {threads}")
        options.intra_op_num_threads = int(threads)
        options.inter_op_num_threads = 1
    return options


def load_model(
    name: str,
    onnx_cfg: Mapping[str, Any],
    path: Path,
    data_cfg: Mapping[str, Any],
    sel_cfg: Mapping[str, Any],
    *,
    provider: str = CPU_PROVIDER,
    allow_unpinned: bool = False,
    threads: int | None = None,
) -> OnnxModel:
    """Open one model file with ONNX Runtime after the hash and layout checks.

    `path` is the model file. Its SHA-256 must equal `models.<name>.sha256`; a null value in
    the config is an error unless `allow_unpinned` is set (a trial run: the hash is printed so
    that it can be recorded). The session's input and output must have the configured names
    and shapes, and the tile must be `sel_cfg["tile_px"]` pixels. The session must run on
    `provider`: ONNX Runtime falls back to the CPU with a warning only. `threads` goes to
    `session_options`. Raises ValueError.
    """
    cfg = model_entry(name, onnx_cfg)
    _check_layout(name, cfg, len(data_cfg["bands"]), int(sel_cfg["tile_px"]))
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"{name}: no model file at {path}")
    digest, pinned = file_sha256(path), cfg["sha256"]
    if pinned is None:
        if not allow_unpinned:
            raise ValueError(
                f"{name}: models.{name}.sha256 is null. Record the SHA-256 of {path.name} "
                f"({digest}) in the config, or pass --allow-unpinned for a trial run"
            )
        print(f"{name}: not pinned; SHA-256 of {path.name} is {digest}")
    elif digest != str(pinned).lower():
        raise ValueError(f"{name}: SHA-256 of {path} is {digest}; the config gives {pinned}")
    session = ort.InferenceSession(
        str(path), sess_options=session_options(threads), providers=[provider]
    )
    if provider not in session.get_providers():
        raise ValueError(
            f"{name}: {provider} did not load (ONNX Runtime {ort.__version__} has "
            f"{ort.get_available_providers()} and would run on {session.get_providers()})"
        )
    inputs, outputs = session.get_inputs(), {o.name: o for o in session.get_outputs()}
    inp, out = cfg["input"], cfg["output"]
    if len(inputs) != 1 or inputs[0].name != inp["name"]:
        raise ValueError(
            f"{name}: the graph inputs are {[i.name for i in inputs]}; expected [{inp['name']!r}]"
        )
    if list(inputs[0].shape) != list(inp["shape"]):
        raise ValueError(f"{name}: input shape {inputs[0].shape}; the config gives {inp['shape']}")
    if out["name"] not in outputs:
        raise ValueError(f"{name}: no graph output {out['name']!r}; it has {sorted(outputs)}")
    if list(outputs[out["name"]].shape) != list(out["shape"]):
        raise ValueError(
            f"{name}: output shape {outputs[out['name']].shape}; the config gives {out['shape']}"
        )
    return OnnxModel(name=name, cfg=cfg, session=session, sha256=digest)


def date_input(
    stored: np.ndarray, model_cfg: Mapping[str, Any], data_cfg: Mapping[str, Any]
) -> np.ndarray:
    """Normalized values of the stack bands of one date for a single-date model.

    `stored` is stored reflectance (bands, H, W) in the band order of `data_cfg["bands"]`
    (blue, green, red, nir, swir16, swir22). Returns float32 (bands, H, W) on the same grid:
    (value - mean) / sd, where the value is DN (`units: dn`; DN = reflectance / scale, the
    stored value) or reflectance (`units: reflectance`), clipped at `clip_min`. A pixel with
    nodata in any band is 0 (DN 0, reflectance 0) in every band before the normalization, as
    the models saw nodata in training. The result is finite everywhere.
    """
    inp = model_cfg["input"]
    refl = data_cfg["conventions"]["reflectance"]
    if stored.ndim != 3 or stored.shape[0] != len(data_cfg["bands"]):
        raise ValueError(f"stored must be ({len(data_cfg['bands'])}, H, W), got {stored.shape}")
    values = stored.astype(np.float32)
    if inp["units"] == "reflectance":
        values *= np.float32(refl["scale"])
    elif inp["units"] != "dn":
        raise ValueError(f"date_input is for single-date models, not units {inp['units']!r}")
    if inp.get("clip_min") is not None:
        np.maximum(values, np.float32(inp["clip_min"]), out=values)
    values[:, ~valid_mask(stored, refl)] = 0.0
    mean = np.asarray(model_cfg["mean"], dtype=np.float32)
    sd = np.asarray(model_cfg["sd"], dtype=np.float32)
    slots = model_cfg.get("slots")
    if slots is not None:
        mean, sd = mean[list(slots)], sd[list(slots)]
    return (values - mean[:, None, None]) / sd[:, None, None]


def read_norm_stats(path: Path, n_bands: int) -> dict[str, list[float]]:
    """`mean` and `sd` of stats/norm_stats_v1.json: one value per band, reflectance (unitless)."""
    stats = json.loads(Path(path).read_text())
    mean, sd = [float(v) for v in stats["mean"]], [float(v) for v in stats["sd"]]
    if len(mean) != n_bands or len(sd) != n_bands:
        raise ValueError(f"{path}: mean and sd need {n_bands} values each")
    if not all(math.isfinite(v) for v in mean) or not all(math.isfinite(v) and v > 0 for v in sd):
        raise ValueError(f"{path}: mean must be finite and sd finite and above 0")
    return {"mean": mean, "sd": sd}


def pair_input(
    pre: np.ndarray,
    post: np.ndarray,
    norm_stats: Mapping[str, Sequence[float]],
    data_cfg: Mapping[str, Any],
    train_cfg: Mapping[str, Any],
) -> np.ndarray:
    """The 12-band input of the pair model: float32 (2 x bands, H, W).

    `pre` and `post` are stored reflectance (bands, H, W) on one grid. Each band is
    (reflectance - mean) / sd with `norm_stats` (reflectance, one mean and sd per band, the
    same for both dates). The dates follow `input.order` (pre, then post). A pixel with nodata
    in any band of a date is `input.nodata_after_standardization` in every band of that date.
    """
    in_cfg, refl = train_cfg["input"], data_cfg["conventions"]["reflectance"]
    if list(in_cfg["order"]) != ["pre", "post"]:
        raise ValueError(f"input.order must be [pre, post], got {in_cfg['order']}")
    if pre.shape != post.shape or pre.ndim != 3 or pre.shape[0] != int(in_cfg["bands_per_date"]):
        raise ValueError(
            f"pre and post must share one (bands, H, W) shape: {pre.shape}, {post.shape}"
        )
    mean = np.asarray(norm_stats["mean"], dtype=np.float32)[:, None, None]
    sd = np.asarray(norm_stats["sd"], dtype=np.float32)[:, None, None]
    fill = np.float32(in_cfg["nodata_after_standardization"])
    dates = []
    for stored in (pre, post):
        z = (stored.astype(np.float32) * np.float32(refl["scale"]) - mean) / sd
        z[:, ~valid_mask(stored, refl)] = fill
        dates.append(z)
    return np.concatenate(dates, axis=0)


def burned_probability(logits: np.ndarray, burned_index: int) -> np.ndarray:
    """Softmax probability of the burned class. `logits` is (classes, T, T); returns (T, T)."""
    exp = np.exp(logits - logits.max(axis=0, keepdims=True))
    return (exp[burned_index] / exp.sum(axis=0)).astype(np.float32)


def tile_runner(model: OnnxModel) -> Callable[[np.ndarray], np.ndarray]:
    """`predict_tiles` for `tiling.predict_whole_fire`: one model call per tile.

    The tiles are float32 (N, bands, T, T). For a single-date model the bands go to the
    positions `slots` of the model input (the other positions are 0) and the result is the
    burned probability (N, T, T). For the pair model the result is the logit (N, T, T).
    """
    inp, out = model.cfg["input"], model.cfg["output"]
    channels, slots = int(inp["shape"][1]), model.cfg.get("slots")
    single_date = inp["units"] in SINGLE_DATE_UNITS

    def predict_tiles(tiles: np.ndarray) -> np.ndarray:
        results = []
        for tile in tiles:
            if slots is None:
                x = tile[np.newaxis]
            else:
                x = np.zeros((1, channels, *tile.shape[1:]), dtype=np.float32)
                x[0, list(slots)] = tile
            x = np.ascontiguousarray(x, dtype=np.float32)
            (y,) = model.session.run([out["name"]], {inp["name"]: x})
            if single_date:
                results.append(burned_probability(y[0], int(out["burned_index"])))
            else:
                results.append(y[0, 0].astype(np.float32, copy=False))
        return np.stack(results)

    return predict_tiles


def date_probability(
    model: OnnxModel,
    stored: np.ndarray,
    data_cfg: Mapping[str, Any],
    sel_cfg: Mapping[str, Any],
    whole_fire: tiling.WholeFire = tiling.predict_whole_fire,
) -> np.ndarray:
    """Burned probability of one date from a single-date model: float32 (H, W) on the fire
    grid. `stored` is stored reflectance (bands, H, W); `sel_cfg` is `selection` of the
    training config. Nodata pixels are predicted too (as DN 0); the caller masks them.
    `whole_fire` is the tile rule (default: `tiling.predict_whole_fire`, the rule of the gates;
    the hold-out scoring passes `tiling.whole_fire_rule`)."""
    x = date_input(stored, model.cfg, data_cfg)
    return whole_fire(x, tile_runner(model), sel_cfg)


def new_burn_probability(p_pre: np.ndarray, p_post: np.ndarray) -> np.ndarray:
    """P_post x (1 - P_pre): burned on the post date and not burned on the pre date."""
    return p_post * (1.0 - p_pre)


def predictor(
    model: OnnxModel,
    data_cfg: Mapping[str, Any],
    train_cfg: Mapping[str, Any],
    onnx_cfg: Mapping[str, Any],
    norm_stats: Mapping[str, Sequence[float]] | None = None,
    whole_fire: tiling.WholeFire = tiling.predict_whole_fire,
) -> Predictor:
    """The `Predictor` of one model. The pair model needs `norm_stats` (`read_norm_stats`).
    `whole_fire` is the tile rule (see `date_probability`)."""
    sel_cfg = train_cfg["selection"]
    if model.cfg["input"]["units"] == PAIR_UNITS:
        if norm_stats is None:
            raise ValueError(f"{model.name}: the pair model needs the normalization statistics")
        cut = selection.logit_threshold(train_cfg["threshold"])

        def predict_pair(pre, post, observable, *, roles, memo):  # noqa: ARG001
            x = pair_input(pre, post, norm_stats, data_cfg, train_cfg)
            logit = whole_fire(x, tile_runner(model), sel_cfg)
            info = {"dnbr_aoi_median": float("nan"), "threshold": float(train_cfg["threshold"])}
            return (logit >= cut) & observable, info

        return predict_pair

    threshold = float(onnx_cfg["new_burn"]["threshold"])

    def predict_single(pre, post, observable, *, roles, memo):
        probabilities = []
        for role, stored in zip(roles, (pre, post), strict=True):
            key = (model.name, role)
            if key not in memo:
                memo[key] = date_probability(model, stored, data_cfg, sel_cfg, whole_fire)
            probabilities.append(memo[key])
        p_new = new_burn_probability(*probabilities)
        info = {"dnbr_aoi_median": float("nan"), "threshold": threshold}
        return (p_new >= threshold) & observable, info

    return predict_single


def spectral_predictor(
    method: str, data_cfg: Mapping[str, Any], train_cfg: Mapping[str, Any]
) -> Predictor:
    """The `Predictor` of a spectral baseline (B1 to B3, `baselines.predict`)."""
    if method not in baselines.METHODS:
        raise ValueError(f"unknown method {method!r}; choose from {baselines.METHODS}")

    def predict_spectral(pre, post, observable, *, roles, memo):  # noqa: ARG001
        return baselines.predict(method, pre, post, observable, data_cfg, train_cfg["baselines"])

    return predict_spectral


@dataclass(frozen=True)
class Pair:
    """The rasters of one pre/post pair of a staged stack, all on `grid` (fire UTM, 30 m)."""

    pre: np.ndarray  # stored reflectance (bands, H, W)
    post: np.ndarray
    observable: np.ndarray  # (H, W) bool: both dates hold data
    label: np.ndarray | None  # (H, W) uint8 pair label, or None without label.tif
    grid: Grid
    meta: dict[str, Any]


def load_pair(stack_dir: Path, pair: tuple[str, str], data_cfg: Mapping[str, Any]) -> Pair:
    """Read the two images, the post QA band and the label of one stack folder.

    The label is the pair label: `label.tif`, then 255 where either date is nodata or
    the post date has the water bit. Raises ValueError when the rasters are not on one grid.
    """
    stack_dir = Path(stack_dir)
    refl = data_cfg["conventions"]["reflectance"]
    pre, grid, _, _ = cog.read_raster(stack_dir / f"{pair[0]}.tif")
    post, post_grid, _, _ = cog.read_raster(stack_dir / f"{pair[1]}.tif")
    post_qa, qa_grid, _, _ = cog.read_raster(stack_dir / f"{pair[1]}_qa.tif")
    if not (grid == post_grid == qa_grid):
        raise ValueError(f"{stack_dir}: the rasters are not on one grid")
    meta = json.loads((stack_dir / "meta.json").read_text())
    pre_valid, post_valid = valid_mask(pre, refl), valid_mask(post, refl)
    label = None
    if (stack_dir / "label.tif").is_file():
        raw, label_grid, _, _ = cog.read_raster(stack_dir / "label.tif")
        if label_grid != grid:
            raise ValueError(f"{stack_dir}: label.tif is not on the grid of the images")
        label = pair_label(raw[0], pre_valid, post_valid, post_qa[0], data_cfg)
    return Pair(pre, post, pre_valid & post_valid, label, grid, meta)


def run_fire(
    fire_dir: Path,
    predictors: Mapping[str, Predictor],
    data_cfg: Mapping[str, Any],
    train_cfg: Mapping[str, Any],
    pair: tuple[str, str],
    reference: BaseGeometry | None = None,
    memo: dict[Any, np.ndarray] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Score one staged fire with every predictor. Returns (metric rows, perimeter records).

    The rows have the columns of `baselines.run_fire`; `method` is the key of `predictors`.
    `reference` is the reference perimeter in the fire UTM CRS (EPSG:326zz, metres) or None.
    `memo` lives for one fire; pass the same dict for the canonical and the delay pair.
    """
    memo = {} if memo is None else memo
    data = load_pair(fire_dir, pair, data_cfg)
    meta, grid = data.meta, data.grid
    baseline_class = baselines.pair_baseline_class(meta, pair, data_cfg["s2l2a"])
    acre_m2 = float(data_cfg["conventions"]["acre_m2"])
    rows, perimeters = [], []
    for method, predict in predictors.items():
        mask, info = predict(data.pre, data.post, data.observable, roles=pair, memo=memo)
        row, polygons, _ = evaluate_fire(
            mask, data.observable, data.label, reference, grid, train_cfg, data_cfg["labels"]
        )
        acres = baselines.geodesic_acres(polygons, grid.crs, acre_m2)
        row.update(
            {
                "Event_ID": meta["Event_ID"],
                "method": method,
                "pair": f"{pair[0]},{pair[1]}",
                "tier": meta["tier"],
                "baseline_class": baseline_class,
                "epsg": grid.epsg,
                "pred_acres": acres,
                **info,
            }
        )
        rows.append(row)
        perimeters.append(
            {"Event_ID": meta["Event_ID"], "method": method, "acres": acres, "geometry": polygons}
        )
    return rows, perimeters


def parse_files(values: Sequence[str]) -> dict[str, Path]:
    """`NAME=PATH` arguments of --file as a dict; a value without `=` raises ValueError."""
    out: dict[str, Path] = {}
    for value in values:
        name, sep, path = value.partition("=")
        if not sep or not name or not path:
            raise ValueError(f"--file needs NAME=PATH, got {value!r}")
        out[name] = Path(path)
    return out


def parse_shard(value: str | None) -> tuple[int, int]:
    """`I/N` of --shard as (i, n) with 0 <= i < n; None is (0, 1)."""
    if value is None:
        return 0, 1
    left, sep, right = value.partition("/")
    if not sep or not left.isdigit() or not right.isdigit() or not int(left) < int(right):
        raise ValueError(f"--shard needs I/N with 0 <= I < N, got {value!r}")
    return int(left), int(right)


def build_predictors(
    names: Sequence[str],
    onnx_cfg: Mapping[str, Any],
    data_cfg: Mapping[str, Any],
    train_cfg: Mapping[str, Any],
    *,
    weights: Path | None,
    files: Mapping[str, Path],
    norm_stats_path: Path,
    provider: str = CPU_PROVIDER,
    allow_unpinned: bool = False,
    threads: int | None = None,
    whole_fire: tiling.WholeFire = tiling.predict_whole_fire,
) -> dict[str, Predictor]:
    """Load the named models and return their predictors, in the order of `names`.

    A spectral method of `baselines.METHODS` (B1 to B3) needs no file, so one command scores
    B1 to B3, B6, B7 and our export together. A model file comes from `files[name]` if
    given, else from `model_file` under `weights`. The normalization statistics are read only
    when a pair model is named. `threads` goes to the session of each model (`session_options`).
    `whole_fire` is the tile rule of the ONNX models (see `date_probability`); the spectral
    methods have no tiles.
    """
    predictors: dict[str, Predictor] = {}
    for name in names:
        if name in baselines.METHODS:
            predictors[name] = spectral_predictor(name, data_cfg, train_cfg)
            continue
        entry = model_entry(name, onnx_cfg)
        if name in files:
            path = files[name]
        else:
            path = model_file(name, onnx_cfg, weights_root(weights))
        model = load_model(
            name,
            onnx_cfg,
            path,
            data_cfg,
            train_cfg["selection"],
            provider=provider,
            allow_unpinned=allow_unpinned,
            threads=threads,
        )
        stats = None
        if entry["input"]["units"] == PAIR_UNITS:
            stats = read_norm_stats(norm_stats_path, len(data_cfg["bands"]))
        predictors[name] = predictor(model, data_cfg, train_cfg, onnx_cfg, stats, whole_fire)
    return predictors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score ONNX models on staged fires.")
    parser.add_argument("--root", default=None, help="data root; default: BURNMAP_DATA")
    parser.add_argument("--split", required=True, help="folder under stacks/: train, test or dev")
    parser.add_argument("--models", default=None, help="comma list; default: the B6 and B7 models")
    parser.add_argument("--out", required=True, help="output table, one row per fire and model")
    parser.add_argument("--config", default="configs/data_v1.yaml")
    parser.add_argument("--train-config", default="configs/train_v1.yaml")
    parser.add_argument("--onnx-config", default=ONNX_CONFIG)
    parser.add_argument("--weights", default=None, help=f"weights folder; default: {WEIGHTS_ENV}")
    parser.add_argument(
        "--file", action="append", default=[], metavar="NAME=PATH", help="model file of one model"
    )
    parser.add_argument("--norm-stats", default=None, help=f"default: <root>/{NORM_STATS}")
    parser.add_argument("--event-id", action="append", default=[], help="only these fires")
    parser.add_argument("--shard", default=None, metavar="I/N", help="fire I, I+N, ... of the list")
    parser.add_argument("--perimeters", default=None, help="folder for one GeoPackage per fire")
    parser.add_argument("--provider", default=CPU_PROVIDER, help="ONNX Runtime provider")
    parser.add_argument("--allow-unpinned", action="store_true", help="accept a null sha256")
    add_threads_option(parser)
    args = parser.parse_args(argv)
    threads = threads_from_args(parser, args.threads)

    root = data_root(args.root)
    data_cfg, train_cfg = load_config(args.config).values, load_config(args.train_config).values
    onnx_cfg = load_config(args.onnx_config).values
    if args.split not in baselines.split_choices(data_cfg):
        parser.error(f"--split {args.split!r}: choose from {baselines.split_choices(data_cfg)}")
    if args.models:
        names = [m.strip() for m in args.models.split(",") if m.strip()]
    else:
        names = [name for name, entry in onnx_cfg["models"].items() if entry.get("baseline")]
    try:
        shard, shards = parse_shard(args.shard)
        predictors = build_predictors(
            names,
            onnx_cfg,
            data_cfg,
            train_cfg,
            weights=args.weights,
            files=parse_files(args.file),
            norm_stats_path=Path(args.norm_stats) if args.norm_stats else root / NORM_STATS,
            provider=args.provider,
            allow_unpinned=args.allow_unpinned,
            threads=threads,
        )
    except ValueError as error:
        print(f"FAILED: {error}")
        return 1

    fire_dirs = sorted(p.parent for p in (root / "stacks" / args.split).glob(f"*/{COMPLETE}"))
    wanted = {e.strip() for value in args.event_id for e in value.split(",") if e.strip()}
    if wanted:
        missing = sorted(wanted - {d.name for d in fire_dirs})
        if missing:
            print(f"FAILED: no finished stack in stacks/{args.split} for {missing}")
            return 1
        fire_dirs = [d for d in fire_dirs if d.name in wanted]
    fire_dirs = fire_dirs[shard::shards]
    if not fire_dirs:
        print(f"FAILED: no staged fires with a {COMPLETE} marker in stacks/{args.split}")
        return 1

    # Only rows of the evaluated split are loaded: a run on train never reads a hold-out row.
    frame = baselines.read_references(root / "splits" / "splits_v1.parquet", args.split)
    ids = set(frame["Event_ID"]) if frame is not None else set()
    canonical = tuple(train_cfg["evaluator"]["canonical_pair"])
    delay = tuple(train_cfg["evaluator"]["delay_pair"])

    rows: list[dict[str, Any]] = []
    for fire_dir in fire_dirs:
        meta = json.loads((fire_dir / "meta.json").read_text())
        reference = None
        if meta["Event_ID"] in ids:
            perimeter = frame.loc[frame["Event_ID"] == meta["Event_ID"], "geometry"].iloc[0]
            reference = reproject_geometry(perimeter, str(frame.crs), f"EPSG:{meta['epsg']}")
        memo: dict[Any, np.ndarray] = {}
        fire_rows, perimeters = run_fire(
            fire_dir, predictors, data_cfg, train_cfg, canonical, reference, memo
        )
        # The delay pair (pre_near, post_late) measures sensitivity to the post-fire delay and
        # decides no gate. The pre image is predicted once: `memo` keeps it.
        if all((fire_dir / f"{role}.tif").is_file() for role in delay):
            fire_rows += run_fire(
                fire_dir, predictors, data_cfg, train_cfg, delay, reference, memo
            )[0]
        rows.extend(fire_rows)
        if args.perimeters:
            out_dir = Path(args.perimeters)
            out_dir.mkdir(parents=True, exist_ok=True)
            layer = gpd.GeoDataFrame(perimeters, geometry="geometry", crs=f"EPSG:{meta['epsg']}")
            layer.to_file(out_dir / f"{meta['Event_ID']}_onnx.gpkg", driver="GPKG")
        for row in fire_rows:
            print(
                f"{row['Event_ID']} {row['method']:18s} [{row['pair']}] "
                f"area {row['pred_acres']:10.1f} ac  empty {row['empty']}"
                + (f"  IoU {row['iou']:.3f}" if "iou" in row else "")
                + (f"  ASSD {row['assd_m']:.1f} m" if "assd_m" in row else "")
            )

    table = pd.DataFrame(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out, index=False)
    back = pd.read_parquet(out)
    if list(back.columns) != list(table.columns) or len(back) != len(table):
        raise RuntimeError(f"{out}: read-back columns or row count differ")
    for name in names:
        for pair_name in sorted({r["pair"] for r in rows}):
            chosen = [r for r in rows if r["method"] == name and r["pair"] == pair_name]
            print(f"{name} [{pair_name}]: {json.dumps(summarize(chosen))}")
    if any(onnx_cfg["models"].get(name, {}).get("baseline") for name in names):
        print(CAVEAT)
    print(f"wrote {out} ({len(table)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
