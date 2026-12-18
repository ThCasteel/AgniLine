"""Spectral baselines B1 to B3. No torch.

    uv run python -m burnmap.train.baselines --root "$DATA" --split train \
        --methods dnbr42,rbr35,dnbr_otsu --out "$RUNS/baselines_train.parquet"

`--workers N` scores the fires in N worker processes, one fire per task (default: the CPUs of
the SLURM job, SLURM_CPUS_PER_TASK, else 1). The table has the same rows in the same order with
the same values as with one process.

Split values: `train` holds the development fires and `test` the hold-out fires (ignition year
2022; validation only). `dev` is the stack folder of the two check fires (Pine Gulch,
First Point); it is not a split value. A run on `train` never loads a hold-out row.

NBR = (nir - swir22) / (nir + swir22). dNBR' = 1000 * (NBR_pre - NBR_post) minus its AOI
median, so no reference perimeter is needed. B1: dNBR' >= 42. B2: RBR' = dNBR' / (NBR_pre +
1.001) >= 35. B3: Otsu threshold on dNBR' per AOI. Every method goes through the gate
evaluator. Reflectance is unitless; distances are metres in the fire UTM CRS; areas in acres
are geodesic on WGS 84.
"""

import argparse
import contextlib
import json
import multiprocessing
import os
import sys
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import Geod
from shapely.geometry.base import BaseGeometry

from burnmap.config import data_root, load_config
from burnmap.data.grids import WGS84, reproject_geometry
from burnmap.data.labels import pair_label
from burnmap.imagery import cog
from burnmap.imagery.radiometry import s2_baseline_class, stored_to_reflectance, valid_mask
from burnmap.train.evaluate import evaluate_fire, summarize

METHODS = ("dnbr42", "rbr35", "dnbr_otsu")
DEV_FOLDER = "dev"  # stacks/dev holds the check fires; it is not a value of the split column
CPUS_ENV = "SLURM_CPUS_PER_TASK"
# Thread pools of native libraries. A worker process gets 1 thread of each, unless the user set
# the variable, so that N workers do not each start a pool of the size of the node.
THREAD_VARS = (
    "OMP_NUM_THREADS",
    "OMP_THREAD_LIMIT",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "GDAL_NUM_THREADS",
)


class WorkerDied(RuntimeError):
    """A worker process ended without a result (killed, out of memory, a crash in C code)."""


def slurm_cpus() -> int | None:
    """The CPUs of the SLURM job (SLURM_CPUS_PER_TASK), or None when it is not set.

    A value that is not a whole number raises ValueError.
    """
    value = os.environ.get(CPUS_ENV, "").strip()
    if not value:
        return None
    try:
        return int(value)
    except ValueError:
        raise ValueError(f"{CPUS_ENV}={value!r} is not a whole number") from None


@contextlib.contextmanager
def single_thread_env() -> Iterator[dict[str, str]]:
    """Set each variable of THREAD_VARS that is not set to "1" while the block runs.

    Worker processes started in the block inherit these values. Variables that the user set are
    kept. Yields the variables that were set; they are removed again at the end.
    """
    added = {name: "1" for name in THREAD_VARS if name not in os.environ}
    os.environ.update(added)
    try:
        yield added
    finally:
        for name in added:
            os.environ.pop(name, None)


def map_in_order(task: Callable[[Any], Any], items: Sequence[Any], workers: int) -> Iterator[Any]:
    """task(item) for each item, yielded in the order of `items`.

    With `workers` 1 (or one item) the calls run in this process, one after the other. Else they
    run in a pool of `workers` spawned processes (the same start method on Linux and Windows);
    `task` must be a top-level function. An exception of a task is raised again here with the
    same type and message, and the tasks that have not started are cancelled. A worker that
    dies raises WorkerDied.
    """
    if workers < 1:
        raise ValueError(f"workers must be 1 or more, not {workers}")
    if workers == 1 or len(items) <= 1:
        for item in items:
            yield task(item)
        return
    context = multiprocessing.get_context("spawn")
    with single_thread_env():
        executor = ProcessPoolExecutor(max_workers=min(workers, len(items)), mp_context=context)
        try:
            yield from executor.map(task, items)
        except BrokenProcessPool as error:
            raise WorkerDied(
                "a worker process ended without a result (killed, out of memory, or a crash "
                f"in native code; {error})"
            ) from None
        finally:
            executor.shutdown(wait=True, cancel_futures=True)


def split_choices(data_cfg: dict[str, Any]) -> list[str]:
    """Folders under stacks/ that a run may score: the development splits (`folds.pool`,
    which is `train`), the hold-out split (`splits.holdout_split`, which is `test`) and `dev`."""
    pool = [str(s) for s in data_cfg["folds"]["pool"]]
    return [*pool, str(data_cfg["splits"]["holdout_split"]), DEV_FOLDER]


def nbr(stored: np.ndarray, data_cfg: dict[str, Any]) -> np.ndarray:
    """NBR = (nir - swir22) / (nir + swir22), float32; NaN where nodata or undefined."""
    rho = stored_to_reflectance(stored, data_cfg["conventions"]["reflectance"])
    nir = rho[data_cfg["bands"].index("nir")]
    swir22 = rho[data_cfg["bands"].index("swir22")]
    with np.errstate(invalid="ignore", divide="ignore"):
        index = (nir - swir22) / (nir + swir22)
    index[~np.isfinite(index)] = np.nan
    return index


def dnbr_prime(
    nbr_pre: np.ndarray, nbr_post: np.ndarray, observable: np.ndarray, base_cfg: dict[str, Any]
) -> tuple[np.ndarray, float]:
    """dNBR' = scale * (NBR_pre - NBR_post) minus its median over the observable AOI pixels.

    Returns (dNBR', the median that was subtracted). Pixels that are not observable are NaN.
    """
    dnbr = float(base_cfg["dnbr_scale"]) * (nbr_pre - nbr_post)
    dnbr[~observable] = np.nan
    finite = dnbr[np.isfinite(dnbr)]
    median = float(np.median(finite)) if finite.size else float("nan")
    return dnbr - median, median


def otsu_threshold(values: np.ndarray, bins: int) -> float:
    """Otsu threshold of the finite values: the cut that maximises the between-class variance."""
    values = values[np.isfinite(values)]
    if values.size == 0 or values.min() == values.max():
        return float("nan")
    hist, edges = np.histogram(values, bins=bins)
    centres = (edges[:-1] + edges[1:]) / 2.0
    weight_low = np.cumsum(hist)
    weight_high = values.size - weight_low
    sum_low = np.cumsum(hist * centres)
    total = sum_low[-1]
    ok = (weight_low > 0) & (weight_high > 0)
    mean_low = np.divide(sum_low, weight_low, out=np.zeros(bins), where=ok)
    mean_high = np.divide(total - sum_low, weight_high, out=np.zeros(bins), where=ok)
    between = np.where(ok, weight_low * weight_high * (mean_low - mean_high) ** 2, -1.0)
    return float(edges[int(np.argmax(between)) + 1])


def predict(
    method: str,
    pre: np.ndarray,
    post: np.ndarray,
    observable: np.ndarray,
    data_cfg: dict[str, Any],
    base_cfg: dict[str, Any],
) -> tuple[np.ndarray, dict[str, float]]:
    """Binary burned mask of one baseline, before the evaluator's post-processing."""
    nbr_pre, nbr_post = nbr(pre, data_cfg), nbr(post, data_cfg)
    dnbr, median = dnbr_prime(nbr_pre, nbr_post, observable, base_cfg)
    info = {"dnbr_aoi_median": median}
    with np.errstate(invalid="ignore"):
        if method == "dnbr42":
            threshold = float(base_cfg["dnbr42"]["threshold"])
            mask = dnbr >= threshold
        elif method == "rbr35":
            threshold = float(base_cfg["rbr35"]["threshold"])
            mask = dnbr / (nbr_pre + float(base_cfg["rbr35"]["denominator_offset"])) >= threshold
        elif method == "dnbr_otsu":
            threshold = otsu_threshold(dnbr, int(base_cfg["dnbr_otsu"]["bins"]))
            mask = dnbr >= threshold
        else:
            raise ValueError(f"unknown method {method!r}; choose from {METHODS}")
    info["threshold"] = threshold
    return np.nan_to_num(mask, nan=False).astype(bool) & observable, info


def geodesic_acres(geom: BaseGeometry, crs: str, acre_m2: float) -> float:
    """Geodesic area on WGS 84 in international acres."""
    if geom.is_empty:
        return 0.0
    area, _ = Geod(ellps="WGS84").geometry_area_perimeter(reproject_geometry(geom, crs, WGS84))
    return abs(area) / acre_m2


def pair_baseline_class(
    meta: dict[str, Any], pair: Sequence[str], s2_cfg: dict[str, Any]
) -> str | None:
    """Baseline class of the evaluated pair only, from meta.json.

    The classes ("lt04", "ge04") of the s2_baselines of both roles, sorted and joined with a
    comma, for example "ge04,lt04"; None when the pair has no Sentinel-2 baseline.
    `s2_cfg` is data_cfg["s2l2a"]. OOF held-out rows use the same value.
    """
    baselines = {b for role in pair for b in meta["roles"].get(role, {}).get("s2_baselines", [])}
    classes = sorted({s2_baseline_class(b, s2_cfg) for b in baselines})
    return ",".join(classes) if classes else None


def read_references(path: Path, split: str) -> gpd.GeoDataFrame | None:
    """Rows of one split of the splits table, in its CRS (EPSG:5070); None if the file is missing.

    The row filter on `split` is applied while reading, so rows of another split are never
    loaded: a run on `train` never reads a hold-out fire (split `test`).
    """
    path, split = Path(path), str(split)
    if not path.is_file():
        return None
    frame = gpd.read_parquet(path, filters=[("split", "==", split)])
    if not (frame["split"] == split).all():
        raise ValueError(f"{path}: the row filter let through splits other than {split!r}")
    if frame.crs is None:
        raise ValueError(f"{path}: the splits table has no CRS")
    return frame


def run_fire(
    fire_dir: Path,
    methods: list[str],
    data_cfg: dict[str, Any],
    train_cfg: dict[str, Any],
    pair: tuple[str, str],
    reference: BaseGeometry | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run the baselines on one staged fire. Returns (metric rows, perimeter records)."""
    refl = data_cfg["conventions"]["reflectance"]
    pre, grid, _, _ = cog.read_raster(fire_dir / f"{pair[0]}.tif")
    post, post_grid, _, _ = cog.read_raster(fire_dir / f"{pair[1]}.tif")
    post_qa, qa_grid, _, _ = cog.read_raster(fire_dir / f"{pair[1]}_qa.tif")
    if not (grid == post_grid == qa_grid):
        raise ValueError(f"{fire_dir}: the rasters are not on one grid")
    meta = json.loads((fire_dir / "meta.json").read_text())
    pre_valid, post_valid = valid_mask(pre, refl), valid_mask(post, refl)
    observable = pre_valid & post_valid

    label = None
    if (fire_dir / "label.tif").is_file():
        raw, label_grid, _, _ = cog.read_raster(fire_dir / "label.tif")
        if label_grid != grid:
            raise ValueError(f"{fire_dir}: label.tif is not on the fire grid")
        label = pair_label(raw[0], pre_valid, post_valid, post_qa[0], data_cfg)

    # Baseline class of the evaluated pair only, not of every staged role.
    baseline_class = pair_baseline_class(meta, pair, data_cfg["s2l2a"])
    rows, perimeters = [], []
    for method in methods:
        mask, info = predict(method, pre, post, observable, data_cfg, train_cfg["baselines"])
        row, polygons, _ = evaluate_fire(
            mask, observable, label, reference, grid, train_cfg, data_cfg["labels"]
        )
        acres = geodesic_acres(polygons, grid.crs, float(data_cfg["conventions"]["acre_m2"]))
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


@dataclass(frozen=True)
class FireTask:
    """The arguments of `score_fire` for one fire: small values only; the worker reads the
    rasters itself. `reference` is the reference perimeter in the fire UTM CRS (metres)."""

    fire_dir: str
    methods: tuple[str, ...]
    data_cfg: dict[str, Any]
    train_cfg: dict[str, Any]
    reference: BaseGeometry | None
    perimeters: str | None


def score_fire(task: FireTask) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None]:
    """Scores of one staged fire: (metric rows, perimeter records or None).

    The rows are the canonical pair, then the delay pair where its image exists. The perimeter
    records (canonical pair, fire UTM CRS) are returned only when `task.perimeters` is set; the
    caller writes them, in the order of the fires, so a failed fire stops the writes as in a
    run with one process.
    """
    fire_dir, methods = Path(task.fire_dir), list(task.methods)
    data_cfg, train_cfg, reference = task.data_cfg, task.train_cfg, task.reference
    pair = tuple(train_cfg["evaluator"]["canonical_pair"])
    fire_rows, perimeters = run_fire(fire_dir, methods, data_cfg, train_cfg, pair, reference)
    # Every method is also scored on (pre_near, post_late) where that image exists. This
    # second table measures sensitivity to the post-fire delay and decides no gate.
    delay = tuple(train_cfg["evaluator"]["delay_pair"])
    if all((fire_dir / f"{role}.tif").is_file() for role in delay):
        delay_rows, _ = run_fire(fire_dir, methods, data_cfg, train_cfg, delay, reference)
        fire_rows = fire_rows + delay_rows
    return fire_rows, (perimeters if task.perimeters else None)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run baselines B1 to B3 on staged fires.")
    parser.add_argument("--root", default=None, help="data root; default: BURNMAP_DATA")
    parser.add_argument("--split", required=True, help="folder under stacks/: train, test or dev")
    parser.add_argument("--methods", default=",".join(METHODS))
    parser.add_argument("--out", required=True, help="output table, one row per fire and method")
    parser.add_argument("--config", default="configs/data_v1.yaml")
    parser.add_argument("--train-config", default="configs/train_v1.yaml")
    parser.add_argument("--perimeters", default=None, help="folder for one GeoPackage per fire")
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help=f"worker processes, one fire per task; default: {CPUS_ENV}, else 1",
    )
    args = parser.parse_args(argv)
    workers, source = args.workers, ""
    if workers is None:  # SLURM_CPUS_PER_TASK gives only the default
        try:
            cpus = slurm_cpus()
        except ValueError as error:
            parser.error(f"--workers: {error}")
        workers, source = (1, "") if cpus is None else (cpus, f" (from {CPUS_ENV})")
    if workers < 1:
        parser.error(f"--workers {workers}{source}: give 1 or more")

    root = data_root(args.root)
    data_cfg, train_cfg = load_config(args.config).values, load_config(args.train_config).values
    if args.split not in split_choices(data_cfg):
        parser.error(f"--split {args.split!r}: choose from {split_choices(data_cfg)}")
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    fire_dirs = sorted(p.parent for p in (root / "stacks" / args.split).glob("*/.complete"))
    if not fire_dirs:
        print(f"FAILED: no staged fires with a .complete marker in stacks/{args.split}")
        return 1

    # Only rows of the evaluated split are loaded: a run on train never reads a hold-out row.
    frame = read_references(root / "splits" / "splits_v1.parquet", args.split)
    ids = set(frame["Event_ID"]) if frame is not None else set()

    tasks, metas = [], []
    for fire_dir in fire_dirs:
        meta = json.loads((fire_dir / "meta.json").read_text())
        reference = None
        if frame is not None and meta["Event_ID"] in ids:
            perimeter = frame.loc[frame["Event_ID"] == meta["Event_ID"], "geometry"].iloc[0]
            reference = reproject_geometry(perimeter, str(frame.crs), f"EPSG:{meta['epsg']}")
        tasks.append(
            FireTask(str(fire_dir), tuple(methods), data_cfg, train_cfg, reference, args.perimeters)
        )
        metas.append(meta)

    rows: list[dict[str, Any]] = []
    results = map_in_order(score_fire, tasks, workers)
    for meta in metas:
        try:
            fire_rows, perimeters = next(results)
        except WorkerDied as error:
            print(f"FAILED: {error}. No table was written")
            return 1
        rows.extend(fire_rows)
        if perimeters is not None:
            out_dir = Path(args.perimeters)
            out_dir.mkdir(parents=True, exist_ok=True)
            layer = gpd.GeoDataFrame(perimeters, geometry="geometry", crs=f"EPSG:{meta['epsg']}")
            layer.to_file(out_dir / f"{meta['Event_ID']}_baselines.gpkg", driver="GPKG")
        for row in fire_rows:
            print(
                f"{row['Event_ID']} {row['method']:10s} threshold {row['threshold']:8.2f} "
                f"area {row['pred_acres']:10.1f} ac  empty {row['empty']}"
                + (f"  IoU {row['iou']:.3f}" if "iou" in row else "")
                + (f"  ASSD {row['assd_m']:.1f} m" if "assd_m" in row else "")
            )
    results.close()  # every fire has its result: the pool ends here

    table = pd.DataFrame(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out, index=False)
    for method in methods:
        for pair_name in sorted({r["pair"] for r in rows}):
            chosen = [r for r in rows if r["method"] == method and r["pair"] == pair_name]
            print(f"{method} [{pair_name}]: {json.dumps(summarize(chosen))}")
    print(f"wrote {out} ({len(table)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
