"""Training cache: COG stacks to uncompressed arrays.

    uv run python -m burnmap.train.cache --root "$DATA" --list <Event_IDs.txt> --out <cache>

No torch. The list holds one `Event_ID` per line. Every folder and file name of the inputs
comes from the five configs of `CacheConfigs`, never from code:

- fires: `stacks/<split>/<ID>/` with split in `folds.pool` (data_v1.yaml), and a row in the
  folds table;
- control pairs: `<root>/stacks/<split>/<ID>/` of the fire's split (controls_v1.yaml
  `root`, `roles`);
- no-fire scenes: `<root>/stacks/<dev set>/<ID>/` and the table `<root>/<table>`, read
  with a row filter on `set` (negatives_v1.yaml `root`, `table`, `sets.dev`);
- fuel layers: `<root>/<ID>/<file>` with `<meta>` beside it (fuel_v1.yaml `root`,
  `file`, `meta`).

The hold-out fires and the hold-out no-fire scenes are never read: the folds table holds no
hold-out row, and the no-fire table is read with a row filter on the dev set. A listed ID with
no `.complete` stack is recorded under `skipped`, not cached. A control pair without
`.complete` (rejected, RC1 to RC5) is not read: the fire then has no control pair, and
training draws a null pair in its place.

The development fires are about 88 GB uncompressed, above the 60 GB of a training job. So the
cache is one folder of `.npy` files per event, and every reader uses
`np.load(mmap_mode="r")`. Nothing loads the cache into memory.

Files of one event, all on the event grid (WGS 84 / UTM north, EPSG:326zz, 30 m pixels, north
up; row 0 is the north edge). `event.json` holds the EPSG code and the affine transform. A crop
of these arrays has no transform of its own: crops are model inputs only.

- `<role>.npy`: int16 (6, H, W), reflectance x 10^4, nodata -32768, bands in `bands` order.
- `<role>_qa.npy`: uint8 (H, W), the QA bits of the staged `<role>_qa.tif`.
- `label.npy`: uint8 (H, W): 1 burned, 0 unburned, 255 ignore (the staged `label.tif`).
- `null_label.npy` (fires): uint8 (H, W), 0 everywhere and 255 on the other-burn mask.
  It is the base label of null and swap pairs: the boundary band of the target is not in it.
- `burned_idx.npy` (fires): int32 (N,), flat indices (row * W + column) of the label-1 pixels.
- `boundary_segments.npy` (fires): float32 (S, 4), the segments of the reference perimeter
  (all rings) as (row0, column0, row1, column1) in pixel units; a pixel centre is at +0.5.
  `boundary_cumlen.npy`: float64 (S,), the running length in pixels. Both are for the
  boundary crops (anchor uniform along the arc length).
- `reference.wkb` (fires): the reference perimeter in the fire UTM CRS, metres.
- `pair_<name>_label.npy`, `pair_<name>_observable.npy`: the pair label and
  `valid_mask(pre) & valid_mask(post)` of the canonical pair and, where `post_late` exists, of
  the delay pair, for whole-fire scoring.
- `fuel.npy`: uint8 (H, W), fuel group 0 to K - 1 or 255, where the event has a fuel layer.
  The index entry gives `fuel_version` = {"name", "year", "disturbance_end"} from the
  keys `version`, `version_year` and `disturbance_end` of the fuel `meta.json`: the dataset
  uses an image for the fuel loss only when it is dated after that version (leakage rule).
- Control pair (fires with a finished control pair): `pre_ctrl.npy`, `post_ctrl.npy`
  (int16 (6, H, W)), their `_qa.npy` files and `label_ctrl.npy` (uint8, 0 everywhere and 255
  where another burn can show). They must be made from the current fire stack (control
  `fire_build_utc` = fire `build_utc`), be on the fire grid, in the tier of the fire stack,
  dated before the fire's t0, and the label holds no burned pixel; otherwise the event fails.
  The index entry gives `control` = {"pair": [pre, post], "roles": {role: {day,
  s2_baselines}}, "tier"}, or null.
- `event.json`: the index entry. `.complete` is written last.

A second build keeps a cached event only when nothing it was built from has changed: the
entry's `sources` stamp (`source_stamp`: stack, control pair, fuel layer, the fire perimeter
of the folds table, the other-burn layer and the SHA-256 of the five configs) and every value
that the build job adds to the entry (`scene_group`, `set` and `fold` of a no-fire scene) must
be equal.

For a fire the label is built again from the folds perimeter and the other burns of
`pool/mtbs_all_5070.gpkg` and compared with `label.tif`. A difference means that the stack, the
folds table and the auxiliary layer do not belong together; the event then fails.

`index.json` lists the events, the skipped IDs with the reason, the failed IDs, the config
hashes and the copy of the normalization statistics (`norm_stats_v1.json`).
"""

import argparse
import datetime as dt
import hashlib
import json
import shutil
import sys
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from shapely.geometry.base import BaseGeometry

from burnmap.config import Config, data_root, load_config
from burnmap.data.grids import Grid, geometry_mask, reproject_geometry
from burnmap.data.labels import build_label, pair_label
from burnmap.data.stage import COMPLETE, git_commit, other_burns_utm
from burnmap.data.stage_ctrl import LABEL_FILE as CONTROL_LABEL_FILE
from burnmap.data.stage_ctrl import META as META_FILE
from burnmap.imagery import cog
from burnmap.imagery.radiometry import valid_mask

INDEX_FILE = "index.json"
EVENT_FILE = "event.json"
NORM_FILE = "norm_stats_v1.json"
REFERENCE_FILE = "reference.wkb"
CONTROL_LABEL = Path(CONTROL_LABEL_FILE).stem  # cached name of the control label
STACKS = "stacks"  # the stack folder of every sub-root (fires, controls, no-fire scenes)
FIRE, NEGATIVE = "fire", "negative"
PAIR_KEYS = {"canonical": "canonical_pair", "delay": "delay_pair"}  # name -> evaluator key
# Keys of the fuel meta.json that burnmap.data.fuel writes beside each fuel layer.
FUEL_META_KEYS = ("version", "version_year", "disturbance_end")
INDEX_VERSION = 2  # 2: `sources` stamp with config hashes, `fuel_version`, control checks


@dataclass(frozen=True)
class CacheConfigs:
    """The five configs a cache build reads: data_v1, train_v1, controls_v1, negatives_v1 and
    fuel_v1. Every folder and file name of the inputs comes from them."""

    data: Config
    train: Config
    controls: Config
    negatives: Config
    fuel: Config

    @classmethod
    def load(
        cls,
        data: str | Path,
        train: str | Path,
        controls: str | Path,
        negatives: str | Path,
        fuel: str | Path,
    ) -> "CacheConfigs":
        return cls(*(load_config(p) for p in (data, train, controls, negatives, fuel)))

    def sha256(self) -> dict[str, str]:
        """SHA-256 of each config file, by name."""
        return {
            "data": self.data.sha256,
            "train": self.train.sha256,
            "controls": self.controls.sha256,
            "negatives": self.negatives.sha256,
            "fuel": self.fuel.sha256,
        }

    def control_roles(self) -> list[str]:
        roles = self.controls["roles"]
        return [str(roles["pre"]), str(roles["post"])]


def read_list(path: str | Path) -> list[str]:
    """The `Event_ID`s of a list file: one per line, blank lines dropped, order kept."""
    ids = [line.strip() for line in Path(path).read_text().splitlines() if line.strip()]
    repeated = sorted({i for i in ids if ids.count(i) > 1})
    if repeated:
        raise ValueError(f"{path}: Event_IDs listed more than once: {repeated[:5]}")
    return ids


def save_array(path: Path, array: np.ndarray) -> None:
    """Write one `.npy` file, read it back memory-mapped and check shape, dtype and values."""
    np.save(path, array, allow_pickle=False)
    back = np.load(path, mmap_mode="r")
    try:
        if back.shape != array.shape or back.dtype != array.dtype:
            raise RuntimeError(f"{path}: read-back shape or dtype differs")
        if not np.array_equal(back, array):
            raise RuntimeError(f"{path}: read-back values differ")
    finally:
        del back


def boundary_segments(reference: BaseGeometry, grid: Grid) -> tuple[np.ndarray, np.ndarray]:
    """Segments of every ring of `reference` in pixel units, and their running length.

    `reference` is in the grid CRS (fire UTM, metres). Returns (float32 (S, 4) with
    (row0, column0, row1, column1), float64 (S,) cumulative length in pixels). Row =
    (y1 - y) / res_m and column = (x - x0) / res_m, so pixel (r, c) covers [r, r + 1) x
    [c, c + 1). Segments of zero length are dropped.
    """
    rings = shapely.get_parts(shapely.get_rings(shapely.get_parts(reference)))
    rows = []
    for ring in rings:
        xy = shapely.get_coordinates(ring)
        col = (xy[:, 0] - grid.x0) / grid.res_m
        row = (grid.y1 - xy[:, 1]) / grid.res_m
        rows.append(np.column_stack([row[:-1], col[:-1], row[1:], col[1:]]))
    segments = np.concatenate(rows) if rows else np.zeros((0, 4))
    length = np.hypot(segments[:, 2] - segments[:, 0], segments[:, 3] - segments[:, 1])
    segments, length = segments[length > 0], length[length > 0]
    return segments.astype(np.float32), np.cumsum(length, dtype=np.float64)


def other_burn_mask(
    others: Sequence[BaseGeometry], grid: Grid, labels_cfg: Mapping[str, Any]
) -> np.ndarray:
    """True where one of the other burns, buffered by `other_burn_buffer_m`, covers the pixel
    centre. `others` are in the grid CRS (fire UTM, metres). Shape (H, W)."""
    mask = np.zeros(grid.shape, dtype=bool)
    for other in others:
        mask |= geometry_mask(other.buffer(float(labels_cfg["other_burn_buffer_m"])), grid)
    return mask


def _read_role(
    stack_dir: Path, role: str, grid: Grid | None, data_cfg: Mapping[str, Any]
) -> tuple[np.ndarray, np.ndarray, Grid]:
    """One role of a stack: (stored int16 (6, H, W), QA uint8 (H, W), grid), after checks."""
    refl = data_cfg["conventions"]["reflectance"]
    stored, role_grid, nodata, _ = cog.read_raster(stack_dir / f"{role}.tif")
    qa, qa_grid, _, _ = cog.read_raster(stack_dir / f"{role}_qa.tif")
    grid = role_grid if grid is None else grid
    if role_grid != grid or qa_grid != grid:
        raise ValueError(f"{stack_dir}: {role} is not on the event grid")
    if stored.dtype != np.dtype(refl["dtype"]) or nodata != int(refl["nodata"]):
        raise ValueError(f"{stack_dir}: {role} has dtype {stored.dtype} and nodata {nodata}")
    if stored.shape != (len(data_cfg["bands"]), *grid.shape):
        raise ValueError(f"{stack_dir}: {role} has shape {stored.shape}")
    if qa.dtype != np.uint8 or qa.shape != (1, *grid.shape):
        raise ValueError(f"{stack_dir}: {role}_qa has dtype {qa.dtype} and shape {qa.shape}")
    return stored, qa[0], grid


def _read_fuel(path: Path, grid: Grid, fuel_cfg: Mapping[str, Any]) -> np.ndarray:
    """The fuel-group raster of one event: uint8 (H, W) on `grid`, values 0 to K - 1 or 255."""
    fuel, fuel_grid, nodata, _ = cog.read_raster(path)
    ignore, classes = int(fuel_cfg["ignore_index"]), int(fuel_cfg["classes"])
    if fuel_grid != grid:
        raise ValueError(f"{path}: the fuel raster is not on the event grid")
    if fuel.dtype != np.uint8 or fuel.shape != (1, *grid.shape) or nodata != ignore:
        raise ValueError(f"{path}: dtype {fuel.dtype}, shape {fuel.shape}, nodata {nodata}")
    values = np.unique(fuel)
    bad = values[(values >= classes) & (values != ignore)]
    if bad.size:
        raise ValueError(f"{path}: values {bad.tolist()} are not a fuel group or {ignore}")
    return fuel[0]


def _fuel_version(meta_path: Path | None, event_id: str | None) -> dict[str, Any]:
    """`fuel_version` of an event from the fuel `meta.json` (keys FUEL_META_KEYS)."""
    if meta_path is None or not Path(meta_path).is_file():
        raise ValueError(
            f"{meta_path}: no fuel meta.json beside the fuel layer; its LANDFIRE version decides "
            "which images may train the fuel head"
        )
    meta = json.loads(Path(meta_path).read_text())
    missing = [k for k in FUEL_META_KEYS if meta.get(k) in (None, "")]
    if missing:
        raise ValueError(f"{meta_path}: no {missing}")
    if event_id is not None and meta.get("Event_ID") not in (None, event_id):
        raise ValueError(f"{meta_path}: Event_ID {meta['Event_ID']}, the stack is {event_id}")
    end = _parse_day(meta["disturbance_end"])
    year = int(meta["version_year"])
    if end.year > year:
        raise ValueError(f"{meta_path}: disturbance_end {end} is after the version year {year}")
    return {"name": str(meta["version"]), "year": year, "disturbance_end": end.isoformat()}


def _complete(folder: Path | None) -> bool:
    return folder is not None and (Path(folder) / COMPLETE).is_file()


def _file_stamp(path: Path | None) -> list[int] | None:
    """[size in bytes, modification time in ns] of a file, or None when it does not exist."""
    if path is None or not Path(path).is_file():
        return None
    stat = Path(path).stat()
    return [int(stat.st_size), int(stat.st_mtime_ns)]


def _build_utc(meta_path: Path | None) -> str | None:
    if meta_path is None or not Path(meta_path).is_file():
        return None
    return json.loads(Path(meta_path).read_text()).get("build_utc")


def source_stamp(
    stack_dir: Path,
    *,
    control_dir: Path | None = None,
    fuel_path: Path | None = None,
    fuel_meta_path: Path | None = None,
    perimeter_wkb: bytes | None = None,
    shared: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """What a cached event was built from (the reuse key of a second build).

    The build time of the stack and of the control pair (null when it has no `.complete`); the
    size and modification time of the fuel layer and the build time of its meta.json; the
    SHA-256 of the fire perimeter (WKB, folds table); and `shared`, the values of the whole
    build: the SHA-256 of the five configs and the size and time of the other-burn layer.
    """
    fuel = _file_stamp(fuel_path)
    return {
        "stack": _build_utc(Path(stack_dir) / META_FILE),
        "control": _build_utc(Path(control_dir) / META_FILE) if _complete(control_dir) else None,
        "fuel": fuel,
        "fuel_meta": _build_utc(fuel_meta_path) if fuel is not None else None,
        "perimeter": hashlib.sha256(perimeter_wkb).hexdigest() if perimeter_wkb else None,
        "shared": None if shared is None else json.loads(json.dumps(shared, sort_keys=True)),
    }


def _cache_control(
    control_dir: Path,
    out_dir: Path,
    grid: Grid,
    fire_meta: Mapping[str, Any],
    roles: Sequence[str],
    data_cfg: Mapping[str, Any],
) -> dict[str, Any]:
    """Cache the control pair of a fire and return its index entry.

    `roles` are the (pre, post) control roles of configs/controls_v1.yaml. The pair must be
    made from the current fire stack (its `fire_build_utc` is the fire's `build_utc`: a fire
    staged again has new image days, and an old pair would pass every other check); every
    raster must be on the fire grid; the tier must be the tier of the fire stack; both days
    must be before the fire's t0; `label_ctrl.tif` may hold only unburned and ignore. Raises
    ValueError.
    """
    labels_cfg = data_cfg["labels"]
    meta = json.loads((control_dir / META_FILE).read_text())
    if meta.get("fire_build_utc") != fire_meta.get("build_utc"):
        raise ValueError(
            f"{control_dir}: stale control pair, made from the fire staged at "
            f"{meta.get('fire_build_utc')}; the fire stack is from {fire_meta.get('build_utc')}"
        )
    if meta.get("tier") != fire_meta["tier"]:
        raise ValueError(
            f"{control_dir}: tier {meta.get('tier')!r}, the fire stack has {fire_meta['tier']!r}"
        )
    t0 = _parse_day(fire_meta["t0"])
    days: dict[str, dict[str, Any]] = {}
    for role in roles:
        stored, qa, _ = _read_role(control_dir, role, grid, data_cfg)  # raises off the fire grid
        save_array(out_dir / f"{role}.npy", stored)
        save_array(out_dir / f"{role}_qa.npy", qa)
        del stored
        info = (meta.get("roles") or {}).get(role) or {}
        if "day" not in info:
            raise ValueError(f"{control_dir}: meta.json gives no day for {role}")
        if _parse_day(info["day"]) >= t0:
            raise ValueError(f"{control_dir}: {role} day {info['day']} is not before t0 {t0}")
        days[role] = {
            "day": str(info["day"]),
            "s2_baselines": list(info.get("s2_baselines", [])),
        }
    raw, label_grid, _, _ = cog.read_raster(control_dir / CONTROL_LABEL_FILE)
    if label_grid != grid or raw.dtype != np.uint8 or raw.shape != (1, *grid.shape):
        raise ValueError(f"{control_dir}: {CONTROL_LABEL_FILE} is not uint8 on the fire grid")
    if not np.isin(raw[0], [labels_cfg["unburned"], labels_cfg["ignore"]]).all():
        raise ValueError(f"{control_dir}: {CONTROL_LABEL_FILE} may hold only 0 and 255")
    save_array(out_dir / f"{CONTROL_LABEL}.npy", raw[0])
    return {"pair": [str(r) for r in roles], "roles": days, "tier": meta.get("tier")}


def cache_event(
    stack_dir: Path,
    out_dir: Path,
    data_cfg: Mapping[str, Any],
    train_cfg: Mapping[str, Any],
    *,
    kind: str,
    reference: BaseGeometry | None = None,
    other_burns: Sequence[BaseGeometry] | None = None,
    fuel_path: Path | None = None,
    fuel_meta_path: Path | None = None,
    extra: Mapping[str, Any] | None = None,
    label_check: bool = True,
    control_dir: Path | None = None,
    control_roles: Sequence[str] | None = None,
    perimeter_wkb: bytes | None = None,
    shared: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Write the cache folder of one event and return its index entry.

    `stack_dir` is a staged stack with `.complete`. `kind` is "fire" or "negative". A
    fire needs `reference` (the perimeter) and `other_burns`, both in the fire UTM CRS
    (EPSG:326zz, metres). `fuel_path` is the fuel raster on the event grid and
    `fuel_meta_path` its meta.json; a fuel raster without a readable LANDFIRE version fails
    the event. `extra` is added to the entry (for a no-fire scene: `scene_group`, `set`,
    `fold`). With `label_check`, the label of a fire is built again from the geometries and
    must equal `label.tif`. `control_dir` is the control-pair folder of a fire and
    `control_roles` its (pre, post) roles; a folder without `.complete` is ignored.
    `perimeter_wkb` (the perimeter as read from the folds table) and `shared` (config hashes
    and the other-burn layer stamp) enter the `sources` stamp. Every array is read back after
    the write.
    """
    stack_dir, out_dir = Path(stack_dir), Path(out_dir)
    if kind not in (FIRE, NEGATIVE):
        raise ValueError(f"kind must be {FIRE!r} or {NEGATIVE!r}, got {kind!r}")
    if not (stack_dir / COMPLETE).is_file():
        raise ValueError(f"{stack_dir}: no {COMPLETE} marker")
    labels_cfg, refl = data_cfg["labels"], data_cfg["conventions"]["reflectance"]
    burned, unburned, ignore = labels_cfg["burned"], labels_cfg["unburned"], labels_cfg["ignore"]
    meta = json.loads((stack_dir / META_FILE).read_text())
    roles = [r for r in data_cfg["roles"] if (stack_dir / f"{r}.tif").is_file()]
    required = [r for r, spec in data_cfg["roles"].items() if spec["required"]]
    if any(r not in roles for r in required):
        raise ValueError(f"{stack_dir}: a required role of {required} has no raster")
    stamp = source_stamp(
        stack_dir,
        control_dir=control_dir if kind == FIRE else None,
        fuel_path=fuel_path,
        fuel_meta_path=fuel_meta_path,
        perimeter_wkb=perimeter_wkb,
        shared=shared,
    )

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    grid: Grid | None = None
    valid: dict[str, np.ndarray] = {}
    qa_of: dict[str, np.ndarray] = {}
    for role in roles:
        stored, qa, grid = _read_role(stack_dir, role, grid, data_cfg)
        save_array(out_dir / f"{role}.npy", stored)
        save_array(out_dir / f"{role}_qa.npy", qa)
        valid[role], qa_of[role] = valid_mask(stored, refl), qa
        del stored
    assert grid is not None
    if grid.epsg != int(meta["epsg"]) or list(grid.shape) != [int(v) for v in meta["shape"]]:
        raise ValueError(f"{stack_dir}: the rasters do not match meta.json (EPSG or shape)")

    raw, label_grid, _, _ = cog.read_raster(stack_dir / "label.tif")
    label = raw[0]
    if label_grid != grid or label.dtype != np.uint8:
        raise ValueError(f"{stack_dir}: label.tif is not uint8 on the event grid")
    if not np.isin(label, [burned, unburned, ignore]).all():
        raise ValueError(f"{stack_dir}: label.tif has a value outside the label classes")
    save_array(out_dir / "label.npy", label)

    entry: dict[str, Any] = {
        "kind": kind,
        "epsg": int(grid.epsg),
        "affine": [grid.res_m, 0.0, grid.x0, 0.0, -grid.res_m, grid.y1],
        "shape": [int(grid.height), int(grid.width)],
        "tier": meta["tier"],
        "t0": meta.get("t0"),
        "t1": meta.get("t1"),
        "roles": {
            r: {
                "day": meta["roles"][r]["day"],
                "s2_baselines": list(meta["roles"][r].get("s2_baselines", [])),
            }
            for r in roles
        },
        "burned_px": int((label == burned).sum()),
        "source_build_utc": meta.get("build_utc"),
        "sources": stamp,
        "control": None,
    }

    if kind == FIRE:
        if reference is None or reference.is_empty or other_burns is None:
            raise ValueError(f"{stack_dir}: a fire needs its reference perimeter and other burns")
        if not shapely.box(*grid.bounds).intersects(reference):
            raise ValueError(f"{stack_dir}: the reference is not in the fire UTM CRS ({grid.crs})")
        if label_check:
            rebuilt = build_label(reference, list(other_burns), grid, dict(labels_cfg)).label
            differ = int((rebuilt != label).sum())
            if differ:
                raise ValueError(
                    f"{stack_dir}: label.tif differs in {differ} px from the label built from "
                    "the folds perimeter and the other burns; the stack does not match them"
                )
        null_label = np.where(other_burn_mask(other_burns, grid, labels_cfg), ignore, unburned)
        save_array(out_dir / "null_label.npy", null_label.astype(np.uint8))
        save_array(out_dir / "burned_idx.npy", np.flatnonzero(label == burned).astype(np.int32))
        segments, cumlen = boundary_segments(reference, grid)
        save_array(out_dir / "boundary_segments.npy", segments)
        save_array(out_dir / "boundary_cumlen.npy", cumlen)
        (out_dir / REFERENCE_FILE).write_bytes(shapely.to_wkb(reference))
        if not shapely.from_wkb((out_dir / REFERENCE_FILE).read_bytes()).equals(reference):
            raise RuntimeError(f"{out_dir / REFERENCE_FILE}: read-back geometry differs")
        entry["boundary_len_px"] = float(cumlen[-1]) if cumlen.size else 0.0
        entry["other_burns"] = len(other_burns)
        entry["label_check"] = bool(label_check)
        if _complete(control_dir):
            if control_roles is None or len(control_roles) != 2:
                raise ValueError(f"{control_dir}: the control roles (pre, post) are not given")
            entry["control"] = _cache_control(
                Path(control_dir), out_dir, grid, meta, list(control_roles), data_cfg
            )
    elif (label != unburned).any():
        raise ValueError(f"{stack_dir}: the label of a no-fire scene must be {unburned} everywhere")

    pairs = []
    for name, key in PAIR_KEYS.items():
        pre, post = train_cfg["evaluator"][key]
        if pre in roles and post in roles:
            pair = pair_label(label, valid[pre], valid[post], qa_of[post], dict(data_cfg))
            save_array(out_dir / f"pair_{name}_label.npy", pair)
            save_array(out_dir / f"pair_{name}_observable.npy", valid[pre] & valid[post])
            pairs.append(name)
    entry["pairs"] = pairs

    entry["fuel"] = fuel_path is not None and Path(fuel_path).is_file()
    entry["fuel_version"] = None
    if entry["fuel"]:
        entry["fuel_version"] = _fuel_version(fuel_meta_path, meta.get("Event_ID"))
        fuel = _read_fuel(Path(fuel_path), grid, train_cfg["aux"]["fuel"])
        save_array(out_dir / "fuel.npy", fuel)
    entry.update(extra or {})

    (out_dir / EVENT_FILE).write_text(json.dumps(entry, indent=2, sort_keys=True) + "\n")
    (out_dir / COMPLETE).write_text(dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ") + "\n")
    return entry


def check_norm_stats(stats: Mapping[str, Any], bands: int) -> dict[str, list[float]]:
    """The `mean` and `sd` of a statistics file: `bands` finite values each, in reflectance.

    Raises ValueError when a value is missing, an SD is not positive, or a value looks like
    DN (1 or more), because the model input is standardized in reflectance.
    """
    out = {}
    for key in ("mean", "sd"):
        values = np.asarray(stats.get(key, []), dtype=np.float64)
        if values.shape != (bands,) or not np.isfinite(values).all():
            raise ValueError(f"norm stats: `{key}` needs {bands} finite values, got {values}")
        out[key] = [float(v) for v in values]
    if min(out["sd"]) <= 0 or max(out["sd"]) >= 1 or max(abs(v) for v in out["mean"]) >= 1:
        raise ValueError("norm stats: mean and sd must be reflectance (below 1) with sd > 0")
    return out


class Cache:
    """Read access to a cache folder. Arrays come back memory-mapped and read-only.

    The object holds only the index, so it is cheap to copy into data-loader workers. Every
    `load` opens the file again, so no file handle stays open between crops.
    """

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        path = self.root / INDEX_FILE
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing; build the cache with burnmap.train.cache")
        raw = path.read_bytes()
        self.index = json.loads(raw)
        self.index_sha256 = hashlib.sha256(raw).hexdigest()
        if self.index.get("version") != INDEX_VERSION:
            raise ValueError(
                f"{path}: index version {self.index.get('version')}, this code reads version "
                f"{INDEX_VERSION}; build the cache again"
            )
        self.events: dict[str, dict[str, Any]] = self.index["events"]
        self.skipped: dict[str, str] = self.index.get("skipped", {})

    def ids(self, kind: str) -> list[str]:
        """Sorted `Event_ID`s of one kind ("fire" or "negative")."""
        return sorted(i for i, entry in self.events.items() if entry["kind"] == kind)

    def entry(self, event_id: str) -> dict[str, Any]:
        return self.events[event_id]

    def has(self, event_id: str, name: str) -> bool:
        return (self.root / event_id / f"{name}.npy").is_file()

    def load(self, event_id: str, name: str) -> np.ndarray:
        """One array of an event, memory-mapped (`np.load(mmap_mode="r")`)."""
        return np.load(self.root / event_id / f"{name}.npy", mmap_mode="r")

    def grid(self, event_id: str) -> Grid:
        """The event grid (EPSG:326zz, metres) from the index entry."""
        entry = self.events[event_id]
        res_m, _, x0, _, _, y1 = entry["affine"]
        height, width = entry["shape"]
        return Grid(int(entry["epsg"]), float(x0), float(y1), int(width), int(height), float(res_m))

    def reference(self, event_id: str) -> BaseGeometry:
        """The reference perimeter of a fire in its UTM CRS (EPSG:326zz, metres)."""
        return shapely.from_wkb((self.root / event_id / REFERENCE_FILE).read_bytes())

    def norm_stats(self, bands: int) -> tuple[dict[str, list[float]], str]:
        """(`mean` and `sd` of the copied statistics file, SHA-256 of that file)."""
        path = self.root / NORM_FILE
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing; build the cache after normstats")
        raw = path.read_bytes()
        return check_norm_stats(json.loads(raw), bands), hashlib.sha256(raw).hexdigest()


def _parse_day(value: Any) -> dt.date:
    return dt.date.fromisoformat(str(value)[:10])


def reusable(entry: Mapping[str, Any], job: Mapping[str, Any], stamp: Mapping[str, Any]) -> bool:
    """True when a cached event entry was built from the same inputs as `job`: the same
    kind, the same `sources` stamp, and every value that the job adds (`extra`) equal."""
    extra = job.get("extra") or {}
    return (
        entry.get("kind") == job["kind"]
        and entry.get("sources") == stamp
        and all(entry.get(key) == value for key, value in extra.items())
    )


def _job(job: dict[str, Any]) -> tuple[str, dict[str, Any] | None, str | None]:
    """Cache one event in a worker process. Returns (Event_ID, entry or None, error or None)."""
    event_id = job["event_id"]
    try:
        data_cfg, train_cfg = job["data_cfg"], job["train_cfg"]
        stack_dir, out_dir = Path(job["stack_dir"]), Path(job["out_dir"])
        control_dir = Path(job["control_dir"]) if job.get("control_dir") else None
        fuel_path, fuel_meta_path = Path(job["fuel_path"]), Path(job["fuel_meta_path"])
        perimeter_wkb = job.get("perimeter_wkb")
        stamp = source_stamp(
            stack_dir,
            control_dir=control_dir if job["kind"] == FIRE else None,
            fuel_path=fuel_path,
            fuel_meta_path=fuel_meta_path,
            perimeter_wkb=perimeter_wkb,
            shared=job["shared"],
        )
        done = out_dir / EVENT_FILE
        if not job["overwrite"] and (out_dir / COMPLETE).is_file() and done.is_file():
            entry = json.loads(done.read_text())
            if reusable(entry, job, stamp):
                return event_id, entry, None
        reference, others = None, None
        if job["kind"] == FIRE:
            meta = json.loads((stack_dir / META_FILE).read_text())
            _, grid, _, _ = cog.read_raster(stack_dir / "label.tif")
            reference = reproject_geometry(
                shapely.from_wkb(perimeter_wkb), job["vector_crs"], grid.crs
            )
            fire = {
                "event_id": event_id,
                "grid": grid,
                "t0": _parse_day(meta["t0"]),
                "t1": _parse_day(meta["t1"]),
            }
            others = other_burns_utm(Path(job["root"]), data_cfg, fire)
        entry = cache_event(
            stack_dir,
            out_dir,
            data_cfg,
            train_cfg,
            kind=job["kind"],
            reference=reference,
            other_burns=others,
            fuel_path=fuel_path,
            fuel_meta_path=fuel_meta_path,
            extra=job["extra"],
            label_check=job["label_check"],
            control_dir=control_dir,
            control_roles=job.get("control_roles"),
            perimeter_wkb=perimeter_wkb,
            shared=job["shared"],
        )
        return event_id, entry, None
    except Exception as error:  # noqa: BLE001 - one bad event must not stop the others
        return event_id, None, f"{type(error).__name__}: {error}"


def shared_stamp(root: Path, configs: CacheConfigs) -> dict[str, Any]:
    """The part of every event's stamp that the whole build shares: the SHA-256 of the five
    configs and the size and time of the other-burn layer (data_v1.yaml sources)."""
    other_burns = Path(root) / str(configs.data["sources"]["mtbs_all_5070"])
    return {"configs": configs.sha256(), "other_burns": _file_stamp(other_burns)}


def plan_jobs(
    root: Path,
    out: Path,
    ids: Sequence[str],
    configs: CacheConfigs,
    folds_path: Path,
    *,
    overwrite: bool = False,
    label_check: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """One job per listed event that has a stack, and the skipped IDs with the reason.

    Fires: `root/stacks/<split>/<ID>/.complete` with split in `folds.pool`, and a row in the
    folds table (GeoParquet, `conventions.vector_crs`). Only the listed rows are read. The
    control pair of a fire is `root/<controls root>/stacks/<split>/<ID>/`. No-fire scenes:
    `root/<negatives root>/stacks/<dev set>/<ID>/.complete` and a dev-set row in the no-fire
    table, read with a row filter on `set`. Fuel: `root/<fuel root>/<ID>/<file>` and `<meta>`.
    The folder and file names come from `configs` (see the module docstring).
    """
    data_cfg, neg_cfg, fuel_cfg = configs.data.values, configs.negatives, configs.fuel
    pool = [str(s) for s in data_cfg["folds"]["pool"]]
    vector_crs = data_cfg["conventions"]["vector_crs"]
    neg_root, neg_dev = str(neg_cfg["root"]), str(neg_cfg["sets"]["dev"])
    neg_table = root / neg_root / str(neg_cfg["table"])
    control_root = str(configs.controls["root"])
    fuel_root, fuel_file, fuel_meta = (str(fuel_cfg[k]) for k in ("root", "file", "meta"))
    shared = shared_stamp(root, configs)
    ids = [str(i) for i in ids]
    perimeters: dict[str, bytes] = {}
    if folds_path.is_file() and ids:
        folds = gpd.read_parquet(
            folds_path, columns=["Event_ID", "split", "geometry"], filters=[("Event_ID", "in", ids)]
        )
        if folds.crs is None or folds.crs.to_string() != vector_crs:
            raise ValueError(f"{folds_path}: CRS {folds.crs}, expected {vector_crs}")
        outside = sorted(set(folds["split"].astype(str)) - set(pool))
        if outside:
            raise ValueError(f"{folds_path}: rows with split {outside} outside {pool}")
        pairs = zip(folds["Event_ID"], folds.geometry, strict=True)
        perimeters = {str(e): shapely.to_wkb(g) for e, g in pairs}
    scenes: dict[str, dict[str, Any]] = {}
    if neg_table.is_file():
        table = pd.read_parquet(
            neg_table,
            columns=["Event_ID", "scene_group", "set", "fold"],
            filters=[("set", "==", neg_dev)],
        )
        if not (table["set"] == neg_dev).all():
            raise ValueError(f"{neg_table}: the row filter let through another set")
        scenes = {
            str(r.Event_ID): {
                "scene_group": str(r.scene_group),
                "set": neg_dev,
                "fold": int(r.fold),
            }
            for r in table.itertuples(index=False)
        }

    jobs, skipped = [], {}
    for event_id in sorted(ids):
        fire_dirs = [root / STACKS / split / event_id for split in pool]
        fire_dir = next((d for d in fire_dirs if (d / COMPLETE).is_file()), None)
        neg_dir = root / neg_root / STACKS / neg_dev / event_id
        job = {
            "event_id": event_id,
            "root": str(root),
            "out_dir": str(out / event_id),
            "data_cfg": dict(data_cfg),
            "train_cfg": dict(configs.train.values),
            "vector_crs": vector_crs,
            "fuel_path": str(root / fuel_root / event_id / fuel_file),
            "fuel_meta_path": str(root / fuel_root / event_id / fuel_meta),
            "overwrite": overwrite,
            "label_check": label_check,
            "extra": None,
            "shared": shared,
        }
        if fire_dir is not None and event_id in perimeters:
            control = root / control_root / STACKS / fire_dir.parent.name / event_id
            job |= {
                "kind": FIRE,
                "stack_dir": str(fire_dir),
                "perimeter_wkb": perimeters[event_id],
                "control_dir": str(control),
                "control_roles": configs.control_roles(),
            }
        elif fire_dir is not None:
            skipped[event_id] = f"a stack in {STACKS}/{pool}, but no row in {folds_path.name}"
            continue
        elif (neg_dir / COMPLETE).is_file() and event_id in scenes:
            job |= {"kind": NEGATIVE, "stack_dir": str(neg_dir), "extra": scenes[event_id]}
        elif (neg_dir / COMPLETE).is_file():
            skipped[event_id] = f"a stack in {neg_dir.parent}, but no row in {neg_table.name}"
            continue
        else:
            skipped[event_id] = (
                f"no {COMPLETE} stack in {STACKS}/{pool} or {neg_root}/{STACKS}/{neg_dev}"
            )
            continue
        jobs.append(job)
    return jobs, skipped


def build_cache(
    root: Path,
    out: Path,
    ids: Sequence[str],
    configs: CacheConfigs,
    folds_path: Path,
    norm_stats_path: Path,
    *,
    workers: int = 1,
    overwrite: bool = False,
    label_check: bool = True,
) -> dict[str, Any]:
    """Build the cache for the listed events and write `index.json`. Returns the index.

    Events that are already cached from the same inputs (`reusable`) are kept, unless
    `overwrite`. The index is read back.
    """
    out.mkdir(parents=True, exist_ok=True)
    bands = int(configs.train["input"]["bands_per_date"])
    check_norm_stats(json.loads(norm_stats_path.read_bytes()), bands)

    jobs, skipped = plan_jobs(
        root, out, ids, configs, folds_path, overwrite=overwrite, label_check=label_check
    )
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            results = list(executor.map(_job, jobs, chunksize=1))
    else:
        results = [_job(job) for job in jobs]
    events = {i: entry for i, entry, _ in results if entry is not None}
    failed = {i: error for i, _, error in results if error is not None}
    return write_index(out, events, skipped, failed, configs.sha256(), norm_stats_path)


def write_index(
    out: Path,
    events: Mapping[str, Any],
    skipped: Mapping[str, str],
    failed: Mapping[str, str],
    config_sha256: Mapping[str, str],
    norm_stats_path: Path,
) -> dict[str, Any]:
    """Copy the statistics file into `out`, write `out/index.json`, read it back.

    `config_sha256` maps each config name (data, train, controls, negatives, fuel) to the
    SHA-256 of its file.
    """
    raw = Path(norm_stats_path).read_bytes()
    if Path(norm_stats_path).resolve() != (Path(out) / NORM_FILE).resolve():
        (Path(out) / NORM_FILE).write_bytes(raw)
    index = {
        "version": INDEX_VERSION,
        "built_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": git_commit(),
        "config_sha256": dict(sorted(config_sha256.items())),
        "norm_stats": {"file": NORM_FILE, "sha256": hashlib.sha256(raw).hexdigest()},
        "events": dict(sorted(events.items())),
        "skipped": dict(sorted(skipped.items())),
        "failed": dict(sorted(failed.items())),
    }
    path = Path(out) / INDEX_FILE
    path.write_text(json.dumps(index, indent=2, sort_keys=True) + "\n")
    if json.loads(path.read_text()) != index:
        raise RuntimeError(f"{path}: read-back content differs")
    return index


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Convert staged stacks to the training cache.")
    parser.add_argument("--root", default=None, help="data root; default: BURNMAP_DATA")
    parser.add_argument("--list", required=True, help="text file, one Event_ID per line")
    parser.add_argument("--out", required=True, help="cache folder (node-local disk)")
    parser.add_argument("--config", default="configs/data_v1.yaml")
    parser.add_argument("--train-config", default="configs/train_v1.yaml")
    parser.add_argument("--controls-config", default="configs/controls_v1.yaml")
    parser.add_argument("--negatives-config", default="configs/negatives_v1.yaml")
    parser.add_argument("--fuel-config", default="configs/fuel_v1.yaml")
    parser.add_argument("--folds", default=None, help="default: <root>/splits/folds_v1.parquet")
    parser.add_argument(
        "--norm-stats", default=None, help="default: <root>/stats/norm_stats_v1.json"
    )
    parser.add_argument("--workers", type=int, default=1, help="worker processes")
    parser.add_argument("--overwrite", action="store_true", help="build cached events again")
    parser.add_argument(
        "--skip-label-check",
        action="store_true",
        help="do not compare label.tif with the label built from the geometries",
    )
    args = parser.parse_args(argv)

    root = data_root(args.root)
    configs = CacheConfigs.load(
        args.config,
        args.train_config,
        args.controls_config,
        args.negatives_config,
        args.fuel_config,
    )
    folds = Path(args.folds) if args.folds else root / "splits" / "folds_v1.parquet"
    stats = Path(args.norm_stats) if args.norm_stats else root / "stats" / NORM_FILE
    if not stats.is_file():
        print(f"FAILED: {stats} is missing; run burnmap.data.normstats first")
        return 1
    index = build_cache(
        root,
        Path(args.out),
        read_list(args.list),
        configs,
        folds,
        stats,
        workers=int(args.workers),
        overwrite=args.overwrite,
        label_check=not args.skip_label_check,
    )
    events = index["events"]
    fires = sum(e["kind"] == FIRE for e in events.values())
    fuel = sum(bool(e["fuel"]) for e in events.values())
    controls = sum(e.get("control") is not None for e in events.values())
    print(
        f"cached {len(events)} events ({fires} fires, {controls} of them with a control pair, "
        f"{len(events) - fires} no-fire scenes, {fuel} with a fuel layer) in {args.out}"
    )
    for event_id, reason in index["skipped"].items():
        print(f"skipped {event_id}: {reason}")
    for event_id, error in index["failed"].items():
        print(f"FAILED {event_id}: {error}")
    if index["failed"] or not events:
        print("FAILED: an event failed, or no event was cached")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
