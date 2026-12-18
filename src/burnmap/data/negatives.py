"""No-fire scenes: checks, hold-out, folds and the scene table.

    uv run python -m burnmap.data.negatives --root "$DATA" --config configs/negatives_v1.yaml
    uv run python -m burnmap.data.negatives --root "$DATA" --config configs/negatives_v1.yaml \
        --verify

A no-fire scene adds no model class: every pixel of its label is unburned. The scene groups of
`configs/negatives_v1.yaml` give variety only. The scenes live in their own sub-root
`$DATA/<root>/` (`root` of the config, "negatives") with the fire layout, so the fire tools
(`merge_qa`, `verify --stage stacks --all`) never read them.

Inputs: the catalogue (`catalogue`, one candidate per row: id, scene_group, lon, lat, t0, t1,
note), the fire data config (`data_config`, or `--data-config`), the fire grids, splits and folds
tables, `pool/mtbs_all_5070.gpkg`, the CONUS ecoregions and the FIRMS yearly files under the data
root, and, over the network, MODIS MCD64A1 on Planetary Computer.

Geometry. A scene has one WGS 84 / UTM north CRS (EPSG:326zz), the zone from the centre
longitude. The pseudo-perimeter is a square of `core_side_m` metres at the centre in that CRS.
The grid is the fire grid rule (`grids.grid_for_geometry` with `grid.res_m` and
`grid.aoi_buffer_m` of the data config), so the AOI is about 20 km wide. Distances are metres in
the scene UTM CRS, or geodesic on WGS 84 (`pyproj.Geod`); never in EPSG:4326.

CONUS. A scene is in CONUS (table column `conus`) when its centre is inside the EPA Level III
ecoregions. Region rule: only the groups of `outside_conus_groups` may have scenes outside
CONUS (places where fire is plainly not possible); a catalogue row of another group whose
centre is outside CONUS is a catalogue fault, and the build stops. The checks use area shares
of the whole AOI (`aoi_shares`, in the scene UTM CRS): the share inside the United States (GACC
polygons) for `firms_us`, the share inside CONUS for N03.

Checks (log columns `n01` to `n04`; a candidate passes when all four are "ok"):

- N04: centre or an AOI corner outside `limits` (latitude, antimeridian margin), or an EPSG
  outside `utm_epsg_range`.
- N02: the AOI is closer than `checks.n02.min_distance_m` to the AOI of a fire in the fire grids
  table (every fire, and the two check fires). With `inherit_fold_near_dev`, a scene near
  fires of the folds pool (`folds.pool` of the data config, split `train`) only is kept: it is
  `neg_dev` and takes the fold of the nearest fire from `splits/folds_v1.parquet`. It is rejected
  when the near fires are in two folds, or when there is no folds table.
- N03 (an AOI that meets CONUS): an MTBS burn (`labels.select_other_burns`) that intersects the
  AOI with ignition in [t0 - `window_before_d`, t1 + `window_after_d`]; `n03_note` says when
  MTBS checks only part of the AOI.
- N01: a fire detection or a mapped burn in the AOI and in [t0 - `window_before_d`, t1 +
  `window_after_d`], by every source of `checks.n01.sources`: `firms_us` (the VIIRS yearly files
  of the United States on disk; it covers a scene when at least
  `checks.n01.mcd64a1.min_aoi_pixel_frac` of its AOI is inside the United States, the GACC
  polygons of `sources.gacc`, Alaska included, and its window lies in years with a file) and
  `mcd64a1` (MODIS burned area, monthly, 463 m; it covers a scene when every month of the
  window has data over the AOI; the collection on Planetary Computer is complete for 2017-2022
  and has no tile north of 70 N). A scene with a detection (FIRMS `type` 0, any confidence) or a
  burned pixel is rejected. A scene that no source covers is rejected with that reason. So a
  scene inside the United States may pass on FIRMS alone (MCD64A1 still rejects it for a burn
  in a month it maps), and any other scene needs MCD64A1 for every month. The log column
  `n01_covered_by` and the table column `n01_sources` name the sources that covered each scene.

Assignment. Every candidate that passes N01 to N04 is
accepted, up to `candidate_factor` x the target of its group (`per_group`,
`per_group_overrides`), in a seeded order that first takes CONUS scenes up to `conus_min_frac`
of that cap. The target is a minimum to report, not a cap: a group under its target is a
shortfall (the table is written only with `--allow-short`). Units join accepted scenes whose
AOIs are closer than `assignment.unit_distance_m`; a unit can hold scenes of several groups.
Per group, units are held out (`neg_test`) until round(`holdout_frac` x its scenes) is reached,
and a unit is held out only when no group of the unit goes above ceil(`holdout_frac` x its
scenes). The other units get folds 0 to k - 1: each scene counts against its own group, and
each unit goes to the fold that keeps the worst group load smallest. A unit with an inherited
fold is never held out. The log and `--verify` report the `neg_test` share and the fold counts
of each group.

Outputs under `$DATA/<root>/`: the table (GeoParquet, EPSG:4326 with an `epsg` column),
`grids/grids_v1.parquet` (the columns of the fire grids table), the log CSV (every candidate
with each check result, and the source files with their SHA-256), and `lists/stage_neg_v1.txt`.
Each file is read back and checked. With `--verify`, the outputs and the staged stacks are
checked; the command exits 1 on any problem.
"""

import argparse
import datetime as dt
import functools
import hashlib
import math
import re
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import shapely
from pyproj import Geod, Transformer
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from shapely.geometry.base import BaseGeometry

from burnmap.config import Config, data_root, load_config
from burnmap.data import folds as folds_module
from burnmap.data import pool as pool_module
from burnmap.data.event_dates import firms_files
from burnmap.data.grids import WGS84, Grid, aoi_footprint, grid_for_geometry, utm_epsg
from burnmap.data.labels import select_other_burns

REPO = Path(__file__).resolve().parents[3]
CATALOGUE_COLUMNS = ["id", "scene_group", "lon", "lat", "t0", "t1", "note"]
ID_PATTERN = re.compile(r"^NEG_(?P<group>[a-z_]+)_(?P<n>\d{3})$")
GRID_COLUMNS = ["Event_ID", "aoi_src", "epsg", "x0", "y1", "height", "width", "res_m"]
AOI_SRC = "square"  # `aoi_src` of a no-fire grid: the AOI is the buffered pseudo-perimeter
TABLE_COLUMNS = [
    "Event_ID",
    "scene_group",
    "kind",
    "set",
    "fold",
    "unit",
    "epsg",
    "t0",
    "t1",
    "lon",
    "lat",
    "conus",
    "inherited_fold",
    "n01_sources",
    "geometry",
]
LOG_COLUMNS = [
    "kind",
    "id",
    "scene_group",
    "lon",
    "lat",
    "t0",
    "t1",
    "epsg",
    "conus",
    "n04",
    "n02",
    "n02_min_m",
    "n02_nearest",
    "n02_nearest_split",
    "n02_fold",
    "n03",
    "n03_ids",
    "n01",
    "n01_covered_by",
    "decision",
    "reason",
    "set",
    "fold",
    "unit",
    "file",
    "sha256",
]
OK = "ok"
REJECT = "reject"
INHERIT = "inherit"  # N02: kept near development (`train`) fires, with their fold
NOT_RUN = "not_run"
NOT_APPLICABLE = "not_applicable"
ACCEPTED = "accepted"
REJECTED = "rejected"
RESERVE = "reserve"  # passed every check, not needed: its group is full
DEV_SPLIT = "dev"  # split of the two check fires (`dev_fires`) in the N02 check
UNKNOWN_SPLIT = "unknown"  # a fire grid without a split row; treated as a hold-out fire
FIRMS_US = "firms_us"
MCD64A1 = "mcd64a1"
FORBIDDEN = ("://", "sig=")  # no URL and no signature in any text output
RETRIES: list[str] = []  # remote reads retried in this process (rate limits, network)
GEOREF_TOLERANCE_PX = 1e-3  # an opened MCD64A1 item must match its proj fields to this
TEXT_SUFFIXES = (".json", ".csv", ".txt")
_GEOD = Geod(ellps="WGS84")


# ---------------------------------------------------------------- configuration


@functools.lru_cache(maxsize=512)
def _cached_transformer(src: str, dst: str, thread: int) -> Transformer:
    return Transformer.from_crs(src, dst, always_xy=True)


def transformer(src: str, dst: str) -> Transformer:
    """A pyproj transformer from `src` to `dst` (x = east, y = north), cached per thread."""
    return _cached_transformer(src, dst, threading.get_ident())


def cfg_value(cfg: dict[str, Any], dotted: str) -> Any:
    """The value of a dotted key of a config mapping; a missing key names itself in the error."""
    value: Any = cfg
    for part in dotted.split("."):
        if not isinstance(value, dict) or part not in value:
            raise KeyError(f"config key {dotted!r} is missing")
        value = value[part]
    return value


def repo_path(value: str | Path) -> Path:
    """A path of the config: absolute as given, else relative to the repository root."""
    path = Path(value)
    return path if path.is_absolute() else REPO / path


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def group_kinds(neg: dict[str, Any]) -> dict[str, str]:
    """Scene group -> "stable" or "change" (`scene_groups`). A group in both lists raises."""
    out: dict[str, str] = {}
    for kind, names in cfg_value(neg, "scene_groups").items():
        for name in names:
            if name in out:
                raise ValueError(f"scene group {name!r} is in two lists of scene_groups")
            out[str(name)] = str(kind)
    return out


def outside_conus_groups(neg: dict[str, Any]) -> set[str]:
    """The scene groups that may have scenes outside CONUS (`outside_conus_groups`; outside
    CONUS only places where fire is plainly not possible). Every other group is CONUS only. A
    name that is not a scene group raises ValueError."""
    names = {str(g) for g in cfg_value(neg, "outside_conus_groups")}
    unknown = sorted(names - set(group_kinds(neg)))
    if unknown:
        raise ValueError(f"outside_conus_groups: {unknown} are not scene groups")
    return names


def region_problems(
    scenes: list["Scene"], conus: dict[str, bool], neg: dict[str, Any]
) -> list[str]:
    """A fault for every scene of a CONUS-only group whose centre is outside CONUS."""
    allowed = outside_conus_groups(neg)
    return [
        f"{s.event_id}: scene group {s.scene_group} is CONUS only (not in "
        f"outside_conus_groups) and its centre ({s.lon:.4f}, {s.lat:.4f}) is outside CONUS"
        for s in scenes
        if s.scene_group not in allowed and not conus[s.event_id]
    ]


def accepted_target(group: str, neg: dict[str, Any]) -> int:
    """Accepted scenes of a group: `per_group_overrides`, else `per_group`."""
    overrides = neg.get("per_group_overrides") or {}
    return int(overrides.get(group, cfg_value(neg, "per_group")))


def candidate_minimum(group: str, neg: dict[str, Any]) -> int:
    """`candidate_factor` x the target of a group, rounded up: the smallest candidate count of
    the catalogue and the most scenes the table accepts for the group."""
    factor = float(cfg_value(neg, "candidate_factor"))
    return math.ceil(round(factor * accepted_target(group, neg), 6))


def neg_root(root: Path, neg: dict[str, Any]) -> Path:
    """The no-fire sub-root under the data root (`root` of the config)."""
    return root / str(cfg_value(neg, "root"))


def output_paths(root: Path, neg: dict[str, Any]) -> dict[str, Path]:
    """Every output file of the table build, under the no-fire sub-root."""
    base = neg_root(root, neg)
    version = str(cfg_value(neg, "version"))
    return {
        "table": base / str(cfg_value(neg, "table")),
        "log": base / str(cfg_value(neg, "log")),
        "grids": base / "grids" / f"grids_{version}.parquet",
        "list": base / "lists" / f"stage_neg_{version}.txt",
    }


# ---------------------------------------------------------------- catalogue and geometry


def read_catalogue(path: Any) -> pd.DataFrame:
    """The catalogue CSV as text cells (a path or a text buffer)."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _date(text: str) -> dt.date | None:
    try:
        return dt.date.fromisoformat(text)
    except (TypeError, ValueError):
        return None


def catalogue_problems(catalogue: pd.DataFrame, neg: dict[str, Any]) -> list[str]:
    """Every fault of the catalogue. An empty list means it can be used.

    Checks: columns; unique IDs of the form NEG_<scene_group>_<nnn> that match the group; a
    known group; numeric lon and lat (degrees); ISO dates with 1 <= t1 - t0 <= `max_span_d` days,
    t1 - t0 = `default_span_d` for a stable group, no date after `last_day`; a note; and a
    valid `outside_conus_groups`. The candidate count per group is `candidate_shortfalls`, a
    shortfall of the build, not a fault. The latitude and longitude limits are N04 (a check of
    the build), not a fault of the catalogue.
    """
    problems: list[str] = []
    if list(catalogue.columns) != CATALOGUE_COLUMNS:
        return [f"catalogue columns are {list(catalogue.columns)}, not {CATALOGUE_COLUMNS}"]
    kinds = group_kinds(neg)
    try:
        outside_conus_groups(neg)
    except ValueError as error:
        problems.append(str(error))
    dates = cfg_value(neg, "dates")
    stable_span = int(dates["default_span_d"])
    max_span = int(dates["max_span_d"])
    last_day = dt.date.fromisoformat(str(dates["last_day"]))
    duplicated = sorted(set(catalogue["id"][catalogue["id"].duplicated()]))
    if duplicated:
        problems.append(f"duplicate ids: {duplicated}")
    for row in catalogue.itertuples(index=False):
        where = f"{row.id or '<no id>'}"
        match = ID_PATTERN.match(row.id)
        if match is None or match.group("group") != row.scene_group:
            problems.append(f"{where}: id is not NEG_{row.scene_group}_<nnn>")
        if row.scene_group not in kinds:
            problems.append(f"{where}: scene group {row.scene_group!r} is not in scene_groups")
        try:
            lon, lat = float(row.lon), float(row.lat)
            if not (-180.0 <= lon <= 180.0 and -90.0 <= lat <= 90.0):
                problems.append(f"{where}: lon {lon} or lat {lat} is not a coordinate")
        except ValueError:
            problems.append(f"{where}: lon {row.lon!r} or lat {row.lat!r} is not a number")
        t0, t1 = _date(row.t0), _date(row.t1)
        if t0 is None or t1 is None:
            problems.append(f"{where}: t0 {row.t0!r} or t1 {row.t1!r} is not an ISO date")
        else:
            span = (t1 - t0).days
            if not 1 <= span <= max_span:
                problems.append(f"{where}: t1 - t0 is {span} d, not 1 to {max_span} d")
            if kinds.get(row.scene_group) == "stable" and span != stable_span:
                problems.append(f"{where}: a stable group needs t1 - t0 = {stable_span} d")
            if max(t0, t1) > last_day:
                problems.append(f"{where}: a date is after dates.last_day {last_day}")
        if not row.note.strip():
            problems.append(f"{where}: no note")
    return problems


def candidate_shortfalls(catalogue: pd.DataFrame, neg: dict[str, Any]) -> list[str]:
    """Groups with fewer than `candidate_factor` x their accepted count of candidates. Under
    the strict checks some groups cannot reach it, so this is reported as a
    shortfall of the build (`--allow-short`), not as a catalogue fault."""
    counts = catalogue["scene_group"].value_counts()
    out = []
    for group in sorted(group_kinds(neg)):
        need = candidate_minimum(group, neg)
        have = int(counts.get(group, 0))
        if have < need:
            out.append(f"scene group {group}: {have} candidates, need at least {need}")
    return out


@dataclass(frozen=True)
class Scene:
    """One candidate scene. `square` and the grid are metres in EPSG:<epsg> (scene UTM)."""

    event_id: str
    scene_group: str
    kind: str
    lon: float  # centre, degrees east (EPSG:4326)
    lat: float  # centre, degrees north (EPSG:4326)
    t0: dt.date
    t1: dt.date
    epsg: int
    square: BaseGeometry
    grid: Grid

    @property
    def aoi(self) -> BaseGeometry:
        """The AOI (the grid box), metres in the scene UTM CRS."""
        return shapely.box(*self.grid.bounds)

    @property
    def radius_m(self) -> float:
        """Half the AOI diagonal, metres."""
        return 0.5 * math.hypot(
            self.grid.width * self.grid.res_m, self.grid.height * self.grid.res_m
        )

    def window(self, before_d: int, after_d: int) -> tuple[dt.date, dt.date]:
        """[t0 - before_d, t1 + after_d], days."""
        return self.t0 - dt.timedelta(days=before_d), self.t1 + dt.timedelta(days=after_d)


def scene_epsg(lon_deg: float, data: dict[str, Any]) -> int:
    """EPSG of the WGS 84 / UTM north zone of a centre longitude (degrees east)."""
    return utm_epsg(lon_deg, int(cfg_value(data, "conventions.utm_epsg_base")))


def scene_square(lon_deg: float, lat_deg: float, side_m: float, epsg: int) -> BaseGeometry:
    """Square of `side_m` metres centred on (lon, lat) degrees, in EPSG:<epsg> (metres)."""
    x, y = transformer(WGS84, f"EPSG:{epsg}").transform(lon_deg, lat_deg)
    half = 0.5 * float(side_m)
    return shapely.box(x - half, y - half, x + half, y + half)


def scene_grid(square: BaseGeometry, epsg: int, data: dict[str, Any]) -> Grid:
    """The fire grid rule for a pseudo-perimeter (metres, EPSG:<epsg>): `grid.res_m` pixels,
    envelope buffered by `grid.aoi_buffer_m`, snapped outward (`grids.grid_for_geometry`)."""
    return grid_for_geometry(
        square,
        f"EPSG:{epsg}",
        float(cfg_value(data, "grid.res_m")),
        float(cfg_value(data, "grid.aoi_buffer_m")),
        int(cfg_value(data, "conventions.utm_epsg_base")),
        epsg,
    )


def make_scene(
    event_id: str,
    scene_group: str,
    lon: float,
    lat: float,
    t0: dt.date,
    t1: dt.date,
    neg: dict[str, Any],
    data: dict[str, Any],
) -> Scene:
    """A scene from its centre (degrees) and pseudo event dates."""
    epsg = scene_epsg(lon, data)
    square = scene_square(lon, lat, float(cfg_value(neg, "core_side_m")), epsg)
    return Scene(
        event_id=event_id,
        scene_group=scene_group,
        kind=group_kinds(neg)[scene_group],
        lon=float(lon),
        lat=float(lat),
        t0=t0,
        t1=t1,
        epsg=epsg,
        square=square,
        grid=scene_grid(square, epsg, data),
    )


def catalogue_scenes(
    catalogue: pd.DataFrame, neg: dict[str, Any], data: dict[str, Any]
) -> list[Scene]:
    """Scenes of a checked catalogue, sorted by id."""
    rows = catalogue.sort_values("id")
    return [
        make_scene(
            r.id,
            r.scene_group,
            float(r.lon),
            float(r.lat),
            dt.date.fromisoformat(r.t0),
            dt.date.fromisoformat(r.t1),
            neg,
            data,
        )
        for r in rows.itertuples(index=False)
    ]


def lonlat(points_xy: np.ndarray, epsg: int) -> tuple[np.ndarray, np.ndarray]:
    """(lon, lat) degrees of (n, 2) points in metres of EPSG:<epsg>."""
    lon, lat = transformer(f"EPSG:{epsg}", WGS84).transform(points_xy[:, 0], points_xy[:, 1])
    return np.asarray(lon, dtype=float), np.asarray(lat, dtype=float)


# ---------------------------------------------------------------- N04


def check_n04(scene: Scene, neg: dict[str, Any]) -> str | None:
    """N04: the reason when the centre or an AOI corner is outside `limits`, else None.

    `limits.lat` is [south, north] in degrees; no longitude may be within
    `limits.antimeridian_margin_deg` degrees of 180. The EPSG must be in `utm_epsg_range`.
    """
    limits = cfg_value(neg, "limits")
    south, north = (float(v) for v in limits["lat"])
    margin = float(limits["antimeridian_margin_deg"])
    lo, hi = (int(v) for v in cfg_value(neg, "utm_epsg_range"))
    corners = np.asarray(scene.aoi.exterior.coords)[:4]
    lon, lat = lonlat(corners, scene.epsg)
    lon = np.append(lon, scene.lon)
    lat = np.append(lat, scene.lat)
    if (lat < south).any() or (lat > north).any():
        return f"N04: latitude {lat.min():.3f} to {lat.max():.3f} is outside [{south}, {north}]"
    if (np.abs(lon) > 180.0 - margin).any():
        return f"N04: a longitude is within {margin} degrees of the antimeridian"
    if not lo <= scene.epsg <= hi:
        return f"N04: EPSG:{scene.epsg} is outside EPSG:{lo} to EPSG:{hi}"
    return None


# ---------------------------------------------------------------- CONUS and the United States


def _polygons(path: str) -> gpd.GeoSeries:
    frame = pyogrio.read_dataframe(path, columns=[])
    if frame.crs is None:
        raise ValueError(f"{path}: no CRS")
    return frame.geometry


def read_conus(root: Path, data: dict[str, Any]) -> gpd.GeoSeries:
    """The CONUS polygons: the EPA Level III ecoregions (`sources.eco_l3_vsi`), in their CRS."""
    return _polygons(str(cfg_value(data, "sources.eco_l3_vsi")).format(root=root.as_posix()))


def read_us_region(root: Path, data: dict[str, Any]) -> gpd.GeoSeries:
    """The United States, Alaska included: the GACC polygons (`sources.gacc`), in their CRS.
    The region of the FIRMS yearly United States files (N01 source `firms_us`)."""
    return _polygons(str(root / str(cfg_value(data, "sources.gacc"))))


def region_flags(scenes: list[Scene], polygons: gpd.GeoSeries) -> dict[str, bool]:
    """True for a scene whose centre is inside one of `polygons` (any CRS; a point test)."""
    if not scenes:
        return {}
    to_crs = Transformer.from_crs(WGS84, polygons.crs, always_xy=True)
    x, y = to_crs.transform([s.lon for s in scenes], [s.lat for s in scenes])
    points = shapely.points(np.column_stack([x, y]))
    inside, _ = shapely.STRtree(polygons.to_numpy()).query(points, predicate="within")
    hit = set(int(i) for i in inside)
    return {s.event_id: i in hit for i, s in enumerate(scenes)}


def aoi_shares(scenes: list[Scene], polygons: gpd.GeoSeries) -> dict[str, float]:
    """Share of each scene AOI (the whole grid box) inside the union of `polygons` (any CRS).

    The polygons that meet the AOI are clipped to the AOI envelope in their own CRS, moved to
    the scene UTM CRS and intersected with the AOI there: the share is an area ratio in metres,
    never in degrees. 0 when no polygon meets the AOI.
    """
    if not scenes:
        return {}
    wkt = polygons.crs.to_wkt()
    geoms = polygons.to_numpy()
    tree = shapely.STRtree(geoms)
    out: dict[str, float] = {}
    for scene in scenes:
        footprint = aoi_footprint(scene.grid, wkt)
        hits = tree.query(footprint, predicate="intersects")
        if len(hits) == 0:
            out[scene.event_id] = 0.0
            continue
        clipped = shapely.union_all(shapely.clip_by_rect(geoms[hits], *footprint.envelope.bounds))
        to_utm = transformer(wkt, f"EPSG:{scene.epsg}")
        moved = shapely.make_valid(
            shapely.transform(clipped, lambda xy, t=to_utm: np.column_stack(t.transform(*xy.T)))
        )
        aoi = scene.aoi
        out[scene.event_id] = float(moved.intersection(aoi).area / aoi.area)
    return out


# ---------------------------------------------------------------- N02


@dataclass
class FireAois:
    """The AOI of every fire of the fire grids table, with its split and fold.

    `table`: Event_ID, split, fold (or NA), epsg, x0, y1, width, height, res_m (metres, fire
    UTM), lon and lat of the AOI centre (degrees), radius_m (half the AOI diagonal, metres).
    `has_folds` is False when `splits/folds_v1.parquet` does not exist.
    """

    table: pd.DataFrame
    has_folds: bool
    pool: list[str]

    def box(self, index: int) -> BaseGeometry:
        """AOI of fire `index` (row position), metres in its UTM CRS."""
        row = self.table.iloc[index]
        res = float(row["res_m"])
        return shapely.box(
            float(row["x0"]),
            float(row["y1"]) - int(row["height"]) * res,
            float(row["x0"]) + int(row["width"]) * res,
            float(row["y1"]),
        )


def read_fire_aois(root: Path, data: dict[str, Any]) -> FireAois:
    """Fire AOIs from `grids/grids_v1.parquet`, splits from `splits/splits_v1.parquet` and folds
    from `splits/folds_v1.parquet` (if it exists) under the fire data root.

    The two check fires (`dev_fires`) have split "dev" and must be in the grids table.
    A fire with a grid and no split row has split "unknown".
    """
    grids = pd.read_parquet(root / "grids" / folds_module.GRIDS_FILE)
    missing = [c for c in folds_module.GRID_COLUMNS if c not in grids.columns]
    if missing:
        raise ValueError(f"grids/{folds_module.GRIDS_FILE}: no columns {missing}")
    grids = grids[folds_module.GRID_COLUMNS].sort_values("Event_ID").reset_index(drop=True)
    if not grids["Event_ID"].is_unique:
        raise ValueError(f"grids/{folds_module.GRIDS_FILE}: a fire has more than one grid")
    dev_ids = {str(fire["event_id"]) for fire in cfg_value(data, "dev_fires").values()}
    absent = sorted(dev_ids - set(grids["Event_ID"]))
    if absent:
        raise ValueError(f"check fires {absent} have no grid; N02 cannot be checked")
    splits = pd.read_parquet(
        root / "splits" / folds_module.SPLITS_FILE, columns=["Event_ID", "split"]
    )
    split_of = dict(zip(splits["Event_ID"], splits["split"], strict=True))
    split_of |= dict.fromkeys(dev_ids, DEV_SPLIT)
    grids["split"] = [str(split_of.get(e, UNKNOWN_SPLIT)) for e in grids["Event_ID"]]
    folds_path = root / "splits" / folds_module.FOLDS_FILE
    has_folds = folds_path.is_file()
    if has_folds:
        fold_table = pd.read_parquet(folds_path, columns=["Event_ID", "fold"])
        fold_of = dict(zip(fold_table["Event_ID"], fold_table["fold"], strict=True))
        grids["fold"] = pd.array([fold_of.get(e) for e in grids["Event_ID"]], dtype="Int64")
    else:
        grids["fold"] = pd.array([None] * len(grids), dtype="Int64")

    lon = np.zeros(len(grids))
    lat = np.zeros(len(grids))
    for epsg, part in grids.groupby("epsg"):
        res = part["res_m"].to_numpy(float)
        cx = part["x0"].to_numpy(float) + 0.5 * part["width"].to_numpy(float) * res
        cy = part["y1"].to_numpy(float) - 0.5 * part["height"].to_numpy(float) * res
        lo, la = lonlat(np.column_stack([cx, cy]), int(epsg))
        lon[part.index] = lo
        lat[part.index] = la
    grids["lon"] = lon
    grids["lat"] = lat
    grids["radius_m"] = 0.5 * np.hypot(
        grids["width"].to_numpy(float) * grids["res_m"].to_numpy(float),
        grids["height"].to_numpy(float) * grids["res_m"].to_numpy(float),
    )
    pool = [str(s) for s in cfg_value(data, "folds.pool")]
    return FireAois(table=grids, has_folds=has_folds, pool=pool)


def aoi_distances(
    scene: Scene, lons: np.ndarray, lats: np.ndarray, radii_m: np.ndarray, reach_m: float
) -> np.ndarray:
    """Indices of the AOIs that can be closer than `reach_m` metres to the scene AOI.

    A cheap geodesic test of the centres (WGS 84): an AOI is kept when its centre is within
    2 x (reach + both half-diagonals). The factor 2 covers the scale error of a UTM zone (under
    0.2%), so no AOI within reach is dropped. The exact distance is measured afterwards.
    """
    if len(lons) == 0:
        return np.zeros(0, dtype=int)
    n = len(lons)
    _, _, distance = _GEOD.inv(np.full(n, scene.lon), np.full(n, scene.lat), lons, lats)
    return np.flatnonzero(np.asarray(distance) <= 2.0 * (reach_m + scene.radius_m + radii_m))


def distance_in_scene_crs(scene: Scene, other: BaseGeometry, other_epsg: int) -> float:
    """Distance in metres from the scene AOI to `other` (metres, EPSG:<other_epsg>), measured in
    the scene UTM CRS. `other` gets a vertex every 100 pixels before the reprojection."""
    if other_epsg != scene.epsg:
        dense = other.segmentize(scene.grid.res_m * 100.0)
        to_scene = transformer(f"EPSG:{other_epsg}", f"EPSG:{scene.epsg}")
        other = shapely.transform(dense, lambda xy: np.column_stack(to_scene.transform(*xy.T)))
    return float(scene.aoi.distance(other))


def check_n02(scene: Scene, fires: FireAois, neg: dict[str, Any]) -> dict[str, Any]:
    """N02 for one scene. Returns the log fields `n02` (ok, inherit or reject), `n02_min_m`,
    `n02_nearest`, `n02_nearest_split`, `n02_fold` and `reason` (None unless rejected).

    Distances are metres between the scene AOI and each fire AOI, in the scene UTM CRS.
    """
    n02 = cfg_value(neg, "checks.n02")
    reach = float(n02["min_distance_m"])
    table = fires.table
    near_idx = aoi_distances(
        scene,
        table["lon"].to_numpy(float),
        table["lat"].to_numpy(float),
        table["radius_m"].to_numpy(float),
        reach,
    )
    out: dict[str, Any] = {
        "n02": OK,
        "n02_min_m": None,
        "n02_nearest": None,
        "n02_nearest_split": None,
        "n02_fold": None,
        "reason": None,
    }
    measured = sorted(
        (distance_in_scene_crs(scene, fires.box(i), int(table["epsg"].iloc[i])), i)
        for i in near_idx
    )
    if not measured:
        return out
    best_d, best_i = measured[0]
    out["n02_min_m"] = round(best_d, 1)
    out["n02_nearest"] = str(table["Event_ID"].iloc[best_i])
    out["n02_nearest_split"] = str(table["split"].iloc[best_i])
    near = [(d, i) for d, i in measured if d < reach]
    if not near:
        return out

    def reject(reason: str) -> dict[str, Any]:
        out["n02"], out["reason"] = REJECT, f"N02: {reason}"
        return out

    outside = [(d, i) for d, i in near if table["split"].iloc[i] not in fires.pool]
    if outside:
        d, i = outside[0]
        split = table["split"].iloc[i]
        return reject(f"{d:.0f} m from the AOI of fire {table['Event_ID'].iloc[i]} ({split})")
    d, i = near[0]
    if not bool(n02["inherit_fold_near_dev"]):
        return reject(f"{d:.0f} m from the AOI of fire {table['Event_ID'].iloc[i]}")
    if not fires.has_folds:
        return reject(f"{d:.0f} m from a development fire and there is no folds table")
    folds = table["fold"].iloc[[i for _, i in near]]
    if folds.isna().any():
        return reject("a near development fire has no fold in the folds table")
    distinct = sorted({int(f) for f in folds})
    if len(distinct) > 1:
        return reject(f"near development fires of folds {distinct}")
    out["n02"], out["n02_fold"] = INHERIT, distinct[0]
    return out


# ---------------------------------------------------------------- N03


def read_mtbs_all(root: Path, data: dict[str, Any]) -> gpd.GeoDataFrame:
    """`pool/mtbs_all_5070.gpkg` (portal names, EPSG:5070): the MTBS burns of every type."""
    path = root / str(cfg_value(data, "sources.mtbs_all_5070"))
    frame = pyogrio.read_dataframe(path, columns=["Event_ID", "Ig_Date"])
    if not folds_module.same_epsg(frame.crs, cfg_value(data, "conventions.vector_crs")):
        raise ValueError(f"{path} is in {frame.crs}, not {data['conventions']['vector_crs']}")
    return frame


def check_n03(
    scene: Scene,
    conus_share: float,
    mtbs: gpd.GeoDataFrame,
    neg: dict[str, Any],
    data: dict[str, Any],
) -> dict[str, Any]:
    """N03 for a scene whose AOI meets CONUS (`conus_share` > 0, the AOI share inside CONUS
    from `aoi_shares`): MTBS burns that intersect the AOI (compared in EPSG:5070) with ignition
    in [t0 - window_before_d, t1 + window_after_d]. A window outside the years of the MTBS file
    (`pool.aux_ignition`) cannot be checked and is rejected. MTBS maps the United States only,
    so for a share under `checks.n01.mcd64a1.min_aoi_pixel_frac` the field `n03_note` says that
    MTBS checks part of the AOI only. Returns `n03`, `n03_ids`, `n03_share`, `n03_note` and
    `reason`.
    """
    note = None
    if conus_share < float(cfg_value(neg, "checks.n01.mcd64a1.min_aoi_pixel_frac")):
        note = f"MTBS checks {conus_share:.2f} of the AOI only (the CONUS part)"
    share = {"n03_share": round(float(conus_share), 3), "n03_note": note}
    if conus_share <= 0.0:
        return {"n03": NOT_APPLICABLE, "n03_ids": None, "reason": None} | share
    n03 = cfg_value(neg, "checks.n03")
    before, after = int(n03["window_before_d"]), int(n03["window_after_d"])
    start, end = scene.window(before, after)
    first, last = (dt.date.fromisoformat(str(d)) for d in cfg_value(data, "pool.aux_ignition"))
    if start < first or end > last:
        reason = f"N03: window {start} to {end} is outside the MTBS years {first} to {last}"
        return {"n03": REJECT, "n03_ids": None, "reason": reason} | share
    footprint = aoi_footprint(scene.grid, str(cfg_value(data, "conventions.vector_crs")))
    nearby = mtbs.iloc[mtbs.sindex.query(footprint, predicate="intersects")]
    burns = select_other_burns(
        nearby,
        scene.event_id,
        footprint,
        scene.t0,
        scene.t1,
        {"other_burn_window_d": [-before, after]},
    )
    if len(burns) == 0:
        return {"n03": OK, "n03_ids": None, "reason": None} | share
    ids = ";".join(sorted(str(e) for e in burns["Event_ID"]))
    return {"n03": REJECT, "n03_ids": ids, "reason": f"N03: MTBS burns {ids}"} | share


# ---------------------------------------------------------------- N01


@dataclass
class SourceResult:
    """The N01 result of one source for one scene. `hits`: detections or burned pixels."""

    covered: bool
    hits: int
    detail: str


def read_firms_lonlat(path: Path, data: dict[str, Any]) -> pd.DataFrame:
    """One FIRMS yearly CSV as `lon`, `lat` (degrees, EPSG:4326), `day` (date) and `low`
    (low confidence). Rows whose `type` is not the vegetation-fire type are dropped, as in
    `event_dates.read_firms`; a file without a `type` column is not filtered on it.
    """
    sources = cfg_value(data, "sources")
    header = pd.read_csv(path, nrows=0).columns
    columns = list(sources["firms_fields"]) + (["type"] if "type" in header else [])
    frame = pd.read_csv(path, usecols=columns, dtype={"confidence": str})
    if "type" in frame.columns:
        frame = frame[frame["type"] == int(sources["firms_vegetation_type"])]
    return pd.DataFrame(
        {
            "lon": frame["longitude"].to_numpy(float),
            "lat": frame["latitude"].to_numpy(float),
            "day": pd.to_datetime(frame["acq_date"]).dt.date.to_numpy(),
            "low": (frame["confidence"].str.lower() == sources["firms_low_confidence"]).to_numpy(),
        }
    )


def points_in_aoi(scene: Scene, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """True for points (degrees) inside the scene AOI, tested in the scene UTM CRS (metres)."""
    x, y = transformer(WGS84, f"EPSG:{scene.epsg}").transform(lon, lat)
    west, south, east, north = scene.grid.bounds
    x, y = np.asarray(x), np.asarray(y)
    return (x >= west) & (x <= east) & (y >= south) & (y <= north)


def check_n01_firms_us(
    scenes: list[Scene],
    us_share: dict[str, float],
    root: Path,
    neg: dict[str, Any],
    data: dict[str, Any],
) -> dict[str, SourceResult]:
    """N01 source `firms_us`: VIIRS detections of the yearly United States files on disk
    (`sources.firms_files` of the data config) in the AOI and window. Every confidence counts.

    The files hold no detection outside the United States. So the source covers a scene only
    when at least `checks.n01.mcd64a1.min_aoi_pixel_frac` of its AOI (the whole grid box) is
    inside the United States (`us_share`, from `aoi_shares` with `read_us_region`) and every
    year of its window has a file. A border or coastal scene under that share needs MCD64A1
    (sea in the AOI lowers the share: there is no water layer at build time). A detection
    counts for any scene. The AOI test is done in the scene UTM CRS; the EPSG:4326 boxes only
    select candidate points.
    """
    min_share = float(cfg_value(neg, "checks.n01.mcd64a1.min_aoi_pixel_frac"))
    n01 = cfg_value(neg, "checks.n01")
    before, after = int(n01["window_before_d"]), int(n01["window_after_d"])
    windows = {s.event_id: s.window(before, after) for s in scenes}
    files = [(year, path) for year, path in firms_files(root, data) if path.is_file()]
    years_on_disk = {year for year, _ in files}
    hits = {s.event_id: 0 for s in scenes}
    low = {s.event_id: 0 for s in scenes}
    needed = {year for start, end in windows.values() for year in range(start.year, end.year + 1)}
    boxes = [aoi_footprint(s.grid, WGS84).envelope for s in scenes]
    tree = shapely.STRtree(boxes) if boxes else None
    for year, path in sorted(files):
        if year not in needed or tree is None:
            continue
        frame = read_firms_lonlat(path, data)
        points = shapely.points(np.column_stack([frame["lon"], frame["lat"]]))
        point_idx, scene_idx = tree.query(points, predicate="intersects")
        for k in np.unique(scene_idx):
            scene = scenes[int(k)]
            rows = frame.iloc[point_idx[scene_idx == k]]
            start, end = windows[scene.event_id]
            in_time = (rows["day"] >= start) & (rows["day"] <= end)
            inside = in_time.to_numpy() & points_in_aoi(
                scene, rows["lon"].to_numpy(), rows["lat"].to_numpy()
            )
            hits[scene.event_id] += int(inside.sum())
            low[scene.event_id] += int((inside & rows["low"].to_numpy()).sum())
    out: dict[str, SourceResult] = {}
    for scene in scenes:
        start, end = windows[scene.event_id]
        years = set(range(start.year, end.year + 1))
        share = float(us_share.get(scene.event_id, 0.0))
        covered = share >= min_share and years <= years_on_disk
        lacking = sorted(years - years_on_disk)
        detail = f"{hits[scene.event_id]} detections ({low[scene.event_id]} low confidence)"
        detail += f"; US share of the AOI {share:.3f}"
        if share < min_share:
            detail += f" (under {min_share}: not covered)"
        if lacking:
            detail += f"; no file for {lacking}"
        out[scene.event_id] = SourceResult(covered, hits[scene.event_id], detail)
    return out


MonthKey = tuple[int, int]  # (year, month)
MonthValues = dict[MonthKey, np.ndarray | None]
Mcd64a1Reader = Callable[[Scene, dt.date, dt.date], MonthValues]


def months_between(start: dt.date, end: dt.date) -> list[MonthKey]:
    """Every (year, month) from the month of `start` to the month of `end`."""
    out = []
    year, month = start.year, start.month
    while (year, month) <= (end.year, end.month):
        out.append((year, month))
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    return out


def mcd64a1_result(
    values: MonthValues, start: dt.date, end: dt.date, src: dict[str, Any]
) -> SourceResult:
    """N01 source `mcd64a1` from the Burn_Date values of the AOI pixels per month.

    `values[(year, month)]` holds the values of the pixels whose centre is in the AOI, or None
    when no item covers the AOI in that month. A burned pixel has a day of year in `burned_doy`;
    it counts when its date is in [start, end]. The source covers the scene when every month of
    the window has values and at most `max_unmapped_frac` of them are `unmapped`.
    """
    lo, hi = (int(v) for v in src["burned_doy"])
    unmapped = int(src["unmapped"])
    max_unmapped = float(src["max_unmapped_frac"])
    hits = 0
    gaps: list[str] = []
    worst = 0.0
    for year, month in months_between(start, end):
        array = values.get((year, month))
        if array is None or array.size == 0:
            gaps.append(f"{year}-{month:02d}")
            continue
        share = float((array == unmapped).mean())
        worst = max(worst, share)
        if share > max_unmapped:
            gaps.append(f"{year}-{month:02d} unmapped {share:.2f}")
        burned = array[(array >= lo) & (array <= hi)].astype(int)
        days = [dt.date(year, 1, 1) + dt.timedelta(days=int(v) - 1) for v in burned]
        hits += sum(start <= day <= end for day in days)
    detail = f"{hits} burned pixels; largest unmapped share {worst:.2f}"
    if gaps:
        detail += "; not covered: " + ", ".join(gaps)
    return SourceResult(not gaps, hits, detail)


def stac_mcd64a1_reader(neg: dict[str, Any], data: dict[str, Any]) -> Mcd64a1Reader:
    """A reader of the MCD64A1 Burn_Date pixels of one scene AOI from Planetary Computer.

    The item footprints of the collection are wrong at high latitude (checked 2026-11-23: tile
    h12v02 is listed as 56.5 to 67.6 degrees north), so items are not found by geometry. The
    MODIS tiles of the AOI are computed in the sinusoidal grid, whose origin, tile size and CRS
    come from the `proj:` fields of one item of the collection, and the items are searched by
    tile number.
    Per month, every item of those tiles is read in the window of the AOI (the AOI is
    reprojected to the MODIS sinusoidal CRS, which is equal-area). The month has
    values when the items together give at least `min_aoi_pixel_frac` of the pixels that the AOI
    holds (AOI area / pixel area, both in the sinusoidal CRS), else it is None. An item whose
    raster does not overlap the AOI gives no pixel. Each item is signed at read time; no URL is
    kept or printed (a failed read raises an error with the item ID only).
    """
    import planetary_computer
    import rasterio
    from rasterio.windows import Window, from_bounds

    from burnmap.imagery import stac

    src = cfg_value(neg, "checks.n01.mcd64a1")
    collection, asset = str(src["collection"]), str(src["asset"])
    min_frac = float(src["min_aoi_pixel_frac"])

    def read_item(item: Any, scene: Scene) -> tuple[np.ndarray, float]:
        """AOI pixel values of one item and the pixel count the whole AOI would have."""
        href = planetary_computer.sign(item.assets[asset].href)
        with rasterio.open(href) as dataset:
            # A read under load can open without its georeference (seen with 4 threads); the
            # window would then be wrong without an error. Compare with the
            # item's proj fields and raise, so that the read is retried. The proj fields are
            # rounded (2025 items: origin 6e-6 m off the file), so the limit is a part of a pixel.
            want = [float(v) for v in item.properties["proj:transform"][:6]]
            got = [float(v) for v in tuple(dataset.transform)[:6]]
            shape = [int(v) for v in item.properties["proj:shape"]]
            limit_m = GEOREF_TOLERANCE_PX * abs(want[0])
            if (
                dataset.crs is None
                or not np.allclose(got, want, rtol=0, atol=limit_m)
                or [dataset.height, dataset.width] != shape
            ):
                raise ValueError(f"{item.id} opened without its georeference")
            aoi = aoi_footprint(scene.grid, dataset.crs.to_wkt())
            expected = aoi.area / abs(dataset.transform.a * dataset.transform.e)
            exact = from_bounds(*aoi.bounds, dataset.transform)
            col0 = max(math.floor(exact.col_off), 0)
            row0 = max(math.floor(exact.row_off), 0)
            col1 = min(math.ceil(exact.col_off + exact.width), dataset.width)
            row1 = min(math.ceil(exact.row_off + exact.height), dataset.height)
            if col1 <= col0 or row1 <= row0:
                return np.zeros(0, dtype=np.int16), expected
            window = Window(col0, row0, col1 - col0, row1 - row0)
            array = dataset.read(1, window=window)
            # Pixel-centre rule, as rasterize with all_touched=False, but thread-safe: rasterize
            # makes a GDAL dataset in memory, and its warnings leak between threads.
            height, width = array.shape
            cols, rows = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
            w = dataset.window_transform(window)  # x = c + a col + b row; y = f + d col + e row
            xs = w.c + w.a * cols + w.b * rows
            ys = w.f + w.d * cols + w.e * rows
            inside = shapely.contains_xy(aoi, xs, ys)
            return array[inside], expected

    grid: dict[str, Any] = {}

    def modis_grid(client: Any) -> dict[str, Any]:
        """CRS (WKT), tile size and grid origin (metres, sinusoidal) from one item."""
        if not grid:
            item = next(client.search(collections=[collection], max_items=1).items())
            props = item.properties
            a, _, x0, _, e, y0 = props["proj:transform"][:6]
            rows, cols = props["proj:shape"]
            size_x, size_y = a * cols, -e * rows
            h, v = int(props["modis:horizontal-tile"]), int(props["modis:vertical-tile"])
            grid.update(
                wkt=props["proj:wkt2"],
                size_x=size_x,
                size_y=size_y,
                x0=x0 - h * size_x,
                y0=y0 + v * size_y,
            )
        return grid

    def tiles_of(scene: Scene, g: dict[str, Any]) -> list[tuple[int, int]]:
        """(h, v) of every MODIS tile that the AOI touches."""
        aoi = aoi_footprint(scene.grid, g["wkt"])
        xy = np.asarray(aoi.exterior.coords)
        h = np.floor((xy[:, 0] - g["x0"]) / g["size_x"]).astype(int)
        v = np.floor((g["y0"] - xy[:, 1]) / g["size_y"]).astype(int)
        return sorted(set(zip(h.tolist(), v.tolist(), strict=True)))

    downloads = cfg_value(data, "sources.downloads")
    attempts = 1 + int(downloads["retries"])
    delay_s = float(downloads["retry_delay_s"])

    def with_retries(what: str, action: Callable[[], Any]) -> Any:
        """Run a remote read; retry `sources.downloads.retries` times, `retry_delay_s` apart.
        The last failure raises RuntimeError with `what` and the error type only (an error
        message can hold a signed URL)."""
        for attempt in range(1, attempts + 1):
            try:
                return action()
            except Exception as error:
                if attempt == attempts:
                    raise RuntimeError(
                        f"MCD64A1 {what} failed {attempts} times ({type(error).__name__}); "
                        "the build stops and writes no table"
                    ) from None
                RETRIES.append(f"{what}: {type(error).__name__}")
                print(f"retry {attempt} of {attempts - 1}: {what} ({type(error).__name__})")
                time.sleep(delay_s)
        return None

    def read(scene: Scene, start: dt.date, end: dt.date) -> MonthValues:
        client = with_retries("catalogue open", lambda: stac.open_catalog(data))
        first = dt.date(start.year, start.month, 1)
        g = with_retries("grid item", lambda: modis_grid(client))
        window = f"{first.isoformat()}T00:00:00Z/{end.isoformat()}T23:59:59Z"
        items = []
        for h, v in tiles_of(scene, g):
            tile = {"modis:horizontal-tile": {"eq": h}, "modis:vertical-tile": {"eq": v}}
            items += with_retries(
                f"search h{h:02d}v{v:02d} for {scene.event_id}",
                lambda tile=tile: list(
                    client.search(collections=[collection], datetime=window, query=tile).items()
                ),
            )
        by_month: dict[MonthKey, list[Any]] = {}
        for item in items:
            when = dt.date.fromisoformat(str(item.properties["start_datetime"])[:10])
            by_month.setdefault((when.year, when.month), []).append(item)
        out: MonthValues = {}
        for key in months_between(start, end):
            parts: list[np.ndarray] = []
            expected = 0.0
            for item in sorted(by_month.get(key, []), key=lambda it: it.id):
                values, expected = with_retries(
                    f"read of {asset} of item {item.id} for {scene.event_id}",
                    lambda item=item: read_item(item, scene),
                )
                parts.append(values)
            got = sum(part.size for part in parts)
            out[key] = np.concatenate(parts) if expected and got >= min_frac * expected else None
        return out

    return read


def check_n01_mcd64a1(
    scenes: list[Scene],
    neg: dict[str, Any],
    data: dict[str, Any],
    reader: Mcd64a1Reader | None = None,
) -> dict[str, SourceResult]:
    """N01 source `mcd64a1` for every scene, with `checks.n01.mcd64a1.workers` threads."""
    n01 = cfg_value(neg, "checks.n01")
    src = cfg_value(neg, "checks.n01.mcd64a1")
    before, after = int(n01["window_before_d"]), int(n01["window_after_d"])
    read = reader or stac_mcd64a1_reader(neg, data)

    def one(scene: Scene) -> tuple[str, SourceResult]:
        start, end = scene.window(before, after)
        return scene.event_id, mcd64a1_result(read(scene, start, end), start, end, src)

    with ThreadPoolExecutor(max_workers=int(src["workers"])) as executor:
        return dict(executor.map(one, scenes))


def combine_n01(results: dict[str, SourceResult], sources: list[str]) -> dict[str, Any]:
    """N01 from the per-source results of one scene: rejected when a source has hits, else
    rejected when no source covers the scene. Returns `n01`, `n01_covered_by`, `reason` and one
    `n01_<source>` detail field per source."""
    out: dict[str, Any] = {f"n01_{s}": results[s].detail for s in sources if s in results}
    covered = [s for s in sources if s in results and results[s].covered]
    out["n01_covered_by"] = ";".join(covered) or None
    found = [f"{results[s].hits} by {s}" for s in sources if s in results and results[s].hits]
    if found:
        out["n01"], out["reason"] = (
            REJECT,
            "N01: fire detections or burned pixels: " + ", ".join(found),
        )
    elif not covered:
        out["n01"], out["reason"] = REJECT, "N01: no source covers the AOI and window"
    else:
        out["n01"], out["reason"] = OK, None
    return out


# ---------------------------------------------------------------- units, sets and folds


def scene_units(scenes: list[Scene], unit_distance_m: float) -> dict[str, str]:
    """Unit of each scene: connected components of scenes whose AOIs are closer than
    `unit_distance_m` metres (measured in the UTM CRS of the scene with the smaller id). The
    unit ID is the smallest id of the unit. The result does not depend on the order of `scenes`.
    """
    ordered = sorted(scenes, key=lambda s: s.event_id)
    n = len(ordered)
    if n == 0:
        return {}
    lons = np.array([s.lon for s in ordered])
    lats = np.array([s.lat for s in ordered])
    radii = np.array([s.radius_m for s in ordered])
    rows, cols = [], []
    for i, scene in enumerate(ordered[:-1]):
        rest = np.arange(i + 1, n)
        for j in rest[aoi_distances(scene, lons[rest], lats[rest], radii[rest], unit_distance_m)]:
            other = ordered[int(j)]
            if distance_in_scene_crs(scene, other.aoi, other.epsg) < unit_distance_m:
                rows.append(i)
                cols.append(int(j))
    graph = coo_matrix(
        (np.ones(len(rows) + n, dtype=np.int8), (rows + list(range(n)), cols + list(range(n)))),
        shape=(n, n),
    )
    _, component = connected_components(graph, directed=False)
    first: dict[int, str] = {}
    for scene, comp in zip(ordered, component, strict=True):
        first.setdefault(int(comp), scene.event_id)
    return {s.event_id: first[int(c)] for s, c in zip(ordered, component, strict=True)}


def _rng(neg: dict[str, Any], purpose: str) -> np.random.Generator:
    """Generator from the config seed and a stable hash of `purpose`."""
    return np.random.default_rng([int(cfg_value(neg, "seed")), pool_module.stable_int(purpose)])


def _seeded_order(ids: list[str], neg: dict[str, Any], purpose: str) -> list[str]:
    ids = sorted(ids)
    return [ids[i] for i in _rng(neg, purpose).permutation(len(ids))]


def select_scenes(passed: pd.DataFrame, neg: dict[str, Any]) -> list[str]:
    """Accepted ids among the candidates that passed every check (`id`, `scene_group`, `conus`).

    Every passing candidate is accepted, up to the cap of its group: `candidate_factor` x its
    target (`candidate_minimum`). When more pass than the cap, a seeded order takes CONUS scenes
    first, up to ceil(`conus_min_frac` x cap), then any scene, until the cap is reached.
    """
    share = float(cfg_value(neg, "conus_min_frac"))
    chosen: list[str] = []
    for group in sorted(passed["scene_group"].unique()):
        part = passed[passed["scene_group"] == group]
        cap = candidate_minimum(group, neg)
        order = _seeded_order(part["id"].tolist(), neg, f"neg:select:{group}")
        conus = set(part["id"][part["conus"].astype(bool)])
        quota = math.ceil(round(share * cap, 6))
        first = [i for i in order if i in conus][:quota]
        taken = set(first)
        rest = [i for i in order if i not in taken][: cap - len(first)]
        chosen += first + rest
    return sorted(chosen)


def resolve_fold_conflicts(
    scenes: list[Scene], inherited: dict[str, int], unit_distance_m: float
) -> dict[str, str]:
    """Scenes to reject because their unit joins scenes that inherit different folds.

    In such a unit the most frequent inherited fold is kept (ties: the lower fold); the scenes
    that inherit another fold are rejected. Repeated until no unit has a conflict. Returns
    id -> reason.
    """
    rejected: dict[str, str] = {}
    while True:
        alive = [s for s in scenes if s.event_id not in rejected]
        units = scene_units(alive, unit_distance_m)
        conflict = False
        members: dict[str, list[str]] = {}
        for event_id, unit in units.items():
            members.setdefault(unit, []).append(event_id)
        for unit, ids in sorted(members.items()):
            folds = [inherited[i] for i in ids if i in inherited]
            if len(set(folds)) <= 1:
                continue
            counts = pd.Series(folds).value_counts()
            keep = int(min(counts.index[counts == counts.max()]))
            for i in ids:
                if i in inherited and inherited[i] != keep:
                    rejected[i] = (
                        f"N02: unit {unit} joins scenes that inherit folds "
                        f"{sorted(set(folds))}; fold {keep} is kept"
                    )
                    conflict = True
        if not conflict:
            return rejected


def holdout_cap(n_scenes: int, neg: dict[str, Any]) -> int:
    """Most `neg_test` scenes of a group of `n_scenes`: ceil(`holdout_frac` x n)."""
    return math.ceil(round(float(cfg_value(neg, "assignment.holdout_frac")) * n_scenes, 6))


def assign_sets_and_folds(
    selected: pd.DataFrame, neg: dict[str, Any]
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Set and fold of every accepted scene.

    `selected` has one row per scene: `id`, `scene_group`, `unit` and `inherited_fold` (Int64,
    NA when not inherited). A unit can hold scenes of several groups.

    Hold-out: per group (by name), the units that hold scenes of the group and have no
    inherited fold are taken in a seeded order until round(`holdout_frac` x the group's scenes)
    is reached. A unit is held out only when no group of the unit goes above its cap,
    ceil(`holdout_frac` x its scenes) (`holdout_cap`); a unit that is too large is skipped.

    Folds: an inherited unit keeps its fold. The other units, largest first (ties in a seeded
    order), go to the fold that keeps the worst load smallest: for each group of the unit, its
    scenes in that fold after the move divided by its `neg_dev` scenes / k; ties: the smaller
    sum of those loads, then fewer scenes in the fold, then the lower fold. Every scene counts
    against its own group. Returns the frame with `set` and `fold` (Int64, NA for `neg_test`)
    and log rows (`holdout_short` when a group stays under its round target).
    """
    sets = cfg_value(neg, "sets")
    k = int(cfg_value(neg, "assignment.folds"))
    frac = float(cfg_value(neg, "assignment.holdout_frac"))
    frame = selected.sort_values("id").reset_index(drop=True).copy()
    members: dict[str, dict[str, int]] = {}
    for (unit, group), n in frame.groupby(["unit", "scene_group"]).size().items():
        members.setdefault(str(unit), {})[str(group)] = int(n)
    unit_fold: dict[str, int] = {}
    for unit, part in frame.groupby("unit"):
        folds = {int(f) for f in part["inherited_fold"].dropna()}
        if len(folds) > 1:
            raise ValueError(f"unit {unit} has scenes that inherit folds {sorted(folds)}")
        if folds:
            unit_fold[str(unit)] = folds.pop()

    group_size = {str(g): int(n) for g, n in frame["scene_group"].value_counts().items()}
    caps = {g: holdout_cap(n, neg) for g, n in group_size.items()}
    held_count = dict.fromkeys(group_size, 0)
    held: set[str] = set()
    log: list[dict[str, Any]] = []
    for group in sorted(group_size):
        target = int(math.floor(frac * group_size[group] + 0.5))
        eligible = [u for u, m in members.items() if group in m and u not in unit_fold]
        for unit in _seeded_order(eligible, neg, f"neg:holdout:{group}"):
            if held_count[group] >= target:
                break
            if unit in held:
                continue
            if any(held_count[g] + n > caps[g] for g, n in members[unit].items()):
                continue  # the unit would put a group above its cap
            held.add(unit)
            for g, n in members[unit].items():
                held_count[g] += n
        if held_count[group] < target:
            log.append(
                {
                    "kind": "holdout_short",
                    "scene_group": group,
                    "reason": f"{held_count[group]} of {target} held out",
                }
            )

    dev_size = {g: max(group_size[g] - held_count[g], 1) for g in group_size}
    have = {g: [0] * k for g in group_size}
    totals = [0] * k
    for unit, fold in unit_fold.items():
        for g, n in members[unit].items():
            have[g][fold] += n
            totals[fold] += n
    free = [u for u in members if u not in held and u not in unit_fold]
    free = _seeded_order(free, neg, "neg:fold")
    free = sorted(free, key=lambda u: -sum(members[u].values()))  # stable: seeded ties

    def cost(unit: str, fold: int) -> tuple[float, float, int, int]:
        loads = [(have[g][fold] + n) * k / dev_size[g] for g, n in members[unit].items()]
        return (max(loads), sum(loads), totals[fold], fold)

    for unit in free:
        choice = min(range(k), key=lambda f, u=unit: cost(u, f))
        unit_fold[unit] = choice
        for g, n in members[unit].items():
            have[g][choice] += n
            totals[choice] += n

    frame["set"] = [sets["holdout"] if u in held else sets["dev"] for u in frame["unit"]]
    frame["fold"] = pd.array(
        [None if u in held else unit_fold[u] for u in frame["unit"]], dtype="Int64"
    )
    return frame, log


def assignment_report(table: pd.DataFrame, neg: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Per group: the `neg_test` share and the fold counts of `neg_dev` (report lines), and a
    problem for a group above its hold-out cap. `table` has `scene_group`, `set`, `fold`."""
    sets = cfg_value(neg, "sets")
    k = int(cfg_value(neg, "assignment.folds"))
    lines: list[str] = []
    problems: list[str] = []
    for group, part in table.groupby("scene_group"):
        n = len(part)
        held = int((part["set"] == sets["holdout"]).sum())
        dev = part[part["set"] == sets["dev"]]
        counts = [int((dev["fold"] == f).sum()) for f in range(k)]
        cap = holdout_cap(n, neg)
        lines.append(
            f"scene group {group}: neg_test {held} of {n} ({held / n:.2f}, cap {cap}); "
            f"neg_dev folds {counts}"
        )
        if held > cap:
            problems.append(f"scene group {group}: {held} neg_test scenes, above the cap {cap}")
    return lines, problems


# ---------------------------------------------------------------- build


@dataclass
class Build:
    """The outputs of a table build, in memory."""

    table: gpd.GeoDataFrame
    grids: pd.DataFrame
    log: pd.DataFrame
    stage_list: list[str]
    problems: list[str]


def run_checks(
    scenes: list[Scene],
    root: Path,
    neg: dict[str, Any],
    data: dict[str, Any],
    reader: Mcd64a1Reader | None = None,
    conus: dict[str, bool] | None = None,
) -> tuple[pd.DataFrame, dict[str, int], dict[str, bool]]:
    """N04, N02, N03 and N01 for every candidate. Returns the log rows (one per candidate), the
    inherited folds (id -> fold) and the CONUS flags (`conus`, or computed when not given).

    The network source `mcd64a1` runs only for candidates that passed every other check.
    """
    sources = [str(s) for s in cfg_value(neg, "checks.n01.sources")]
    unknown = sorted(set(sources) - {FIRMS_US, MCD64A1})
    if unknown:
        raise ValueError(f"checks.n01.sources: unknown sources {unknown}")
    conus_polygons = read_conus(root, data)
    conus = conus if conus is not None else region_flags(scenes, conus_polygons)
    conus_share = aoi_shares(scenes, conus_polygons)
    us_share = aoi_shares(scenes, read_us_region(root, data))
    fires = read_fire_aois(root, data)
    mtbs = read_mtbs_all(root, data)
    rows: dict[str, dict[str, Any]] = {}
    inherited: dict[str, int] = {}
    for scene in scenes:
        row: dict[str, Any] = {
            "kind": "candidate",
            "id": scene.event_id,
            "scene_group": scene.scene_group,
            "lon": scene.lon,
            "lat": scene.lat,
            "t0": scene.t0.isoformat(),
            "t1": scene.t1.isoformat(),
            "epsg": scene.epsg,
            "conus": conus[scene.event_id],
            "us_share": round(us_share[scene.event_id], 3),
        }
        reasons: list[str] = []
        n04 = check_n04(scene, neg)
        row["n04"] = REJECT if n04 else OK
        if n04:
            reasons.append(n04)
        n02 = check_n02(scene, fires, neg)
        if n02["reason"]:
            reasons.append(n02["reason"])
        if n02["n02"] == INHERIT:
            inherited[scene.event_id] = int(n02["n02_fold"])
        n03 = check_n03(scene, conus_share[scene.event_id], mtbs, neg, data)
        if n03["reason"]:
            reasons.append(n03["reason"])
        row |= {k: v for k, v in n02.items() if k != "reason"}
        row |= {k: v for k, v in n03.items() if k != "reason"}
        row["reason"] = reasons
        rows[scene.event_id] = row

    results: dict[str, dict[str, SourceResult]] = {s.event_id: {} for s in scenes}
    if FIRMS_US in sources:
        for event_id, result in check_n01_firms_us(scenes, us_share, root, neg, data).items():
            results[event_id][FIRMS_US] = result
    if MCD64A1 in sources:
        ready = [
            s
            for s in scenes
            if not rows[s.event_id]["reason"]
            and not (FIRMS_US in results[s.event_id] and results[s.event_id][FIRMS_US].hits)
        ]
        for event_id, result in check_n01_mcd64a1(ready, neg, data, reader).items():
            results[event_id][MCD64A1] = result
    for scene in scenes:
        row = rows[scene.event_id]
        n01 = combine_n01(results[scene.event_id], sources)
        for source in sources:
            n01.setdefault(f"n01_{source}", NOT_RUN)
        if n01["reason"]:
            row["reason"].append(n01["reason"])
        row |= {k: v for k, v in n01.items() if k != "reason"}
    log = pd.DataFrame(list(rows.values()))
    log["reason"] = ["; ".join(r) or None for r in log["reason"]]
    return log, inherited, conus


def build(
    root: Path,
    neg_config: Config,
    data_config: Config,
    reader: Mcd64a1Reader | None = None,
    allow_short: bool = False,
) -> Build:
    """Check the catalogue, run the checks, accept, assign sets and folds. Writes nothing.

    Raises ValueError when the catalogue has faults, a row of a CONUS-only group outside CONUS
    included (`outside_conus_groups`). Shortfalls (a group under its target, the CONUS share
    under `conus_min_frac`) are returned in `problems`.
    """
    neg, data = neg_config.values, data_config.values
    catalogue_path = repo_path(cfg_value(neg, "catalogue"))
    catalogue = read_catalogue(catalogue_path)
    faults = catalogue_problems(catalogue, neg)
    if faults:
        raise ValueError("catalogue faults:\n  " + "\n  ".join(faults))
    scenes = catalogue_scenes(catalogue, neg, data)
    conus = region_flags(scenes, read_conus(root, data))
    faults = region_problems(scenes, conus, neg)
    if faults:
        raise ValueError("catalogue faults:\n  " + "\n  ".join(faults))
    by_id = {s.event_id: s for s in scenes}
    log, inherited, conus = run_checks(scenes, root, neg, data, reader, conus)

    unit_distance = float(cfg_value(neg, "assignment.unit_distance_m"))
    passed_ids = sorted(log["id"][log["reason"].isna()])
    conflicts = resolve_fold_conflicts(
        [by_id[i] for i in passed_ids],
        {i: f for i, f in inherited.items() if i in set(passed_ids)},
        unit_distance,
    )
    for event_id, reason in conflicts.items():
        log.loc[log["id"] == event_id, "reason"] = reason
        log.loc[log["id"] == event_id, "n02"] = REJECT
    passed = log[log["reason"].isna()][["id", "scene_group", "conus"]]
    shortfalls = candidate_shortfalls(catalogue, neg)
    chosen = select_scenes(passed, neg)
    units = scene_units([by_id[i] for i in chosen], unit_distance)
    selected = pd.DataFrame(
        {
            "id": chosen,
            "scene_group": [by_id[i].scene_group for i in chosen],
            "unit": [units[i] for i in chosen],
            "inherited_fold": pd.array([inherited.get(i) for i in chosen], dtype="Int64"),
        }
    )
    assigned, assign_log = assign_sets_and_folds(selected, neg)
    report_lines, over_cap = assignment_report(assigned, neg)
    assign_log += [{"kind": "assignment", "reason": line} for line in report_lines]
    assigned = assigned.set_index("id")

    log["decision"] = [
        ACCEPTED if i in assigned.index else (RESERVE if pd.isna(r) else REJECTED)
        for i, r in zip(log["id"], log["reason"], strict=True)
    ]
    log["set"] = [assigned["set"].get(i) for i in log["id"]]
    log["fold"] = pd.array([assigned["fold"].get(i) for i in log["id"]], dtype="Int64")
    log["unit"] = [assigned["unit"].get(i) for i in log["id"]]

    problems: list[str] = list(shortfalls) + over_cap
    for group in sorted(group_kinds(neg)):
        have = int((assigned["scene_group"] == group).sum())
        if have < accepted_target(group, neg):
            problems.append(
                f"scene group {group}: {have} accepted, target {accepted_target(group, neg)}"
            )
    share = float(np.mean([conus[i] for i in assigned.index])) if len(assigned) else 0.0
    if share < float(cfg_value(neg, "conus_min_frac")):
        problems.append(f"CONUS share {share:.3f} is under conus_min_frac {neg['conus_min_frac']}")

    side = float(cfg_value(neg, "core_side_m"))
    records, grid_rows, geoms = [], [], []
    for event_id in assigned.index:
        scene = by_id[event_id]
        row = assigned.loc[event_id]
        records.append(
            {
                "Event_ID": event_id,
                "scene_group": scene.scene_group,
                "kind": scene.kind,
                "set": row["set"],
                "fold": row["fold"],
                "unit": row["unit"],
                "epsg": scene.epsg,
                "t0": scene.t0,
                "t1": scene.t1,
                "lon": scene.lon,
                "lat": scene.lat,
                "conus": bool(conus[event_id]),
                "inherited_fold": event_id in inherited,
                "n01_sources": str(log.loc[log["id"] == event_id, "n01_covered_by"].iloc[0]),
            }
        )
        dense = scene.square.segmentize(side / 4.0)
        geoms.append(
            shapely.transform(
                dense,
                lambda xy, e=scene.epsg: np.column_stack(
                    transformer(f"EPSG:{e}", WGS84).transform(*xy.T)
                ),
            )
        )
        g = scene.grid
        grid_rows.append(
            {
                "Event_ID": event_id,
                "aoi_src": AOI_SRC,
                "epsg": g.epsg,
                "x0": g.x0,
                "y1": g.y1,
                "height": g.height,
                "width": g.width,
                "res_m": g.res_m,
            }
        )
    frame = pd.DataFrame(records, columns=[c for c in TABLE_COLUMNS if c != "geometry"])
    frame["fold"] = pd.array(frame["fold"], dtype="Int64")
    table = gpd.GeoDataFrame(frame, geometry=gpd.GeoSeries(geoms, crs=WGS84), crs=WGS84)
    grids = pd.DataFrame(grid_rows, columns=GRID_COLUMNS)

    options = [{"kind": "build", "id": "allow_short", "reason": str(bool(allow_short)).lower()}]
    log_rows = log.to_dict("records") + assign_log + options
    log_rows += source_rows(root, neg_config, data_config)
    keys = [key for row in log_rows for key in row]
    log_frame = pd.DataFrame(log_rows).reindex(columns=list(dict.fromkeys([*LOG_COLUMNS, *keys])))
    stage_list = sorted(assigned.index)
    return Build(table, grids, log_frame, stage_list, problems)


def source_rows(root: Path, neg_config: Config, data_config: Config) -> list[dict[str, Any]]:
    """Log rows of kind "source": every input file with its SHA-256."""
    neg, data = neg_config.values, data_config.values
    files = {
        "negatives_config": neg_config.path,
        "data_config": data_config.path,
        "catalogue": repo_path(cfg_value(neg, "catalogue")),
        "fire_grids": root / "grids" / folds_module.GRIDS_FILE,
        "fire_splits": root / "splits" / folds_module.SPLITS_FILE,
        "fire_folds": root / "splits" / folds_module.FOLDS_FILE,
        "mtbs_all": root / str(cfg_value(data, "sources.mtbs_all_5070")),
    }
    rows = []
    for name, path in files.items():
        if path.is_file():
            rows.append(
                {"kind": "source", "id": name, "file": path.name, "sha256": file_sha256(path)}
            )
        else:
            rows.append({"kind": "source", "id": name, "file": path.name, "sha256": None})
    return rows


# ---------------------------------------------------------------- outputs


def write_outputs(
    root: Path, neg: dict[str, Any], result: Build, table_too: bool
) -> dict[str, Path]:
    """Write the log, and with `table_too` the table, the grids and the stage list. Each file
    is read back: CRS, columns, row count and ids must equal what was written. Without
    `table_too`, a table, grids file or stage list of an earlier build is removed, so that no
    stale table is staged next to the new log."""
    paths = output_paths(root, neg)
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    result.log.to_csv(paths["log"], index=False, lineterminator="\n")
    back = pd.read_csv(paths["log"], dtype=str)
    if list(back.columns) != list(result.log.columns) or len(back) != len(result.log):
        raise RuntimeError(f"{paths['log']}: columns or row count differ after writing")
    if not table_too:
        for name in ("table", "grids", "list"):
            if paths[name].is_file():
                paths[name].unlink()
                print(f"removed {name} of an earlier build: {paths[name]}")
        return {"log": paths["log"]}

    result.table.to_parquet(paths["table"], index=False)
    table = gpd.read_parquet(paths["table"])
    if table.crs is None or table.crs.to_epsg() != 4326:
        raise RuntimeError(f"{paths['table']}: CRS {table.crs} after writing, not EPSG:4326")
    if list(table.columns) != TABLE_COLUMNS or len(table) != len(result.table):
        raise RuntimeError(f"{paths['table']}: columns or row count differ after writing")
    if list(table["Event_ID"]) != list(result.table["Event_ID"]):
        raise RuntimeError(f"{paths['table']}: Event_ID differs after writing")

    result.grids.to_parquet(paths["grids"], index=False)
    grids = pd.read_parquet(paths["grids"])
    if list(grids.columns) != GRID_COLUMNS or not grids.equals(result.grids):
        raise RuntimeError(f"{paths['grids']}: content differs after writing")

    with open(paths["list"], "w", newline="\n") as handle:
        handle.write("".join(f"{event_id}\n" for event_id in result.stage_list))
    if paths["list"].read_text().split() != result.stage_list:
        raise RuntimeError(f"{paths['list']}: ids differ after writing")
    return paths


# ---------------------------------------------------------------- scene records and verify


def read_table(root: Path, neg: dict[str, Any]) -> gpd.GeoDataFrame:
    return gpd.read_parquet(output_paths(root, neg)["table"])


def scene_from_table_row(row: Any, neg: dict[str, Any], data: dict[str, Any]) -> Scene:
    """The scene of one table row, rebuilt from its centre and dates."""
    return make_scene(
        str(row["Event_ID"]),
        str(row["scene_group"]),
        float(row["lon"]),
        float(row["lat"]),
        pd.Timestamp(row["t0"]).date(),
        pd.Timestamp(row["t1"]).date(),
        neg,
        data,
    )


def grid_of_row(row: Any) -> Grid:
    """A Grid from a row of a grids table (metres, EPSG:<epsg>)."""
    return Grid(
        int(row["epsg"]),
        float(row["x0"]),
        float(row["y1"]),
        int(row["width"]),
        int(row["height"]),
        float(row["res_m"]),
    )


def stack_problems(
    folder: Path, scene: Scene, set_name: str, grid: Grid, data: dict[str, Any]
) -> list[str]:
    """Problems of one staged no-fire stack: meta.json fields, the grid of every raster (header
    only), and a label that is all `labels.unburned`, uint8, without nodata."""
    import json

    import rasterio

    problems: list[str] = []
    where = f"{folder.parent.name}/{folder.name}"
    try:
        meta = json.loads((folder / "meta.json").read_text())
    except (OSError, ValueError) as error:
        return [f"{where}: meta.json cannot be read ({type(error).__name__})"]
    want = {
        "Event_ID": scene.event_id,
        "split": set_name,
        "input_form": "negative",
        "scene_group": scene.scene_group,
        "t0": scene.t0.isoformat(),
        "t1": scene.t1.isoformat(),
        "epsg": grid.epsg,
        "affine": [grid.res_m, 0.0, grid.x0, 0.0, -grid.res_m, grid.y1],
        "shape": [grid.height, grid.width],
    }
    for key, value in want.items():
        if meta.get(key) != value:
            problems.append(f"{where}: meta.json {key} is {meta.get(key)!r}, not {value!r}")
    for path in sorted(folder.glob("*.tif")):
        with rasterio.open(path) as dataset:
            if dataset.crs is None or dataset.crs.to_epsg() != grid.epsg:
                problems.append(f"{where}/{path.name}: CRS {dataset.crs}")
            if tuple(dataset.transform)[:6] != tuple(grid.transform)[:6]:
                problems.append(f"{where}/{path.name}: not on the grid")
            if (dataset.height, dataset.width) != grid.shape:
                problems.append(f"{where}/{path.name}: shape {(dataset.height, dataset.width)}")
            if path.name == "label.tif":
                array = dataset.read()
                if array.dtype != np.uint8 or dataset.nodata is not None:
                    problems.append(
                        f"{where}/label.tif: dtype {array.dtype}, nodata {dataset.nodata}"
                    )
                if (array != int(cfg_value(data, "labels.unburned"))).any():
                    problems.append(f"{where}/label.tif: a pixel is not unburned")
    if not (folder / "label.tif").is_file():
        problems.append(f"{where}: no label.tif")
    return problems


def forbidden_text(base: Path) -> list[str]:
    """Text files under `base` that hold a URL or a signature."""
    found = []
    for path in sorted(base.rglob("*")):
        if path.is_file() and path.suffix in TEXT_SUFFIXES and not path.name.startswith("._"):
            text = path.read_text(errors="replace")
            if any(bad in text for bad in FORBIDDEN):
                found.append(f"{path.relative_to(base)}: holds a URL or a signature")
    return found


def verify(
    root: Path, neg_config: Config, data_config: Config, only: set[str] | None = None
) -> tuple[list[str], pd.DataFrame, list[str]]:
    """Check the outputs and the staged stacks. Returns (problems, staged counts per group
    and set, report lines).

    A problem fails the check: a table, grids file or list that is wrong; a scene of the list
    with neither a stack with `.complete` nor a rejection row; a stack that disagrees with the
    table or the grid; an R06 row; a group above its cap; a text file with a URL. A group under
    its target, or a CONUS share under `conus_min_frac`, is a report line, not a problem: the
    build writes a table with such a shortfall only with `--allow-short`, which the log records
    (row of kind "build"). With `only` (Event_IDs of the table), the stacks and rejection rows
    are checked for those scenes only (a staging trial); the table checks cover the whole table.
    """
    import json

    neg, data = neg_config.values, data_config.values
    paths = output_paths(root, neg)
    base = neg_root(root, neg)
    problems: list[str] = []
    report: list[str] = []
    for name, path in paths.items():
        if not path.is_file():
            problems.append(f"{name} {path} does not exist")
    if problems:
        return problems, pd.DataFrame(), report
    log = pd.read_csv(paths["log"], dtype=str)
    built = log[log["kind"] == "build"]
    for _, row in built.iterrows():
        report.append(f"build option {row['id']}: {row['reason']}")
    table = gpd.read_parquet(paths["table"])
    if table.crs is None or table.crs.to_epsg() != 4326:
        problems.append(f"table CRS is {table.crs}, not EPSG:4326")
    if list(table.columns) != TABLE_COLUMNS:
        problems.append(f"table columns are {list(table.columns)}")
        return problems, pd.DataFrame(), report
    if not table["Event_ID"].is_unique:
        problems.append("table: Event_ID is not unique")
    sets = cfg_value(neg, "sets")
    k = int(cfg_value(neg, "assignment.folds"))
    dev = table["set"] == sets["dev"]
    if not table["set"].isin([sets["dev"], sets["holdout"]]).all():
        problems.append("table: a set is not neg_dev or neg_test")
    if (
        table.loc[dev, "fold"].isna().any()
        or not table.loc[dev, "fold"].dropna().between(0, k - 1).all()
    ):
        problems.append(f"table: a neg_dev scene has no fold in 0 to {k - 1}")
    if table.loc[~dev, "fold"].notna().any():
        problems.append("table: a neg_test scene has a fold")

    grids = pd.read_parquet(paths["grids"]).set_index("Event_ID")
    if sorted(grids.index) != sorted(table["Event_ID"]):
        problems.append("grids: the ids differ from the table")
    stage_list = paths["list"].read_text().split()
    if sorted(stage_list) != sorted(table["Event_ID"]):
        problems.append("stage list: the ids differ from the table")

    scenes = {}
    for _, row in table.iterrows():
        scene = scene_from_table_row(row, neg, data)
        scenes[scene.event_id] = scene
        if scene.epsg != int(row["epsg"]):
            problems.append(f"{scene.event_id}: epsg {row['epsg']} is not the zone of its centre")
        if scene.event_id in grids.index and grid_of_row(grids.loc[scene.event_id]) != scene.grid:
            problems.append(f"{scene.event_id}: the grid differs from the grid rule")
        n04 = check_n04(scene, neg)
        if n04:
            problems.append(f"{scene.event_id}: {n04}")

    fires = read_fire_aois(root, data)
    for event_id, scene in sorted(scenes.items()):
        n02 = check_n02(scene, fires, neg)
        row = table[table["Event_ID"] == event_id].iloc[0]
        if n02["n02"] == REJECT:
            problems.append(f"{event_id}: {n02['reason']} (fire tables changed after the build?)")
        elif n02["n02"] == INHERIT and (
            row["set"] != sets["dev"] or int(row["fold"]) != int(n02["n02_fold"])
        ):
            problems.append(f"{event_id}: must be neg_dev in fold {n02['n02_fold']} (N02)")

    unit_distance = float(cfg_value(neg, "assignment.unit_distance_m"))
    units = scene_units(list(scenes.values()), unit_distance)
    key = {
        e: (r["set"], None if pd.isna(r["fold"]) else int(r["fold"]))
        for e, r in table.set_index("Event_ID").iterrows()
    }
    for unit in set(units.values()):
        members = [e for e, u in units.items() if u == unit]
        if len({key[e] for e in members}) > 1:
            problems.append(
                f"unit {unit}: scenes closer than {unit_distance:.0f} m differ in set or fold"
            )

    for group in sorted(group_kinds(neg)):
        have = int((table["scene_group"] == group).sum())
        target, cap = accepted_target(group, neg), candidate_minimum(group, neg)
        if have > cap:
            problems.append(f"scene group {group}: {have} scenes in the table, cap {cap}")
        elif have < target:
            report.append(f"scene group {group}: {have} scenes in the table, under target {target}")
    allowed = outside_conus_groups(neg)
    outside = table[~table["conus"].astype(bool) & ~table["scene_group"].isin(sorted(allowed))]
    for event_id, group in zip(outside["Event_ID"], outside["scene_group"], strict=True):
        problems.append(f"{event_id}: scene group {group} is CONUS only, the scene is not")
    share = float(table["conus"].mean()) if len(table) else 0.0
    report.append(f"CONUS share of the table: {share:.3f} (conus_min_frac {neg['conus_min_frac']})")
    firms_only = int((table["n01_sources"].astype(str) == FIRMS_US).sum())
    report.append(f"scenes accepted on firms_us alone (N01): {firms_only} of {len(table)}")
    lines, over_cap = assignment_report(table, neg)
    report += lines
    problems += over_cap

    if only is not None:
        unknown = sorted(set(only) - set(scenes))
        if unknown:
            problems.append(f"list: {unknown} are not scenes of the table")
    rejections = base / "qa" / "rejections"
    staged: dict[str, str] = {}
    for _, row in table.iterrows():
        event_id = str(row["Event_ID"])
        if only is not None and event_id not in only:
            continue
        folder = base / "stacks" / str(row["set"]) / event_id
        complete = (folder / ".complete").is_file()
        rejected = (rejections / f"{event_id}.json").is_file()
        if complete and rejected:
            problems.append(f"{event_id}: conflict, a stack with .complete and a rejection row")
        elif complete:
            staged[event_id] = "staged"
            problems += stack_problems(
                folder, scenes[event_id], str(row["set"]), grid_of_row(grids.loc[event_id]), data
            )
        elif rejected:
            record = json.loads((rejections / f"{event_id}.json").read_text())
            staged[event_id] = str(record.get("code"))
            if record.get("code") == "R06":
                problems.append(f"{event_id}: R06 rejection (wrong affine or CRS)")
        else:
            problems.append(f"{event_id}: neither a stack with .complete nor a rejection row")
    for path in sorted(rejections.glob("*.json")) if rejections.is_dir() else []:
        if path.stem not in scenes and not path.name.startswith("._"):
            problems.append(f"qa/rejections/{path.name}: not a scene of the table")
    stacks = base / "stacks"
    if stacks.is_dir():
        for folder in sorted(p for p in stacks.glob("*/*") if p.is_dir()):
            if folder.name not in scenes and not folder.name.startswith("._"):
                problems.append(
                    f"stacks/{folder.parent.name}/{folder.name}: not a scene of the table"
                )
    problems += forbidden_text(base)

    checked = table if only is None else table[table["Event_ID"].isin(sorted(only))]
    frame = checked.set_index("Event_ID")[["scene_group", "set"]].copy()
    frame["outcome"] = [staged.get(e, "missing") for e in frame.index]
    counts = frame.groupby(["scene_group", "set", "outcome"]).size().unstack(fill_value=0)
    staged_per_group = frame[frame["outcome"] == "staged"].groupby("scene_group").size()
    for group in sorted(group_kinds(neg)):
        n_staged = int(staged_per_group.get(group, 0))
        target = accepted_target(group, neg)
        if only is None and n_staged < target:
            report.append(f"scene group {group}: {n_staged} staged, under target {target}")
    return problems, counts, report


# ---------------------------------------------------------------- command line


def load_data_config(neg_config: Config, given: str | None) -> Config:
    """The fire data config: `--data-config`, else the key `data_config` of the no-fire config."""
    path = given if given is not None else cfg_value(neg_config.values, "data_config")
    return load_config(repo_path(path))


def summary(result: Build) -> str:
    table = result.table
    lines = [f"{len(table)} scenes accepted; {int(table['conus'].sum())} in CONUS"]
    counts = (
        result.log[result.log["kind"] == "candidate"].groupby(["scene_group", "decision"]).size()
    )
    lines.append(counts.unstack(fill_value=0).to_string())
    if len(table):
        lines.append(table.groupby(["set", "fold"], dropna=False).size().to_string())
        firms_only = int((table["n01_sources"].astype(str) == FIRMS_US).sum())
        lines.append(f"scenes accepted on firms_us alone (N01): {firms_only} of {len(table)}")
    assignment = result.log[result.log["kind"] == "assignment"]["reason"]
    lines += [f"report: {line}" for line in assignment]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build or verify the no-fire scene table.")
    parser.add_argument("--root", default=None, help="data root; default: BURNMAP_DATA")
    parser.add_argument("--config", required=True, help="configs/negatives_v1.yaml")
    parser.add_argument("--data-config", default=None, help="default: data_config of --config")
    parser.add_argument("--verify", action="store_true", help="check the outputs and the stacks")
    parser.add_argument(
        "--list",
        default=None,
        help="with --verify: check the stacks of the Event_IDs in this file only (a path "
        "relative to the no-fire sub-root, for example lists/trial_neg.txt)",
    )
    parser.add_argument(
        "--allow-short",
        action="store_true",
        help="write the table even when a group is under its target or CONUS is under its share",
    )
    args = parser.parse_args(argv)
    root = data_root(args.root)
    neg_config = load_config(repo_path(args.config))
    data_config = load_data_config(neg_config, args.data_config)
    if args.verify:
        only = None
        if args.list is not None:
            list_path = Path(args.list)
            if not list_path.is_absolute():
                list_path = neg_root(root, neg_config.values) / list_path
            only = set(list_path.read_text().split())
        problems, counts, report = verify(root, neg_config, data_config, only)
        if not counts.empty:
            print(counts.to_string())
            print(counts.groupby(level="set").sum().to_string())
        for line in report:
            print(f"report: {line}")
        for problem in problems:
            print(f"problem: {problem}")
        print(f"{len(problems)} problems")
        return 1 if problems else 0

    try:
        result = build(root, neg_config, data_config, allow_short=args.allow_short)
    except (RuntimeError, ValueError) as error:
        print(f"build failed: {error}")
        print("no table, grids or stage list was written")
        return 1
    if RETRIES:
        print(f"{len(RETRIES)} remote reads were retried")
    write_table = not result.problems or args.allow_short
    paths = write_outputs(root, neg_config.values, result, write_table)
    print(summary(result))
    for problem in result.problems:
        print(f"problem: {problem}")
    for name, path in paths.items():
        print(f"wrote {name}: {path}")
    if result.problems and not args.allow_short:
        print("the table was not written; add candidates to the catalogue or give --allow-short")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
