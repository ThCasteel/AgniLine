"""Pool, sample, clusters and splits.

    uv run python -m burnmap.data.pool --root "$DATA" --config configs/data_v1.yaml

Inputs: `raw/mtbs/mtbs_5070.gpkg` (all MTBS perimeters, portal field names, EPSG:5070; made
by `burnmap.data.register --convert`) and the EPA Level III ecoregions. The sample is the
stratified draw from the pool (`pool.ignition`, 2018-2024) plus a census of every qualifying
fire with ignition in `pool.census_ignition` (2025-2026): these bring Sentinel-2C images.
`sample.target` is above every stratum size, so the draw takes every pool fire. Fires with
ignition in `splits.holdout_years` (2022) are the validation set (split
`splits.holdout_split`); every other fire is a development fire (split `train`).
Clusters join fires closer than 2 * `clusters.buffer_m` or with intersecting AOIs (fire grids).
Outputs:
`pool/pool_v1.gpkg`, `pool/pool_log_v1.csv`, `pool/distribution_v1.csv`,
`pool/distribution_v1.png`, `pool/distribution_dims_v1.csv`, `splits/splits_v1.parquet`
(GeoParquet, EPSG:5070, geometry = fire perimeter) and its `.sha256`.

`pool_v1.gpkg` also holds the GACC (`distribution.gacc_field`, by largest overlap with
`sources.gacc`; missing when a fire touches no GACC polygon), `gacc_frac` and `l3_frac`
(overlap area / whole fire area, EPSG:5070). These three columns never enter the splits table.

All vector work across fires is in EPSG:5070 (metres, equal-area). Every random draw uses
the config seed with a hash of the stratum or group name, on records sorted by `Event_ID`.
"""

import argparse
import datetime as dt
import hashlib
import math
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import shapely
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from shapely.geometry.base import BaseGeometry

from burnmap.config import data_root, load_config
from burnmap.data.grids import aoi_footprint, grid_for_geometry, reproject_geometry

SPLITS = ("train", "val", "cal", "test")
R_GEOMETRY, R_OUTSIDE, R_DEV = "R01", "R02", "R03"
DIMS_FILE = "distribution_dims_v1.csv"
DIMS_COLUMNS = ["dim", "value", "n", "acres", "n_census", "acres_census"]


def stable_int(text: str) -> int:
    """A stable 32-bit integer from a string, for seeding (first 8 hex digits of SHA-256)."""
    return int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)


def to_portal_names(frame: pd.DataFrame, cfg: dict[str, Any], source: str) -> pd.DataFrame:
    """Rename MTBS fields of schema `source` (portal or edw) to the portal names; parse dates."""
    mapping = cfg["schema"][source]
    missing = [name for name in mapping.values() if name not in frame.columns]
    if missing:
        raise ValueError(f"MTBS source lacks fields of schema {source!r}: {missing}")
    keep = list(mapping.values()) + (["geometry"] if "geometry" in frame.columns else [])
    out = frame[keep].rename(columns={v: k for k, v in mapping.items()})
    fmt = cfg["schema"]["ig_date_format"][source]
    raw = out["Ig_Date"].astype(str) if fmt else out["Ig_Date"]
    out["Ig_Date"] = pd.to_datetime(raw, format=fmt, errors="coerce").dt.date
    return out


def attribute_filter(
    mtbs: pd.DataFrame, cfg: dict[str, Any], window: str = "ignition"
) -> tuple[pd.Series, list[dict]]:
    """Pool filter on attributes. Returns (boolean mask, log rows with the count per step).

    `window` names the ignition window in `cfg["pool"]`: `ignition` for the sampled pool,
    `census_ignition` for the census of recent fires.
    """
    pool = cfg["pool"]
    start, end = (dt.date.fromisoformat(d) for d in pool[window])
    steps = [
        ("incid_type", mtbs["Incid_Type"].isin(pool["incid_type"])),
        ("asmnt_type", mtbs["Asmnt_Type"].isin(pool["asmnt_type"])),
        ("pre_id", mtbs["Pre_ID"].fillna("").astype(str).str.strip() != ""),
        ("ignition", mtbs["Ig_Date"].apply(lambda d: pd.notna(d) and start <= d <= end)),
        ("min_acres", mtbs["BurnBndAc"] >= float(pool["min_acres"])),
    ]
    mask = pd.Series(True, index=mtbs.index)
    log = [{"step": "mtbs_records", "kept": int(len(mtbs)), "code": ""}]
    for name, condition in steps:
        mask &= condition.astype(bool)
        log.append({"step": name, "kept": int(mask.sum()), "code": ""})
    return mask, log


def largest_overlap(fires: gpd.GeoDataFrame, units: gpd.GeoDataFrame, field: str) -> pd.DataFrame:
    """For each fire, the unit (dissolved by `field`) with the largest overlap of the whole fire.

    Both layers are in EPSG:5070. Returns a frame indexed by `Event_ID` with `field` and
    `frac` (overlap area / fire area). Fires that touch no unit are absent.
    """
    dissolved = units[[field, "geometry"]].dissolve(by=field, as_index=False)
    pieces = gpd.overlay(
        fires[["Event_ID", "geometry"]], dissolved, how="intersection", keep_geom_type=True
    )
    pieces["overlap_m2"] = pieces.geometry.area
    area = pieces.groupby(["Event_ID", field], as_index=False)["overlap_m2"].sum()
    area = area.sort_values(["Event_ID", "overlap_m2", field], ascending=[True, False, True])
    best = area.drop_duplicates("Event_ID").set_index("Event_ID")
    fire_area = fires.set_index("Event_ID").geometry.area
    best["frac"] = best["overlap_m2"] / fire_area.reindex(best.index)
    return best[[field, "frac"]]


def _polygon_parts(geom: BaseGeometry | None) -> BaseGeometry:
    """The polygonal part of a geometry (make_valid can add lines or points); empty if none."""
    if geom is None:
        return shapely.MultiPolygon()
    if geom.geom_type in ("Polygon", "MultiPolygon"):
        return geom
    parts = [p for p in shapely.get_parts(geom) if p.geom_type in ("Polygon", "MultiPolygon")]
    return shapely.union_all(parts) if parts else shapely.MultiPolygon()


def read_gacc(root: Path, cfg: dict[str, Any]) -> gpd.GeoDataFrame:
    """GACC polygons of `sources.gacc` in `conventions.vector_crs` (EPSG:5070), made valid.

    Read with pyogrio in the CRS of the file (EPSG:4326 for the GeoJSON), reprojected to
    EPSG:5070 and then made valid, so that areas are measured in metres on an equal-area CRS.
    Only the field `distribution.gacc_field` is kept; empty polygons are dropped.
    """
    crs = cfg["conventions"]["vector_crs"]
    field = cfg["distribution"]["gacc_field"]
    path = root / cfg["sources"]["gacc"]
    layer = pyogrio.read_dataframe(path, columns=[field])
    if layer.crs is None:
        raise ValueError(f"{path}: the GACC layer has no CRS")
    layer = layer.to_crs(crs)
    fixed = [_polygon_parts(g) for g in shapely.make_valid(layer.geometry.to_numpy())]
    layer = layer.set_geometry(gpd.GeoSeries(fixed, index=layer.index, crs=crs))
    return layer[~layer.geometry.is_empty].reset_index(drop=True)


def gacc_attribute(fires: gpd.GeoDataFrame, gacc: gpd.GeoDataFrame, field: str) -> pd.DataFrame:
    """GACC of each fire by largest overlap: a left join that never drops a fire.

    Both layers are in EPSG:5070. Returns a frame indexed by `Event_ID` in the order of
    `fires`, with `field` and `gacc_frac` (overlap area / whole fire area); both are missing
    for a fire that touches no GACC polygon.
    """
    best = largest_overlap(fires, gacc, field)
    out = best.reindex(pd.Index(fires["Event_ID"], name="Event_ID"))
    return out.rename(columns={"frac": "gacc_frac"})


def size_class_labels(edges: list[float]) -> list[str]:
    """Labels of the size classes: "500-1000", ..., and "100000+" for the last, open class."""
    text = [str(int(e)) if float(e).is_integer() else str(e) for e in edges]
    return [f"{a}-{b}" for a, b in zip(text[:-1], text[1:], strict=True)] + [f"{text[-1]}+"]


def size_classes(acres: pd.Series, edges: list[float]) -> pd.Series:
    """Size class of each fire from its acres; classes are left-closed and the last is open.

    Raises when a fire has no acres or lies below the first edge (the pool starts there).
    """
    bounds = np.asarray([float(e) for e in edges])
    if len(bounds) < 1 or (np.diff(bounds) <= 0).any():
        raise ValueError(f"size class edges must increase: {list(edges)}")
    values = acres.to_numpy(dtype=float)
    if np.isnan(values).any() or (values < bounds[0]).any():
        raise ValueError(f"{int((~(values >= bounds[0])).sum())} fires below {bounds[0]} acres")
    index = np.searchsorted(bounds, values, side="right") - 1
    labels = size_class_labels(list(edges))
    return pd.Series([labels[i] for i in index], index=acres.index, dtype=object)


def dim_values(fires: pd.DataFrame, dim: str, cfg: dict[str, Any]) -> pd.Series:
    """Value of distribution dimension `dim` for each fire, as text; missing stays missing.

    `year` is the ignition year, `size_class` the class of `BurnBndAc` (acres) with the edges
    `distribution.size_class_edges_ac`; any other dimension is a column of `fires`.
    """
    if dim == "year":
        return fires["Ig_Date"].map(lambda d: str(pd.Timestamp(d).year)).astype(object)
    if dim == "size_class":
        return size_classes(fires["BurnBndAc"], cfg["distribution"]["size_class_edges_ac"])
    if dim in fires.columns:
        return fires[dim].map(lambda v: None if pd.isna(v) else str(v)).astype(object)
    raise ValueError(f"distribution dimension {dim!r} is not a column, year or size_class")


def distribution_dims(
    pool: pd.DataFrame, census: pd.DataFrame, cfg: dict[str, Any]
) -> pd.DataFrame:
    """Long table of fire counts and acres by each of `distribution.dims`.

    Columns `DIMS_COLUMNS`: `n` and `acres` for the pool (ignition in `pool.ignition`),
    `n_census` and `acres_census` for the census fires. Acres are the MTBS attribute
    `BurnBndAc`. A missing value (a fire without a GACC) is its own row with an empty `value`,
    so the counts of every dimension add up to the pool and the census. Rows of a dimension are
    sorted by value (size classes in edge order), missing last.
    """
    labels = size_class_labels(list(cfg["distribution"]["size_class_edges_ac"]))
    tables = []
    for dim in cfg["distribution"]["dims"]:
        parts = []
        for is_census, fires in ((False, pool), (True, census)):
            parts.append(
                pd.DataFrame(
                    {
                        "value": dim_values(fires, dim, cfg).to_numpy(dtype=object),
                        "acres": fires["BurnBndAc"].to_numpy(dtype=float),
                        "census": is_census,
                    }
                )
            )
        both = pd.concat(parts, ignore_index=True)
        census_rows = both["census"].to_numpy(dtype=bool)
        both["n"] = (~census_rows).astype(int)
        both["n_census"] = census_rows.astype(int)
        both["acres_pool"] = np.where(census_rows, 0.0, both["acres"].to_numpy(dtype=float))
        both["acres_census"] = np.where(census_rows, both["acres"].to_numpy(dtype=float), 0.0)
        table = (
            both.groupby("value", dropna=False, sort=False)
            .agg(
                n=("n", "sum"),
                acres=("acres_pool", "sum"),
                n_census=("n_census", "sum"),
                acres_census=("acres_census", "sum"),
            )
            .reset_index()
        )
        values = [None if pd.isna(v) else str(v) for v in table["value"]]
        table["value"] = pd.Series(values, dtype=object)
        keys = [
            (1, 0, "") if v is None else (0, labels.index(v) if dim == "size_class" else 0, v)
            for v in values
        ]
        table = table.iloc[sorted(range(len(table)), key=keys.__getitem__)]
        table = table.reset_index(drop=True)
        table.insert(0, "dim", dim)
        tables.append(table)
    out = pd.concat(tables, ignore_index=True)[DIMS_COLUMNS]
    out[["n", "n_census"]] = out[["n", "n_census"]].astype("int64")
    out[["acres", "acres_census"]] = out[["acres", "acres_census"]].astype("float64")
    return out


def level1_code(level2: str) -> str:
    """Level I is the prefix of the Level II code ("6.2" -> "6")."""
    return str(level2).split(".")[0]


def allocate(counts: dict[str, int], sample_cfg: dict[str, Any]) -> dict[str, int]:
    """n_h = min(N_h, max(floor_value, round(target * sqrt(N_h) / sum_j sqrt(N_j))))."""
    total_root = sum(math.sqrt(n) for n in counts.values())
    out = {}
    for stratum, n in counts.items():
        share = round(float(sample_cfg["target"]) * math.sqrt(n) / total_root) if total_root else 0
        out[stratum] = min(n, max(int(sample_cfg["floor"]), share))
    return out


def draw_sample(pool: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Draw ceil((1 + reserve) * n_h) fires per stratum, capped at N_h.

    Returns the drawn rows with `n_h`, `N_h`, `draw_rank` (0-based order of the draw) and
    `reserve` (True for the fires beyond n_h).
    """
    stratum_field = cfg["strata"]["level2"]
    counts = pool[stratum_field].value_counts().to_dict()
    n_h = allocate(counts, cfg["sample"])
    parts = []
    for stratum in sorted(counts):
        rows = pool[pool[stratum_field] == stratum].sort_values("Event_ID")
        n_draw = min(counts[stratum], math.ceil((1.0 + cfg["sample"]["reserve"]) * n_h[stratum]))
        rng = np.random.default_rng([int(cfg["seed"]), stable_int(f"sample:{stratum}")])
        order = rng.permutation(len(rows))[:n_draw]
        drawn = rows.iloc[order].copy()
        drawn["draw_rank"] = np.arange(n_draw)
        drawn["reserve"] = drawn["draw_rank"] >= n_h[stratum]
        drawn["n_h"], drawn["N_h"] = n_h[stratum], counts[stratum]
        drawn["design"] = "sample"
        parts.append(drawn)
    return pd.concat(parts).sort_values("Event_ID")


def add_census(sample: pd.DataFrame, census: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Add every census fire to the drawn sample. The draw itself does not change.

    A census fire is taken with probability 1: `design` = "census", `n_h` = `N_h` = the number
    of census fires of its stratum, `draw_rank` = -1 and `reserve` = False.
    """
    stratum_field = cfg["strata"]["level2"]
    overlap = set(sample["Event_ID"]) & set(census["Event_ID"])
    if overlap:
        raise ValueError(f"{len(overlap)} fires are both drawn and census fires")
    extra = census.sort_values("Event_ID").copy()
    counts = extra[stratum_field].map(extra[stratum_field].value_counts())
    extra["n_h"] = counts.astype(int)
    extra["N_h"] = counts.astype(int)
    extra["draw_rank"] = -1
    extra["reserve"] = False
    extra["design"] = "census"
    return pd.concat([sample, extra]).sort_values("Event_ID")


def aoi_footprints(fires: gpd.GeoDataFrame, cfg: dict[str, Any]) -> gpd.GeoSeries:
    """AOI of each fire in `conventions.vector_crs` (EPSG:5070), indexed by `Event_ID`.

    The AOI is the fire grid, built from the perimeter exactly as `burnmap.data.grids` builds
    `grids_v1.parquet`: the envelope in the fire UTM CRS, buffered by `grid.aoi_buffer_m`
    (metres) and snapped outward to `grid.res_m`.
    """
    crs = cfg["conventions"]["vector_crs"]
    res = float(cfg["grid"]["res_m"])
    buffer_m = float(cfg["grid"]["aoi_buffer_m"])
    base = int(cfg["conventions"]["utm_epsg_base"])
    src = str(fires.crs)
    shapes = [
        aoi_footprint(grid_for_geometry(geom, src, res, buffer_m, base), crs)
        for geom in fires.geometry
    ]
    return gpd.GeoSeries(shapes, index=pd.Index(fires["Event_ID"], name="Event_ID"), crs=crs)


def cluster_ids(
    fires: gpd.GeoDataFrame, buffer_m: float, aoi: gpd.GeoSeries | None = None
) -> pd.Series:
    """Cluster = connected component of fires joined when close or when their AOIs intersect.

    Two fires are joined when their perimeters are at most 2 * `buffer_m` apart (exact
    distance in EPSG:5070 metres; the same as "their `buffer_m` buffers intersect", without
    the polygon approximation of a buffer) or, when `aoi` is given (one footprint per fire,
    indexed by `Event_ID`, EPSG:5070), when their AOIs intersect, so that no image pixel is
    shared by fires of two clusters. The cluster ID is the smallest `Event_ID` in the component.
    """
    ordered = fires.sort_values("Event_ID").reset_index(drop=True)
    geoms = ordered.geometry.to_numpy()
    left, right = shapely.STRtree(geoms).query(geoms, predicate="dwithin", distance=2.0 * buffer_m)
    if aoi is not None:
        if aoi.crs is None or fires.crs is None or aoi.crs.to_epsg() != fires.crs.to_epsg():
            raise ValueError(f"AOIs are in {aoi.crs}, fires in {fires.crs}")
        boxes = aoi.reindex(ordered["Event_ID"])
        if boxes.isna().any():
            raise ValueError(f"{int(boxes.isna().sum())} fires have no AOI")
        boxes = boxes.to_numpy()
        more_left, more_right = shapely.STRtree(boxes).query(boxes, predicate="intersects")
        left = np.concatenate([left, more_left])
        right = np.concatenate([right, more_right])
    n = len(ordered)
    graph = coo_matrix((np.ones(len(left), dtype=np.int8), (left, right)), shape=(n, n))
    _, component = connected_components(graph, directed=False)
    ids = ordered["Event_ID"].to_numpy()
    first = pd.Series(ids).groupby(component).min()
    return pd.Series(first.reindex(component).to_numpy(), index=ids, name="cluster")


def split_groups(
    fires: pd.DataFrame, cfg: dict[str, Any]
) -> tuple[pd.Series, pd.Series, list[dict[str, Any]]]:
    """Give each cluster its stratum and its split group.

    A cluster takes the Level II code that most of its fires have (ties: the smallest code).
    A stratum with fewer than `min_clusters` clusters is pooled with the other small strata of
    the same Level I code. Returns (cluster -> stratum, cluster -> group, log rows).
    """
    field = cfg["strata"]["level2"]
    counted = fires.groupby(["cluster", field]).size().reset_index(name="n")
    counted = counted.sort_values(["cluster", "n", field], ascending=[True, False, True])
    stratum = counted.drop_duplicates("cluster").set_index("cluster")[field]
    per_stratum = stratum.value_counts()
    small = set(per_stratum[per_stratum < int(cfg["splits"]["min_clusters"])].index)
    group = stratum.map(lambda s: f"L1:{level1_code(s)}" if s in small else f"L2:{s}")
    log = [
        {
            "step": "split_pooling",
            "stratum": s,
            "clusters": int(per_stratum[s]),
            "group": f"L1:{level1_code(s)}",
        }
        for s in sorted(small)
    ]
    return stratum, group, log


def assign_splits(
    fires: pd.DataFrame, cfg: dict[str, Any]
) -> tuple[pd.Series, list[dict[str, Any]]]:
    """Assign every cluster to one split, by group, near the shares of `splits.fractions`.

    In each group the clusters are ordered largest first (ties: a seeded permutation of the
    sorted cluster IDs). Each cluster goes to the split that is furthest below its target
    number of fires; ties go to train, test, cal, val in that order. Large clusters thus land
    where the target is large. A group that ends without a fire in a calibration or test split
    whose target fraction is above 0 is logged as an exception. With `splits.fractions` =
    train 1.0 every cluster goes to train, and `apply_holdout_years` then sets the
    validation fires.
    Returns (cluster -> split, log rows).
    """
    share = {s: Fraction(str(f)) for s, f in cfg["splits"]["fractions"].items()}
    _, group, log = split_groups(fires, cfg)
    size = fires.groupby("cluster").size()
    priority = ["train", "test", "cal", "val"]
    out: dict[str, str] = {}
    for name in sorted(group.unique()):
        clusters = sorted(group.index[group == name])
        rng = np.random.default_rng([int(cfg["seed"]), stable_int(f"split:{name}")])
        clusters = [clusters[i] for i in rng.permutation(len(clusters))]
        clusters = sorted(clusters, key=lambda c: -int(size[c]))  # stable: keeps the permutation
        total = int(size.reindex(clusters).sum())
        have = dict.fromkeys(SPLITS, 0)
        for cluster in clusters:
            # Exact arithmetic: rounding must not decide ties (0.6*6 - 3 < 0.1*6 in floats).
            deficit = {s: share[s] * total - have[s] for s in SPLITS}
            choice = max(priority, key=lambda s: (deficit[s], -priority.index(s)))
            out[cluster] = choice
            have[choice] += int(size[cluster])
        if any(share[s] > 0 and not have[s] for s in ("cal", "test")):
            log.append(
                {
                    "step": "split_exception",
                    "group": name,
                    "clusters": len(clusters),
                    "fires": total,
                }
            )
    return pd.Series(out, name="split"), log


def ignition_years(fires: pd.DataFrame) -> pd.Series:
    """Ignition year of each fire (int), from `Ig_Date` (a date or a timestamp)."""
    return fires["Ig_Date"].map(lambda d: pd.Timestamp(d).year).astype(int)


def apply_holdout_years(fires: pd.DataFrame, split: pd.Series, cfg: dict[str, Any]) -> pd.Series:
    """Give every fire of a hold-out year the hold-out split.

    `split` is the split of each row of `fires` from the cluster rule, aligned by position.
    A fire whose ignition year is in `splits.holdout_years` gets `splits.holdout_split`: it is
    a validation fire, and training and gate code never read it. The rule is by fire, not by
    cluster, so a cluster can hold fires of two splits; a hold-out fire can lie near a
    development fire of another year. Returns the new split values, with the index of `fires`.
    """
    years = {int(y) for y in cfg["splits"]["holdout_years"]}
    held = ignition_years(fires).isin(years).to_numpy()
    out = pd.Series(np.asarray(split, dtype=object), index=fires.index, name="split")
    out[held] = str(cfg["splits"]["holdout_split"])
    return out


def dev_fire_geometries(
    root: Path, mtbs: gpd.GeoDataFrame, cfg: dict[str, Any]
) -> dict[str, BaseGeometry]:
    """Development fires in EPSG:5070: Pine Gulch by ID from MTBS, First Point from its AOI file."""
    crs = cfg["conventions"]["vector_crs"]
    out: dict[str, BaseGeometry] = {}
    pine = mtbs[mtbs["Event_ID"] == cfg["dev_fires"]["pine_gulch"]["event_id"]]
    if len(pine) != 1:
        raise ValueError(f"Pine Gulch: {len(pine)} MTBS records with its Event_ID")
    out["pine_gulch"] = pine.geometry.iloc[0]
    aoi = pyogrio.read_dataframe(root / cfg["dev_fires"]["first_point"]["aoi"])
    out["first_point"] = reproject_geometry(aoi.geometry.iloc[0], str(aoi.crs), crs)
    return out


def build(root: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    """Compute the pool, the sample and the splits. Writes nothing.

    `pool` and `census` carry the GACC, `gacc_frac` and `l3_frac` (pool_v1.gpkg only); these
    are added after the draw, so the sample (the splits table) never holds them.
    """
    crs = cfg["conventions"]["vector_crs"]
    strata = cfg["strata"]
    mtbs = gpd.read_file(root / cfg["sources"]["mtbs_5070"], engine="pyogrio")
    if str(mtbs.crs.to_epsg()) != crs.split(":")[1]:
        raise ValueError(f"mtbs_5070.gpkg is in {mtbs.crs}, not {crs}")
    if mtbs["Ig_Date"].dtype != object:
        mtbs["Ig_Date"] = pd.to_datetime(mtbs["Ig_Date"]).dt.date

    eco = pyogrio.read_dataframe(cfg["sources"]["eco_l3_vsi"].format(root=root)).to_crs(crs)
    dev = dev_fire_geometries(root, mtbs, cfg)
    dev_union = shapely.union_all(list(dev.values()))
    dev_m = float(cfg["pool"]["dev_exclusion_m"])  # exact distance, no polygon buffer

    def frame(window: str, prefix: str) -> tuple[gpd.GeoDataFrame, list[dict], pd.Series]:
        """Attribute filter, valid geometry, CONUS ecoregions and dev exclusion for one window.

        Returns (fires, log rows, Level III overlap fraction by `Event_ID`).
        """
        mask, log = attribute_filter(mtbs, cfg, window)
        log = [{**row, "step": prefix + row["step"]} for row in log]
        fires = mtbs[mask].copy()
        bad = fires.geometry.is_empty | ~fires.geometry.is_valid | fires.geometry.isna()
        step = prefix + "valid_geometry"
        log.append({"step": step, "kept": int((~bad).sum()), "code": R_GEOMETRY})
        fires = fires[~bad]
        level2 = largest_overlap(fires, eco, strata["level2"])
        level3 = largest_overlap(fires, eco, strata["level3"])
        fires = fires[fires["Event_ID"].isin(level2.index)].copy()
        step = prefix + "conus_ecoregion"
        log.append({"step": step, "kept": int(len(fires)), "code": R_OUTSIDE})
        fires[strata["level2"]] = level2[strata["level2"]].reindex(fires["Event_ID"]).to_numpy()
        fires["l2_frac"] = level2["frac"].reindex(fires["Event_ID"]).to_numpy()
        fires[strata["level3"]] = level3[strata["level3"]].reindex(fires["Event_ID"]).to_numpy()
        fires[strata["level1"]] = fires[strata["level2"]].map(level1_code)
        near = shapely.dwithin(fires.geometry.to_numpy(), dev_union, dev_m)
        fires = fires[~near].sort_values("Event_ID").reset_index(drop=True)
        log.append({"step": prefix + "dev_exclusion", "kept": int(len(fires)), "code": R_DEV})
        return fires, log, level3["frac"]

    pool, log, pool_l3_frac = frame("ignition", "")
    census, census_log, census_l3_frac = frame("census_ignition", "census_")
    log.extend(census_log)

    sample = add_census(draw_sample(pool, cfg), census, cfg)
    sample = gpd.GeoDataFrame(sample, geometry="geometry", crs=crs).reset_index(drop=True)
    aoi = aoi_footprints(sample, cfg)
    sample["cluster"] = (
        cluster_ids(sample, float(cfg["clusters"]["buffer_m"]), aoi)
        .reindex(sample["Event_ID"])
        .to_numpy()
    )
    split, split_log = assign_splits(sample, cfg)
    sample["split"] = apply_holdout_years(sample, sample["cluster"].map(split), cfg)
    cluster_stratum, group, _ = split_groups(sample, cfg)
    sample["split_group"] = sample["cluster"].map(group)
    centroid = sample.geometry.centroid.to_crs("EPSG:4326")
    base = int(cfg["conventions"]["utm_epsg_base"])
    sample["epsg"] = [base + int(math.floor((lon + 180.0) / 6.0)) + 1 for lon in centroid.x]
    log.extend({"kept": "", "code": "", **row} for row in split_log)

    # GACC and Level III fraction: pool_v1.gpkg only, added after the draw.
    gacc = read_gacc(root, cfg)
    gacc_field = cfg["distribution"]["gacc_field"]

    def with_attributes(fires: gpd.GeoDataFrame, l3_frac: pd.Series) -> gpd.GeoDataFrame:
        attrs = gacc_attribute(fires, gacc, gacc_field)
        out = fires.copy()
        out[gacc_field] = attrs[gacc_field].to_numpy()
        out["gacc_frac"] = attrs["gacc_frac"].to_numpy(dtype=float)
        out["l3_frac"] = l3_frac.reindex(fires["Event_ID"]).to_numpy(dtype=float)
        return out

    pool_out = with_attributes(pool, pool_l3_frac)
    census_out = with_attributes(census, census_l3_frac)

    distribution = (
        pool.groupby(strata["level2"])
        .size()
        .rename("N_h")
        .to_frame()
        .join(
            sample[sample["design"] == "sample"]
            .groupby(strata["level2"])
            .agg(n_h=("n_h", "first"), drawn=("Event_ID", "size"))
        )
        .join(
            sample[sample["design"] == "census"].groupby(strata["level2"]).size().rename("census")
        )
        .join(
            sample.pivot_table(
                index=strata["level2"], columns="split", values="Event_ID", aggfunc="size"
            )
        )
        .fillna(0)
        .astype(int)
        .reset_index()
    )
    return {
        "pool": pool_out,
        "census": census_out,
        "sample": sample,
        "log": pd.DataFrame(log),
        "distribution": distribution,
        "dims": distribution_dims(pool_out, census_out, cfg),
    }


def _check_dims_file(path: Path, dims: pd.DataFrame, n_pool: int, n_census: int) -> None:
    """Read `distribution_dims_v1.csv` back; raise when it differs from `dims` or the totals."""
    back = pd.read_csv(
        path, dtype={"dim": str, "value": str}, keep_default_na=False, na_values=[""]
    )
    if list(back.columns) != DIMS_COLUMNS or len(back) != len(dims):
        raise RuntimeError(f"{path}: columns or row count differ after writing")
    same_text = all(
        [None if pd.isna(v) else str(v) for v in back[c]]
        == [None if pd.isna(v) else str(v) for v in dims[c]]
        for c in ("dim", "value")
    )
    same_counts = all(
        np.array_equal(back[c].to_numpy(dtype=np.int64), dims[c].to_numpy(dtype=np.int64))
        for c in ("n", "n_census")
    )
    same_acres = all(
        np.allclose(back[c].to_numpy(dtype=float), dims[c].to_numpy(dtype=float), rtol=1e-12)
        for c in ("acres", "acres_census")
    )
    if not (same_text and same_counts and same_acres):
        raise RuntimeError(f"{path}: values differ after writing")
    totals = back.groupby("dim", sort=False)[["n", "n_census"]].sum()
    if not ((totals["n"] == n_pool) & (totals["n_census"] == n_census)).all():
        raise RuntimeError(f"{path}: a dimension does not add up to {n_pool} + {n_census} fires")


def write_outputs(root: Path, result: dict[str, Any], cfg: dict[str, Any]) -> None:
    """Write the pool outputs and read the tables back (pool, dims and splits)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    (root / "pool").mkdir(exist_ok=True)
    (root / "splits").mkdir(exist_ok=True)
    pool_path = root / "pool" / "pool_v1.gpkg"
    pool_table = result["pool"]
    pool_table.to_file(pool_path, driver="GPKG", engine="pyogrio")
    info = pyogrio.read_info(pool_path)
    want_fields = [c for c in pool_table.columns if c != pool_table.geometry.name]
    written_crs = pyogrio.read_dataframe(pool_path, max_features=1).crs
    if (
        list(info["fields"]) != want_fields
        or int(info["features"]) != len(pool_table)
        or written_crs is None
        or written_crs.to_epsg() != pool_table.crs.to_epsg()
    ):
        raise RuntimeError(f"{pool_path}: fields, feature count or CRS differ after writing")
    result["log"].to_csv(root / "pool" / "pool_log_v1.csv", index=False)
    dims_path = root / "pool" / DIMS_FILE
    result["dims"].to_csv(dims_path, index=False)
    _check_dims_file(dims_path, result["dims"], len(pool_table), len(result["census"]))
    distribution = result["distribution"]
    distribution.to_csv(root / "pool" / "distribution_v1.csv", index=False)

    field = cfg["strata"]["level2"]
    figure, axis = plt.subplots(figsize=(11, 4.5), constrained_layout=True)
    x = np.arange(len(distribution))
    axis.bar(x - 0.2, distribution["N_h"], width=0.4, label="pool N_h")
    axis.bar(x + 0.2, distribution["drawn"], width=0.4, label="drawn")
    axis.set_xticks(x, distribution[field], rotation=90)
    axis.set_yscale("log")
    axis.set_xlabel("EPA Level II ecoregion")
    axis.set_ylabel("fires")
    axis.legend()
    figure.savefig(root / "pool" / "distribution_v1.png", dpi=110)
    plt.close(figure)

    splits_path = root / "splits" / "splits_v1.parquet"
    sample = result["sample"].sort_values("Event_ID")
    sample.to_parquet(splits_path, index=False)
    digest = hashlib.sha256(splits_path.read_bytes()).hexdigest()
    (root / "splits" / "splits_v1.parquet.sha256").write_text(f"{digest}  splits_v1.parquet\n")
    back = gpd.read_parquet(splits_path)
    if (
        back.crs is None
        or back.crs.to_epsg() != sample.crs.to_epsg()
        or list(back.columns) != list(sample.columns)
        or list(back["Event_ID"]) != list(sample["Event_ID"])
    ):
        raise RuntimeError(f"{splits_path}: CRS, columns or Event_ID differ after writing")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the pool, the sample and the splits.")
    parser.add_argument("--root", default=None, help="data root; default: BURNMAP_DATA")
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)
    root = data_root(args.root)
    cfg = load_config(args.config).values
    result = build(root, cfg)
    write_outputs(root, result, cfg)
    sample = result["sample"]
    print(result["log"].to_string(index=False))
    print(
        f"pool {len(result['pool'])} fires; drawn {len(sample)} fires; "
        f"{sample['cluster'].nunique()} clusters"
    )
    print((sample["split"].value_counts(normalize=True).reindex(SPLITS)).round(4).to_string())
    field = cfg["distribution"]["gacc_field"]
    for name in ("pool", "census"):
        fires = result[name]
        counts = fires[field].value_counts(dropna=True).sort_index()
        print(f"{name}: fires by {field}: " + ", ".join(f"{k} {v}" for k, v in counts.items()))
        print(f"{name}: {int(fires[field].isna().sum())} of {len(fires)} fires have no GACC")
    print(f"pool/{DIMS_FILE}: {len(result['dims'])} rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
