"""Cross-validation folds over the development fires.

    uv run python -m burnmap.data.folds --root "$DATA" --config configs/data_v1.yaml

Inputs: `splits/splits_v1.parquet` (from `burnmap.data.pool`), read with a row filter on
`folds.pool`, so the calibration and test rows are never loaded, and `grids/grids_v1.parquet`
(from `burnmap.data.grids`), read with a row filter on the pool `Event_ID`s. Outputs:
`splits/folds_v1.parquet` (GeoParquet, EPSG:5070, geometry = fire perimeter), its `.sha256`, and
`splits/folds_log_v1.csv`.

Folds are built from fold units. A fold unit is a connected component of the pool fires: two
fires are joined when they share the `cluster` of the splits table, when their perimeters are
at most 2 * `folds.buffer_m` apart (exact distance in metres, EPSG:5070), or when their AOIs
(the grids of `grids_v1.parquet`, compared in EPSG:5070) intersect. So a cluster is never
split, fires of different units are more than 2 * buffer_m apart, and no pixel of any image
belongs to fires of two folds.
"""

import argparse
import hashlib
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from pyproj import CRS
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from burnmap.config import data_root, load_config
from burnmap.data import pool as pool_module
from burnmap.data.grids import Grid, aoi_footprint

SPLITS_FILE = "splits_v1.parquet"
GRIDS_FILE = "grids_v1.parquet"
FOLDS_FILE = "folds_v1.parquet"
LOG_FILE = "folds_log_v1.csv"
GRID_COLUMNS = ["Event_ID", "epsg", "x0", "y1", "height", "width", "res_m"]
# The log CSV always has these columns, even when no row uses them (verify reads them).
LOG_COLUMNS = ["kind", "file", "sha256", "group"]
COLUMNS = [
    "Event_ID",
    "cluster",
    "unit",
    "split_group",
    "unit_group",
    "split",
    "year",
    "fold",
    "epsg",
    "geometry",
]


def same_epsg(crs: Any, want: str) -> bool:
    """True when `crs` (a pyproj CRS or None) has the EPSG code of `want` ("EPSG:5070")."""
    return crs is not None and crs.to_epsg() == CRS.from_user_input(want).to_epsg()


def _require_crs(frame: gpd.GeoDataFrame | gpd.GeoSeries, crs: str, what: str = "fires") -> None:
    """Raise ValueError unless `frame` is in the CRS `crs` (for example "EPSG:5070")."""
    if not same_epsg(frame.crs, crs):
        raise ValueError(f"{what} are in {frame.crs}, not {crs}")


def _require_pool(splits: pd.Series, pool: Sequence[str]) -> None:
    """Raise ValueError if a split value is not in the folds pool (cal and test never enter)."""
    outside = sorted({str(s) for s in splits[~splits.isin(list(pool))]})
    if outside:
        raise ValueError(f"rows with split {outside} are outside the folds pool {list(pool)}")


def aoi_footprints(root: Path, event_ids: Sequence[str], cfg: Any) -> gpd.GeoSeries:
    """AOI footprint of each fire in `conventions.vector_crs` (EPSG:5070), indexed by Event_ID.

    The AOI is the fire grid in `root/grids/grids_v1.parquet`: the box
    (x0, y1 - height * res_m, x0 + width * res_m, y1), metres in EPSG:<epsg>. Only the rows of
    `event_ids` are read. The box edges get a vertex every 100 pixels before the reprojection
    (as in `stage.other_burns_utm`), so the curved edges are followed. The result keeps the order
    of `event_ids`. A fire without a grid or with two grids raises ValueError.
    """
    crs = cfg["conventions"]["vector_crs"]
    ids = [str(e) for e in event_ids]
    if len(set(ids)) != len(ids):
        raise ValueError("event_ids are not unique")
    path = root / "grids" / GRIDS_FILE
    if ids:
        grids = pd.read_parquet(path, columns=GRID_COLUMNS, filters=[("Event_ID", "in", ids)])
    else:
        grids = pd.DataFrame(columns=GRID_COLUMNS)
    if not grids["Event_ID"].is_unique:
        raise ValueError(f"{path}: a fire has more than one grid")
    missing = sorted(set(ids) - set(grids["Event_ID"]))
    if missing:
        raise ValueError(f"{len(missing)} fires have no grid in {path}: {missing}")

    footprints: dict[str, Any] = {}
    for row in grids.itertuples(index=False):
        grid = Grid(
            int(row.epsg),
            float(row.x0),
            float(row.y1),
            int(row.width),
            int(row.height),
            float(row.res_m),
        )
        footprints[str(row.Event_ID)] = aoi_footprint(grid, crs)
    return gpd.GeoSeries(
        [footprints[e] for e in ids], index=pd.Index(ids, name="Event_ID"), crs=crs
    )


def fold_units(fires: gpd.GeoDataFrame, cfg: Any, aoi: gpd.GeoSeries | None = None) -> pd.DataFrame:
    """Fold unit and unit group of each fire.

    `fires` holds `Event_ID`, `cluster`, `split_group` and the perimeter geometry in EPSG:5070
    (`conventions.vector_crs`). Two fires are in one unit (transitively) when they share the
    `cluster`, when their perimeters are at most 2 * `folds.buffer_m` metres apart (exact
    distance, not a polygon buffer), or when their AOI footprints intersect. `aoi` (optional)
    holds one footprint per fire in EPSG:5070, indexed by `Event_ID`, as `aoi_footprints` gives.
    The unit ID is the smallest `Event_ID` of the unit. The unit group is the `split_group` with
    the most fires in the unit (ties: the smallest group name). The result does not depend on
    row order. Returns a frame indexed by `Event_ID` with the columns `unit` and `unit_group`.
    """
    buffer_m = float(cfg["folds"]["buffer_m"])
    crs = cfg["conventions"]["vector_crs"]
    _require_crs(fires, crs)
    if len(fires) == 0:
        raise ValueError("no fires")
    if not fires["Event_ID"].is_unique:
        raise ValueError("Event_ID is not unique")
    if fires["cluster"].isna().any() or fires["split_group"].isna().any():
        raise ValueError("a fire has no cluster or no split_group")

    ordered = fires.sort_values("Event_ID").reset_index(drop=True)
    n = len(ordered)
    geoms = ordered.geometry.to_numpy()
    left, right = shapely.STRtree(geoms).query(geoms, predicate="dwithin", distance=2.0 * buffer_m)
    if aoi is not None:
        _require_crs(aoi, crs, "AOI footprints")
        if not aoi.index.is_unique:
            raise ValueError("AOI footprints: Event_ID is not unique")
        missing = sorted(set(ordered["Event_ID"]) - set(aoi.index))
        if missing:
            raise ValueError(f"{len(missing)} fires have no AOI footprint: {missing}")
        boxes = aoi.reindex(ordered["Event_ID"]).to_numpy()
        if shapely.is_missing(boxes).any() or shapely.is_empty(boxes).any():
            raise ValueError("a fire has an empty AOI footprint")
        aoi_left, aoi_right = shapely.STRtree(boxes).query(boxes, predicate="intersects")
        left = np.concatenate([left, aoi_left])
        right = np.concatenate([right, aoi_right])
    # Each fire is also joined to one node per cluster, so a cluster stays whole.
    codes, labels = pd.factorize(ordered["cluster"], sort=True)
    size = n + len(labels)
    rows = np.concatenate([left, np.arange(n)])
    cols = np.concatenate([right, n + codes])
    graph = coo_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(size, size))
    _, component = connected_components(graph, directed=False)
    unit = ordered["Event_ID"].groupby(component[:n]).transform("min")

    counted = (
        pd.DataFrame({"unit": unit, "split_group": ordered["split_group"]})
        .groupby(["unit", "split_group"])
        .size()
        .reset_index(name="n")
        .sort_values(["unit", "n", "split_group"], ascending=[True, False, True])
    )
    group = counted.drop_duplicates("unit").set_index("unit")["split_group"]
    out = pd.DataFrame({"unit": unit, "unit_group": unit.map(group)})
    out.index = pd.Index(ordered["Event_ID"], name="Event_ID")
    return out


def assign_folds(units: pd.DataFrame, cfg: Any) -> tuple[pd.Series, list[dict[str, Any]]]:
    """Assign every fold unit to one of `folds.k` folds, by unit group.

    `units` has one row per fire with `Event_ID`, `unit`, `unit_group` and `split`. A split
    outside `folds.pool` raises ValueError. Groups are processed by largest unit (descending),
    then total fires (descending), then name. In a group the sorted unit IDs are permuted with
    a seeded generator and stable-sorted by fire count (descending); each unit goes to the fold
    with the fewest fires of that group (ties: fewest fires in total, then the lowest fold).
    A group with fewer than k units is logged as `fold_exception`.
    Returns (unit -> fold, log rows).
    """
    fold_cfg = cfg["folds"]
    _require_pool(units["split"], fold_cfg["pool"])
    if not units["Event_ID"].is_unique:
        raise ValueError("Event_ID is not unique")
    if (units.groupby("unit")["unit_group"].nunique() != 1).any():
        raise ValueError("a unit has more than one unit_group")
    k = int(fold_cfg["k"])
    seed = int(fold_cfg["seed"])

    size = units.groupby("unit").size()
    group = units.groupby("unit")["unit_group"].first()
    stats = (
        pd.DataFrame({"size": size, "group": group}).groupby("group")["size"].agg(["max", "sum"])
    )
    order = sorted(
        stats.index, key=lambda g: (-int(stats.at[g, "max"]), -int(stats.at[g, "sum"]), str(g))
    )

    totals = [0] * k
    out: dict[str, int] = {}
    log: list[dict[str, Any]] = []
    for name in order:
        ids = sorted(group.index[group == name])
        rng = np.random.default_rng([seed, pool_module.stable_int(f"fold:{name}")])
        ids = [ids[i] for i in rng.permutation(len(ids))]
        ids = sorted(ids, key=lambda u: -int(size[u]))  # stable: the permutation breaks ties
        have = [0] * k
        for unit in ids:
            choice = min((have[f], totals[f], f) for f in range(k))[2]
            out[unit] = choice
            have[choice] += int(size[unit])
            totals[choice] += int(size[unit])
        if len(ids) < k:
            reached = sorted({out[u] for u in ids})
            log.append(
                {
                    "kind": "fold_exception",
                    "group": name,
                    "n_units": len(ids),
                    "folds": ";".join(str(f) for f in reached),
                }
            )
    folds = pd.Series(out, name="fold", dtype="int64").sort_index()
    folds.index.name = "unit"
    return folds, log


def fold_fires(folds: pd.DataFrame, fold: int, pool: Sequence[str]) -> tuple[list[str], list[str]]:
    """Training and held-out `Event_ID`s of fold `fold`, each sorted.

    `folds` is the folds table (`Event_ID`, `split`, `fold`). Training fires are those of all
    other folds. A row with a split outside `pool`, or a fold that is absent, raises ValueError.
    """
    _require_pool(folds["split"], pool)
    if not folds["Event_ID"].is_unique:
        raise ValueError("Event_ID is not unique")
    held = (folds["fold"] == fold).to_numpy()
    if not held.any():
        raise ValueError(f"fold {fold} is absent from the folds table")
    ids = folds["Event_ID"].astype(str)
    return sorted(ids[~held]), sorted(ids[held])


def fold_sizes(table: pd.DataFrame) -> pd.DataFrame:
    """Fires, units, clusters and unit groups per fold."""
    return table.groupby("fold").agg(
        fires=("Event_ID", "size"),
        units=("unit", "nunique"),
        clusters=("cluster", "nunique"),
        groups=("unit_group", "nunique"),
    )


def min_cross_distance(table: gpd.GeoDataFrame, column: str) -> float:
    """Smallest distance in metres between two fires with different values of `column`.

    The geometry must be in a projected CRS in metres (EPSG:5070 here). Returns inf when
    `column` has a single value.
    """
    geoms = table.geometry.to_numpy()
    labels = table[column].to_numpy()
    best = math.inf
    for value in pd.unique(labels):
        mine = labels == value
        if mine.all():
            continue
        tree = shapely.STRtree(geoms[~mine])
        _, distance = tree.query_nearest(geoms[mine], return_distance=True)
        best = min(best, float(distance.min()))
    return best


def _multi_group_rows(table: pd.DataFrame) -> list[dict[str, Any]]:
    """Log rows for units whose fires span more than one split group."""
    rows = []
    for unit, part in table.groupby("unit", sort=True):
        groups = sorted({str(g) for g in part["split_group"]})
        if len(groups) > 1:
            rows.append(
                {
                    "kind": "unit_multi_group",
                    "unit": unit,
                    "group": part["unit_group"].iloc[0],
                    "split_groups": ";".join(groups),
                    "fires": len(part),
                }
            )
    return rows


def build(root: Path, cfg: Any) -> tuple[gpd.GeoDataFrame, list[dict[str, Any]]]:
    """Compute the folds table and its log rows. Writes nothing.

    Reads only the `folds.pool` rows of `root/splits/splits_v1.parquet`, and the grids of those
    fires in `root/grids/grids_v1.parquet` (every pool fire must have one). Returns a
    GeoDataFrame in EPSG:5070 with the columns of `COLUMNS`, sorted by `Event_ID`, and the log
    rows.
    """
    pool = [str(s) for s in cfg["folds"]["pool"]]
    crs = cfg["conventions"]["vector_crs"]
    path = root / "splits" / SPLITS_FILE
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    table = gpd.read_parquet(path, filters=[("split", "in", pool)])
    _require_crs(table, crs)
    _require_pool(table["split"], pool)
    table = table.sort_values("Event_ID").reset_index(drop=True)
    grids_path = root / "grids" / GRIDS_FILE
    grids_digest = hashlib.sha256(grids_path.read_bytes()).hexdigest()
    aoi = aoi_footprints(root, table["Event_ID"].astype(str).tolist(), cfg)

    units = fold_units(table, cfg, aoi=aoi)
    table["unit"] = units["unit"].reindex(table["Event_ID"]).to_numpy()
    table["unit_group"] = units["unit_group"].reindex(table["Event_ID"]).to_numpy()
    folds, fold_log = assign_folds(table[["Event_ID", "unit", "unit_group", "split"]], cfg)
    table["fold"] = table["unit"].map(folds).astype("int64")
    table["year"] = pd.to_datetime(table["Ig_Date"]).dt.year.astype("int64")
    out = gpd.GeoDataFrame(table[COLUMNS], geometry="geometry", crs=table.crs)

    log: list[dict[str, Any]] = [
        {
            "kind": "source",
            "file": f"splits/{SPLITS_FILE}",
            "sha256": digest,
            "buffer_m": float(cfg["folds"]["buffer_m"]),
        },
        {"kind": "aoi_source", "file": f"grids/{GRIDS_FILE}", "sha256": grids_digest},
    ]
    log += _multi_group_rows(out)
    log += fold_log
    log += [
        {"kind": "fold_size", "fold": int(fold), **{name: int(v) for name, v in row.items()}}
        for fold, row in fold_sizes(out).iterrows()
    ]
    return out, log


def log_frame(log_rows: list[dict[str, Any]]) -> pd.DataFrame:
    """The log rows as a frame with the columns `LOG_COLUMNS` first, then every other key."""
    keys = [key for row in log_rows for key in row]
    return pd.DataFrame(log_rows).reindex(columns=list(dict.fromkeys([*LOG_COLUMNS, *keys])))


def write_outputs(root: Path, table: gpd.GeoDataFrame, log_rows: list[dict[str, Any]]) -> None:
    """Write the folds table (GeoParquet), its `.sha256` and the log CSV; read them back."""
    splits_dir = root / "splits"
    splits_dir.mkdir(exist_ok=True)
    path = splits_dir / FOLDS_FILE
    table.to_parquet(path, index=False)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    sha_path = splits_dir / f"{FOLDS_FILE}.sha256"
    sha_path.write_text(f"{digest}  {FOLDS_FILE}\n")
    log_path = splits_dir / LOG_FILE
    log = log_frame(log_rows)
    log.to_csv(log_path, index=False)

    back = gpd.read_parquet(path)
    if back.crs is None or table.crs is None or back.crs.to_epsg() != table.crs.to_epsg():
        raise RuntimeError(f"{path}: CRS {back.crs} after writing, {table.crs} before")
    if list(back.columns) != list(table.columns) or len(back) != len(table):
        raise RuntimeError(f"{path}: columns or row count differ after writing")
    if (back["Event_ID"].to_numpy() != table["Event_ID"].to_numpy()).any():
        raise RuntimeError(f"{path}: Event_ID differs after writing")
    if sha_path.read_text().split()[0] != digest:
        raise RuntimeError(f"{sha_path}: digest differs after writing")
    back_log = pd.read_csv(log_path, dtype=str)
    if list(back_log.columns) != list(log.columns) or len(back_log) != len(log):
        raise RuntimeError(f"{log_path}: columns or row count differ after writing")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the cross-validation folds.")
    parser.add_argument("--root", default=None, help="data root; default: BURNMAP_DATA")
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)
    root = data_root(args.root)
    cfg = load_config(args.config).values
    table, log = build(root, cfg)
    write_outputs(root, table, log)
    print(
        f"{len(table)} fires; {table['unit'].nunique()} units; "
        f"{table['cluster'].nunique()} clusters; {table['unit_group'].nunique()} groups"
    )
    print(fold_sizes(table).to_string())
    distance = min_cross_distance(table, "fold")
    print(f"minimum distance between fires of different folds: {distance:.0f} m")
    exceptions = [r for r in log if r["kind"] in ("fold_exception", "unit_multi_group")]
    if exceptions:
        print(pd.DataFrame(exceptions).dropna(axis=1, how="all").to_string(index=False))
    else:
        print("exceptions: none")
    return 0


if __name__ == "__main__":
    sys.exit(main())
