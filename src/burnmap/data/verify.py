"""Checks of the data stages.

    uv run python -m burnmap.data.verify --root "$DATA" --stage splits,folds
    uv run python -m burnmap.data.verify --root "$DATA" --stage grids,dates
    uv run python -m burnmap.data.verify --root "$DATA" --stage stacks --list <file>
    uv run python -m burnmap.data.verify --root "$DATA" --stage stacks --all

The command prints every failed check and exits non-zero on any failure. The stages are
`splits`, `folds`, `grids`, `dates`, `stacks --list` and `stacks --all` (run
`burnmap.data.merge_qa` first).
"""

import argparse
import datetime as dt
import hashlib
import io
import json
import sys
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import shapely

from burnmap.config import Config, data_root, load_config
from burnmap.data import folds as folds_module
from burnmap.data import pool as pool_module
from burnmap.data.grids import Grid, reproject_geometry


def _label_purity(table: pd.DataFrame, key: str, column: str) -> int:
    """Number of `key` values whose rows do not hold exactly one value of `column`."""
    per_key = table.groupby(key)[column].nunique()
    return int((per_key != 1).sum())


def _cross_label_pairs(table: gpd.GeoDataFrame, column: str, limit_m: float) -> int:
    """Number of fire pairs with different values of `column` closer than `limit_m` metres.

    The geometry must be in a projected CRS in metres (EPSG:5070 here).
    """
    geoms = table.geometry.to_numpy()
    left, right = shapely.STRtree(geoms).query(geoms, predicate="dwithin", distance=limit_m - 1e-6)
    labels = table[column].to_numpy()
    return int((labels[left] != labels[right]).sum()) // 2


def holdout_apart(
    held: np.ndarray,
    dev: np.ndarray,
    held_aoi: np.ndarray,
    dev_aoi: np.ndarray,
    apart_m: float,
) -> np.ndarray:
    """Which hold-out fires are independent of every development fire.

    `held` and `dev` are fire perimeters, `held_aoi` and `dev_aoi` their AOIs (the fire grids),
    all shapely geometries in one projected CRS in metres (EPSG:5070 here), aligned by
    position. A hold-out fire is independent when its perimeter is more than `apart_m` metres
    (exact distance) from every development perimeter and its AOI intersects no development
    AOI, so that it shares no image pixel with a development fire. This is the rule that
    separates fold units (`burnmap.data.folds`). Returns a boolean array, one value per hold-out
    fire.
    """
    apart = np.ones(len(held), dtype=bool)
    if len(held) == 0 or len(dev) == 0:
        return apart
    near, _ = shapely.STRtree(dev).query(held, predicate="dwithin", distance=apart_m)
    apart[np.unique(near)] = False
    shared, _ = shapely.STRtree(dev_aoi).query(held_aoi, predicate="intersects")
    apart[np.unique(shared)] = False
    return apart


def check_splits(root: Path, cfg: dict[str, Any], rerun: bool = True) -> list[str]:
    """Checks of `splits/splits_v1.parquet`. Returns the failed checks.

    Distances are in metres in `conventions.vector_crs` (EPSG:5070), exact (`dwithin`). The
    function also prints one report line: the number of hold-out fires that are independent
    of every development fire (`holdout_apart`).
    """
    failed: list[str] = []
    field = cfg["strata"]["level2"]
    table = gpd.read_parquet(root / "splits" / "splits_v1.parquet")
    crs = cfg["conventions"]["vector_crs"]
    crs_ok = table.crs is not None and str(table.crs.to_epsg()) == crs.split(":")[1]
    if not crs_ok:
        failed.append(f"the splits table is in {table.crs}, not {crs}; distances are not checked")
    pool = gpd.read_file(root / "pool" / "pool_v1.gpkg", engine="pyogrio")
    log = pd.read_csv(root / "pool" / "pool_log_v1.csv")

    if rerun:
        # The whole table: every column, the CRS and the geometry, both sorted by Event_ID.
        again = pool_module.build(root, cfg)["sample"].sort_values("Event_ID")
        differs = _table_difference(table.sort_values("Event_ID"), again)
        if differs is not None:
            failed.append(f"a second run does not give the same splits table: {differs} differs")

    if not table["Event_ID"].is_unique:
        failed.append("Event_ID is not unique")

    mtbs = gpd.read_file(root / cfg["sources"]["mtbs_5070"], engine="pyogrio")
    dev = pool_module.dev_fire_geometries(root, mtbs, cfg)
    dev_union = shapely.union_all(list(dev.values()))
    dev_m = float(cfg["pool"]["dev_exclusion_m"])
    near = int(shapely.dwithin(table.geometry.to_numpy(), dev_union, dev_m).sum())
    if near:
        failed.append(
            f"{near} sampled fires are within the exclusion distance of a development fire"
        )

    # Fires of the hold-out years are the validation set, by fire and not by cluster. The
    # cluster rule and its checks (purity, distance, AOIs, fractions) apply to the other fires.
    years = {int(y) for y in cfg["splits"]["holdout_years"]}
    holdout_split = str(cfg["splits"]["holdout_split"])
    held = pool_module.ignition_years(table).isin(years).to_numpy()
    wrong = int((table.loc[held, "split"] != holdout_split).sum())
    if wrong:
        failed.append(
            f"{wrong} fires of the hold-out years {sorted(years)} are not in split {holdout_split}"
        )
    dev = table[~held]
    if years and float(cfg["splits"]["fractions"][holdout_split]) == 0.0:
        stray = int((dev["split"] == holdout_split).sum())
        if stray:
            failed.append(f"{stray} fires outside the hold-out years are in split {holdout_split}")
    # AOIs of every fire, in table order (position, not Event_ID), EPSG:5070.
    aoi_all = pool_module.aoi_footprints(table, cfg).to_numpy()
    if years and crs_ok:
        # Report only: a hold-out fire can lie near a development fire of another year.
        apart_m = 2.0 * float(cfg["folds"]["buffer_m"])
        geoms = table.geometry.to_numpy()
        apart = holdout_apart(geoms[held], geoms[~held], aoi_all[held], aoi_all[~held], apart_m)
        print(
            f"splits: {int(held.sum())} hold-out fires ({sorted(years)}), {len(dev)} development "
            f"fires; {int(apart.sum())} hold-out fires are more than {apart_m:.0f} m (EPSG:5070) "
            "from every development fire and share no AOI pixel with one"
        )

    mixed = _label_purity(dev, "cluster", "split")
    if mixed:
        failed.append(f"{mixed} clusters are in more than one split")

    limit = float(cfg["splits"]["min_split_distance_m"])
    if crs_ok:
        close = _cross_label_pairs(dev, "split", limit)
        if close:
            failed.append(f"{close} fire pairs of different splits are closer than {limit:.0f} m")

    # No image pixel may belong to fires of two splits: AOIs of different splits are apart.
    shared = _cross_label_overlaps(
        gpd.GeoSeries(aoi_all[~held], crs=crs), dev["split"].reset_index(drop=True)
    )
    if shared:
        failed.append(f"{shared} fire pairs of different splits have intersecting AOIs")

    census = table[table["design"] == "census"]
    window = [dt.date.fromisoformat(d) for d in cfg["pool"]["census_ignition"]]
    outside = census["Ig_Date"].apply(
        lambda d: not window[0] <= pd.Timestamp(d).date() <= window[1]
    )
    if outside.any():
        failed.append(f"{int(outside.sum())} census fires ignite outside pool.census_ignition")

    fractions = dev["split"].value_counts(normalize=True)
    tolerance = float(cfg["splits"]["fraction_tolerance"])
    for name, target in cfg["splits"]["fractions"].items():
        if abs(float(fractions.get(name, 0.0)) - target) > tolerance:
            failed.append(f"split {name}: fraction {fractions.get(name, 0.0):.3f}, target {target}")

    n_pool = pool[field].value_counts()
    n_drawn = table.loc[table["design"] == "sample", field].value_counts()
    floor = int(cfg["sample"]["floor"])
    for stratum, count in n_pool.items():
        if int(n_drawn.get(stratum, 0)) < min(int(count), floor):
            failed.append(
                f"stratum {stratum}: {n_drawn.get(stratum, 0)} fires, under min(N_h, {floor})"
            )

    # The log has a `group` column only when a stratum was pooled or a group is an exception.
    groups = log["group"] if "group" in log.columns else pd.Series(index=log.index, dtype=object)
    exceptions = set(groups[log["step"] == "split_exception"].dropna())
    # Only a split whose target fraction is above 0 must be present in every group (with
    # `splits.fractions` = train 1.0: none).
    needed = {s for s in ("cal", "test") if float(cfg["splits"]["fractions"][s]) > 0}
    for group, rows in dev.groupby("split_group"):
        present = set(rows["split"])
        if not needed <= present and group not in exceptions:
            failed.append(
                f"group {group} has no calibration or no test fire and is not an exception"
            )
    return failed


def _cross_label_overlaps(geoms: gpd.GeoSeries, labels: pd.Series) -> int:
    """Number of pairs with different labels whose geometries intersect (touching counts).

    `geoms` and `labels` are aligned by position.
    """
    shapes = geoms.to_numpy()
    values = labels.to_numpy()
    left, right = shapely.STRtree(shapes).query(shapes, predicate="intersects")
    return int((values[left] != values[right]).sum()) // 2


def _same_crs(a: Any, b: Any) -> bool:
    """True when two pyproj CRSs (or None) are the same CRS."""
    if a is None or b is None:
        return a is None and b is None
    return a == b or (a.to_epsg() is not None and a.to_epsg() == b.to_epsg())


def _log_values(log: pd.DataFrame, kind: str, column: str) -> pd.Series:
    """Non-empty values of `column` in the log rows of `kind`; empty when the column is absent."""
    if "kind" not in log.columns or column not in log.columns:
        return pd.Series([], dtype=str)
    return log.loc[log["kind"] == kind, column].dropna()


def _table_difference(first: gpd.GeoDataFrame, again: gpd.GeoDataFrame) -> str | None:
    """None when both tables hold the same CRS, columns, values and geometries in the same order.

    Otherwise the first difference: "the CRS", "the column list", "the row count", or the
    first column (in the column order of `first`) whose values differ. `again` goes through a
    GeoParquet round trip in memory, so both sides have the dtypes of a table read from a file;
    the index of either table is ignored. Geometries are compared as WKB (exact).
    """
    buffer = io.BytesIO()
    again.to_parquet(buffer, index=False)
    buffer.seek(0)
    a = first.reset_index(drop=True)
    b = gpd.read_parquet(buffer).reset_index(drop=True)
    if not _same_crs(a.crs, b.crs):
        return "the CRS"
    if list(a.columns) != list(b.columns):
        return "the column list"
    if len(a) != len(b):
        return "the row count"
    name = a.geometry.name
    for column in a.columns:
        if column == name:
            if list(a.geometry.to_wkb()) != list(b.geometry.to_wkb()):
                return f"column {column}"
        elif not pd.Series(a[column]).equals(pd.Series(b[column])):
            return f"column {column}"
    return None


def _same_table(first: gpd.GeoDataFrame, again: gpd.GeoDataFrame) -> bool:
    """True when both tables hold the same CRS, columns, values and geometries in the same order.

    See `_table_difference`.
    """
    return _table_difference(first, again) is None


def check_folds(root: Path, cfg: Any, rerun: bool = True) -> list[str]:
    """`verify --stage folds`. Distances in metres, EPSG:5070.

    `cfg` is the data config, a Config or a plain dict. With a Config, the number of seeds in
    `train_v1.yaml` beside the data config is checked against `folds.k`; with a plain dict that
    check is skipped. Only the `folds.pool` rows of `splits_v1.parquet`, and the grids of the
    fires in the folds table, are read. The distance check is skipped when the folds table is
    not in `conventions.vector_crs`.
    """
    failed: list[str] = []
    fold_cfg = cfg["folds"]
    k = int(fold_cfg["k"])
    pool = [str(s) for s in fold_cfg["pool"]]
    vector_crs = cfg["conventions"]["vector_crs"]
    splits_dir = root / "splits"
    folds_path = splits_dir / folds_module.FOLDS_FILE
    splits_path = splits_dir / folds_module.SPLITS_FILE
    table = gpd.read_parquet(folds_path)
    log = pd.read_csv(splits_dir / folds_module.LOG_FILE, dtype=str)
    splits = gpd.read_parquet(splits_path, filters=[("split", "in", pool)])

    crs_ok = folds_module.same_epsg(table.crs, vector_crs)
    if not crs_ok:
        failed.append(
            f"{folds_module.FOLDS_FILE} is in {table.crs}, not {vector_crs}; distances not checked"
        )

    if rerun:
        try:
            again, _ = folds_module.build(root, cfg)
        except (ValueError, FileNotFoundError) as error:
            failed.append(f"a second run fails: {error}")
        else:
            if not _same_table(table, again):
                failed.append("a second run does not give the same folds table")

    listed = (splits_dir / f"{folds_module.FOLDS_FILE}.sha256").read_text().split()[0]
    if hashlib.sha256(folds_path.read_bytes()).hexdigest() != listed:
        failed.append(f"{folds_module.FOLDS_FILE} does not match its .sha256 file")

    if not table["Event_ID"].is_unique:
        failed.append("Event_ID is not unique")
    if sorted(table["Event_ID"]) != sorted(splits["Event_ID"]):
        failed.append(f"the IDs differ from the rows {pool} of {folds_module.SPLITS_FILE}")
    elif table["Event_ID"].is_unique and splits["Event_ID"].is_unique:
        mine = table.set_index("Event_ID")
        theirs = splits.set_index("Event_ID").reindex(mine.index)
        for column in ("cluster", "split_group", "split"):
            differ = int((mine[column].astype(str) != theirs[column].astype(str)).sum())
            if differ:
                failed.append(f"{differ} fires have another {column} than in the splits table")

    try:
        aoi = folds_module.aoi_footprints(root, table["Event_ID"].astype(str).tolist(), cfg)
    except (ValueError, FileNotFoundError) as error:
        failed.append(f"AOIs not checked: {error}")
    else:
        crossed = _cross_label_overlaps(aoi, table["fold"])
        if crossed:
            failed.append(f"{crossed} fire pairs of different folds have intersecting AOIs")

    logged = _log_values(log, "source", "sha256")
    want = (splits_dir / f"{folds_module.SPLITS_FILE}.sha256").read_text().split()[0]
    if len(logged) != 1 or logged.iloc[0] != want:
        failed.append(
            f"the SHA-256 in the folds log differs from {folds_module.SPLITS_FILE}.sha256"
        )
    elif hashlib.sha256(splits_path.read_bytes()).hexdigest() != want:
        failed.append(f"{folds_module.SPLITS_FILE} does not match its .sha256 file")

    for key in ("cluster", "unit"):
        mixed = _label_purity(table, key, "fold")
        if mixed:
            failed.append(f"{mixed} values of {key} are in more than one fold")

    sizes = table["fold"].value_counts()
    if set(sizes.index) - set(range(k)):
        failed.append(f"fold values outside 0 to {k - 1}")
    target = len(table) / k
    tolerance = float(fold_cfg["size_tolerance"])
    for fold in range(k):
        count = int(sizes.get(fold, 0))
        if abs(count - target) > tolerance * target:
            failed.append(f"fold {fold}: {count} fires, outside {tolerance:.0%} of {target:.1f}")

    limit = max(float(cfg["splits"]["min_split_distance_m"]), 2.0 * float(fold_cfg["buffer_m"]))
    if crs_ok:
        close = _cross_label_pairs(table, "fold", limit)
        if close:
            failed.append(f"{close} fire pairs of different folds are closer than {limit:.0f} m")

    exceptions = set(_log_values(log, "fold_exception", "group"))
    for group, rows in table.groupby("unit_group"):
        if set(rows["fold"]) != set(range(k)) and group not in exceptions:
            failed.append(f"group {group} is not in every fold and is not an exception")

    if isinstance(cfg, Config):
        seeds = load_config(Path(cfg.path).parent / "train_v1.yaml")["seeds"]
        if len(seeds) != k:
            failed.append(f"train_v1.yaml has {len(seeds)} seeds; folds.k is {k}")
    return failed


def check_grids(root: Path, cfg: dict[str, Any]) -> list[str]:
    failed: list[str] = []
    res = float(cfg["grid"]["res_m"])
    buffer_m = float(cfg["grid"]["aoi_buffer_m"])
    lo, hi = cfg["conventions"]["utm_epsg_range"]
    grids = pd.read_parquet(root / "grids" / "grids_v1.parquet").set_index("Event_ID")
    splits = gpd.read_parquet(root / "splits" / "splits_v1.parquet")
    mtbs = gpd.read_file(root / cfg["sources"]["mtbs_5070"], engine="pyogrio")
    pine_id = cfg["dev_fires"]["pine_gulch"]["event_id"]
    first = cfg["dev_fires"]["first_point"]
    perimeters = dict(zip(splits["Event_ID"], splits.geometry, strict=True))
    perimeters[pine_id] = mtbs.loc[mtbs["Event_ID"] == pine_id, "geometry"].iloc[0]
    crs = str(splits.crs)

    missing = [e for e in [*perimeters, first["event_id"]] if e not in grids.index]
    if missing:
        failed.append(f"{len(missing)} fires have no grid, for example {missing[:3]}")
    bad_form = grids[(grids["res_m"] != res) | (grids["x0"] % res != 0) | (grids["y1"] % res != 0)]
    if len(bad_form):
        failed.append(f"{len(bad_form)} grids are not on multiples of {res:.0f} m")
    bad_epsg = grids[(grids["epsg"] < lo) | (grids["epsg"] > hi)]
    if len(bad_epsg):
        failed.append(f"{len(bad_epsg)} grids have an EPSG outside {lo}-{hi}")

    not_covered = 0
    for event, geom in perimeters.items():
        if event not in grids.index:
            continue
        row = grids.loc[event]
        grid = Grid(int(row.epsg), row.x0, row.y1, int(row.width), int(row.height), row.res_m)
        west, south, east, north = reproject_geometry(geom, crs, grid.crs).bounds
        gw, gs, ge, gn = grid.bounds
        if not (
            gw <= west - buffer_m
            and gs <= south - buffer_m
            and ge >= east + buffer_m
            and gn >= north + buffer_m
        ):
            not_covered += 1
    if not_covered:
        failed.append(
            f"{not_covered} grids do not contain the perimeter buffered by {buffer_m:.0f} m"
        )

    if first["event_id"] in grids.index:
        row = grids.loc[first["event_id"]]
        grid = Grid(int(row.epsg), row.x0, row.y1, int(row.width), int(row.height), row.res_m)
        aoi = pyogrio.read_dataframe(root / first["aoi"])
        west, south, east, north = reproject_geometry(
            aoi.geometry.iloc[0], str(aoi.crs), grid.crs
        ).bounds
        gw, gs, ge, gn = grid.bounds
        if not (gw <= west and gs <= south and ge >= east and gn >= north):
            failed.append("the First Point grid does not contain its AOI")
        if int(row.epsg) != first["epsg"]:
            failed.append(f"First Point EPSG is {row.epsg}, not {first['epsg']}")
    if (
        pine_id in grids.index
        and int(grids.loc[pine_id].epsg) != cfg["dev_fires"]["pine_gulch"]["epsg"]
    ):
        failed.append(f"Pine Gulch EPSG is {grids.loc[pine_id].epsg}")
    return failed


def check_dates(root: Path, cfg: dict[str, Any]) -> list[str]:
    failed: list[str] = []
    dates = pd.read_parquet(root / "dates" / "event_dates_v1.parquet").set_index("Event_ID")
    splits = pd.read_parquet(root / "splits" / "splits_v1.parquet", columns=["Event_ID"])
    pine_id = cfg["dev_fires"]["pine_gulch"]["event_id"]
    first_id = cfg["dev_fires"]["first_point"]["event_id"]
    missing = [e for e in [*splits["Event_ID"], pine_id, first_id] if e not in dates.index]
    if missing:
        failed.append(f"{len(missing)} fires have no event dates, for example {missing[:3]}")
    t0, t1 = pd.to_datetime(dates["t0"]), pd.to_datetime(dates["t1"])
    if (t0 > t1).any():
        failed.append(f"{int((t0 > t1).sum())} fires have t0 after t1")
    span = (t1 - t0).dt.days
    if (span > int(cfg["dates"]["max_span_d"])).any():
        failed.append(
            f"{int((span > cfg['dates']['max_span_d']).sum())} fires have t1 - t0 above the limit"
        )
    allowed = {"viirs", "fallback", "api_sp", "api_nrt"}
    if not set(dates["date_src"]) <= allowed:
        failed.append(f"date_src has values outside {sorted(allowed)}")
    if pine_id in dates.index:
        pine_t0 = pd.Timestamp(dates.loc[pine_id, "t0"]).date()
        if not dt.date(2020, 7, 26) <= pine_t0 <= dt.date(2020, 8, 5):
            failed.append(f"Pine Gulch t0 is {pine_t0}, outside 2020-07-26 to 2020-08-05")
    return failed


def _listed_ids(list_path: Path) -> list[str]:
    return [line.strip() for line in list_path.read_text().splitlines() if line.strip()]


def other_burn_pixels_with_label_0(
    root: Path, cfg: dict[str, Any], event_id: str, grid: Grid, label, meta: dict[str, Any]
) -> int:
    """Count pixels inside another MTBS burn of the other-burn window that have label 0.

    This check does not use the stager's selection code. It reads `pool/mtbs_all_5070.gpkg`,
    takes the window [t0 - 270 d, t1 + 80 d] from `meta.json`, and rasterizes each other burn
    (no buffer, pixel-centre rule). Pixels inside the target perimeter are left out.
    """
    from burnmap.data import stage
    from burnmap.data.grids import geometry_mask

    crs = cfg["conventions"]["vector_crs"]
    lo, hi = cfg["labels"]["other_burn_window_d"]
    start = pd.Timestamp(meta["t0"]) + pd.Timedelta(days=int(lo))
    end = pd.Timestamp(meta["t1"]) + pd.Timedelta(days=int(hi))
    footprint = reproject_geometry(
        shapely.box(*grid.bounds).segmentize(grid.res_m * 100.0), grid.crs, crs
    )
    burns = pyogrio.read_dataframe(root / cfg["sources"]["mtbs_all_5070"], bbox=footprint.bounds)
    ignition = pd.to_datetime(burns["Ig_Date"], errors="raise")
    if ignition.isna().any():
        raise ValueError("mtbs_all_5070.gpkg has records without an ignition date")
    keep = (burns["Event_ID"] != event_id) & (ignition >= start) & (ignition <= end)
    target = geometry_mask(stage.fire_record(root, cfg, event_id)["perimeter_utm"], grid)
    wrong = 0
    for geom in burns.loc[keep & burns.intersects(footprint), "geometry"]:
        inside = geometry_mask(reproject_geometry(geom, crs, grid.crs), grid) & ~target
        wrong += int((label[inside] == cfg["labels"]["unburned"]).sum())
    return wrong


def check_one_stack(
    root: Path, config: Config, event_id: str, grids: pd.DataFrame
) -> tuple[list[str], dict[str, Any] | None]:
    """Stack checks for one listed fire. Returns (failed checks, meta.json or None)."""
    from burnmap.data import stage
    from burnmap.imagery import cog

    cfg = config.values
    failed: list[str] = []
    complete = sorted((root / "stacks").glob(f"*/{event_id}/{stage.COMPLETE}"))
    rejected = (root / "qa" / "rejections" / f"{event_id}.json").is_file()
    if len(complete) + int(rejected) != 1:
        return [
            f"{event_id}: {len(complete)} .complete markers and rejection row = {rejected}"
        ], None
    if rejected:
        return [], None

    fire_dir = complete[0].parent
    meta_text = (fire_dir / "meta.json").read_text()
    if "://" in meta_text or "sig=" in meta_text:
        failed.append(f"{event_id}: meta.json holds a URL or a signature")
    meta = json.loads(meta_text)
    # A role loaded from a supplied file without SCL has no STAC item.
    from_stac = [r for r in meta["roles"].values() if not str(r["source"]).startswith("file:")]
    if not all(role["item_ids"] for role in from_stac):
        failed.append(f"{event_id}: a role has no item IDs in meta.json")

    row = grids.loc[event_id]
    want = Grid(int(row.epsg), row.x0, row.y1, int(row.width), int(row.height), row.res_m)
    refl = cfg["conventions"]["reflectance"]
    label_values = [cfg["labels"][k] for k in ("unburned", "burned", "ignore")]
    label = None
    for path in sorted(fire_dir.glob("[!.]*.tif")):
        valid, problems = cog.is_valid_cog(path, int(cfg["cog"]["blocksize"]))
        if not valid:
            failed.append(f"{event_id}: {path.name} is not a valid COG: {'; '.join(problems)}")
        array, grid, nodata, descriptions = cog.read_raster(path)
        if grid != want:
            failed.append(f"{event_id}: {path.name} is not on the grid of grids_v1.parquet")
        if path.name == "label.tif":
            label = array[0]
            if (
                array.dtype.name != "uint8"
                or nodata is not None
                or not set(np.unique(label).tolist()) <= set(label_values)
            ):
                failed.append(f"{event_id}: label.tif has a wrong type, nodata or value")
        elif path.name.endswith("_qa.tif"):
            if array.dtype.name != "uint8" or nodata is not None or array.shape[0] != 1:
                failed.append(f"{event_id}: {path.name} has a wrong type, nodata or band count")
        else:
            ok = array.dtype.name == refl["dtype"] and nodata == refl["nodata"]
            if not ok or list(descriptions) != list(cfg["bands"]):
                failed.append(
                    f"{event_id}: {path.name} has a wrong type, nodata or band descriptions"
                )
    for role in meta["roles"]:
        if not (fire_dir / f"{role}.tif").is_file() or not (fire_dir / f"{role}_qa.tif").is_file():
            failed.append(f"{event_id}: rasters of role {role} are missing")

    if meta.get("input_form") == "event_dates":
        accept, floor = cfg["selection"]["accept_valid_core"], cfg["selection"]["min_valid_core"]
        for role, info in meta["roles"].items():
            value = info["valid_core"]
            if value < floor or (value < accept and "F06" not in meta["flags"]):
                failed.append(f"{event_id}: {role} valid_core {value} does not meet the thresholds")
        if label is None:
            failed.append(f"{event_id}: label.tif is missing")
        else:
            wrong = other_burn_pixels_with_label_0(root, cfg, event_id, want, label, meta)
            if wrong:
                failed.append(f"{event_id}: {wrong} pixels of another burn have label 0")
    return failed, meta


def check_stacks(root: Path, config: Config, list_path: Path, restage: int = 2) -> list[str]:
    """`verify --stage stacks --list <file>`.

    The last check stages `restage` fires again (the smallest grids among the listed fires that
    were staged from event dates) into a temporary folder and compares every raster. It needs
    the network.
    """
    grids = pd.read_parquet(root / "grids" / "grids_v1.parquet").set_index("Event_ID")
    failed: list[str] = []
    staged: dict[str, dict[str, Any]] = {}
    for event_id in _listed_ids(list_path):
        if event_id not in grids.index:
            failed.append(f"{event_id}: no grid in grids_v1.parquet")
            continue
        problems, meta = check_one_stack(root, config, event_id, grids)
        failed += problems
        if meta is not None:
            staged[event_id] = meta
    print(f"stacks: {len(staged)} staged, {len(_listed_ids(list_path)) - len(staged)} not staged")
    return failed + check_restage(root, config, staged, grids, restage)


def check_restage(
    root: Path,
    config: Config,
    staged: dict[str, dict[str, Any]],
    grids: pd.DataFrame,
    restage: int,
) -> list[str]:
    """A second staging of `restage` fires gives identical pixel arrays for every raster.

    `staged` maps Event_ID to meta.json. The fires are the smallest grids (pixels) among those
    staged from event dates; they are staged again into a temporary folder (`stacks_root`, so
    nothing under `root` changes). Needs the network.
    """
    import tempfile

    from burnmap.data import stage
    from burnmap.imagery import cog

    failed: list[str] = []
    candidates = sorted(
        (e for e, m in staged.items() if m.get("input_form") == "event_dates"),
        key=lambda e: (int(grids.loc[e].height) * int(grids.loc[e].width), e),
    )[:restage]
    if restage and len(candidates) < restage:
        failed.append(f"only {len(candidates)} fires can be staged again; {restage} are required")
    with tempfile.TemporaryDirectory() as tmp:
        for event_id in candidates:
            code = stage.stage_fire(root, config, event_id, stacks_root=Path(tmp))
            first = root / "stacks" / staged[event_id]["split"] / event_id
            second = Path(tmp) / staged[event_id]["split"] / event_id
            names = sorted(p.name for p in first.glob("[!.]*.tif"))
            if code != 0 or names != sorted(p.name for p in second.glob("[!.]*.tif")):
                failed.append(f"{event_id}: the second staging gave another set of rasters")
                continue
            for name in names:
                if not (
                    cog.read_raster(first / name)[0] == cog.read_raster(second / name)[0]
                ).all():
                    failed.append(f"{event_id}: {name} differs in the second staging")
    return failed


def stack_counts(
    expected: dict[str, str], accepted: set[str], rejected: pd.DataFrame
) -> pd.DataFrame:
    """Fires by stratum (rows) and outcome (columns): `accepted`, a rejection code or `missing`.

    `expected` maps each expected Event_ID to its stratum. A fire in a table that is not
    expected is counted under the stratum `unexpected`.
    """
    code_of = dict(zip(rejected["Event_ID"], rejected["code"].fillna("no code"), strict=True))
    rows = []
    for event_id in sorted(set(expected) | accepted | set(code_of)):
        if event_id in accepted:
            outcome = "accepted"
        else:
            outcome = code_of.get(event_id, "missing")
        rows.append({"stratum": expected.get(event_id, "unexpected"), "outcome": outcome})
    table = pd.DataFrame(rows, columns=["stratum", "outcome"])
    counts = pd.crosstab(table["stratum"], table["outcome"], margins=True, margins_name="total")
    lead = [c for c in ("accepted", "missing") if c in counts.columns]
    codes = sorted(c for c in counts.columns if c not in (*lead, "total"))
    return counts[lead + codes + ["total"]]


def _same_cell(a: Any, b: Any) -> bool:
    return (pd.isna(a) and pd.isna(b)) or a == b


def stale_rejections(
    root: Path, table: pd.DataFrame, complete_ids: set[str] | None = None
) -> list[str]:
    """Rows of `qa/rejections_v1.csv` (`table`, text cells) that differ from the files on disk.

    The rows that merge_qa would write now from `qa/rejections/*.json` are compared cell by
    cell with `table`: a row without a file, a file without a row, any changed cell (for
    example a code that became R06 after the merge). `complete_ids` are the fires with a
    `.complete` stack; a row of one of them is stale too.
    """
    from burnmap.data import merge_qa

    folder = f"{merge_qa.QA_DIR}/{merge_qa.REJECTIONS_DIR}"
    again = "run merge_qa again"
    on_disk, problems = merge_qa.read_rejections(root)
    failed = [f"{folder}/{p}" for p in problems]
    fresh = merge_qa.as_written(merge_qa.rejection_table(on_disk))
    fresh_rows = {row["Event_ID"]: row for row in fresh.to_dict("records")}
    columns = list(dict.fromkeys([*table.columns, *fresh.columns]))
    listed = set()
    for row in table.to_dict("records"):
        event_id = row["Event_ID"]
        listed.add(event_id)
        disk = fresh_rows.get(event_id)
        if disk is None:
            failed.append(
                f"{event_id}: in {merge_qa.REJECTIONS_FILE}, but {folder}/{event_id}.json "
                f"does not exist; {again}"
            )
            continue
        changed = [c for c in columns if not _same_cell(row.get(c), disk.get(c))]
        if changed:
            code = ""
            if "code" in changed:
                code = f" (code {row.get('code')} in the table, {disk.get('code')} on disk)"
            failed.append(
                f"{event_id}: {merge_qa.REJECTIONS_FILE} differs from {folder}/{event_id}.json "
                f"in {', '.join(changed)}{code}; {again}"
            )
        if complete_ids and event_id in complete_ids:
            failed.append(
                f"{event_id}: in {merge_qa.REJECTIONS_FILE}, but a .complete stack exists; {again}"
            )
    for event_id in sorted(set(fresh_rows) - listed):
        failed.append(
            f"{event_id}: {folder}/{event_id}.json exists, but the fire is not in "
            f"{merge_qa.REJECTIONS_FILE}; {again}"
        )
    return failed


def check_stacks_all(root: Path, config: Config, restage: int = 2) -> list[str]:
    """`verify --stage stacks --all`: the checks of `stacks --list` plus the table checks.

    Every sampled fire of `splits_v1.parquet` (all four splits) and both development fires is
    in exactly one of `qa/manifest_v1.parquet` and `qa/rejections_v1.csv`; no R06 row; the
    tables agree with the files under `stacks/` (`build_utc`) and `qa/rejections/` (every cell,
    `stale_rejections`); run merge_qa again after staging. Every accepted fire passes the
    checks of `check_one_stack`, and `restage` accepted fires staged again give identical
    rasters (`check_restage`, network). Prints the counts by stratum (`NA_L2CODE`; `dev` for
    the development fires) and by outcome.
    """
    from burnmap.data import merge_qa

    cfg = config.values
    failed: list[str] = []
    level2 = cfg["strata"]["level2"]
    qa = root / merge_qa.QA_DIR
    manifest_path, rejections_path = qa / merge_qa.MANIFEST_FILE, qa / merge_qa.REJECTIONS_FILE
    missing_files = [p for p in (manifest_path, rejections_path) if not p.is_file()]
    if missing_files:
        return [f"{p} does not exist; run merge_qa first" for p in missing_files]
    manifest = gpd.read_parquet(manifest_path)
    rejected = merge_qa.read_rejections_csv(rejections_path)
    splits = pd.read_parquet(root / merge_qa.SPLITS_PATH, columns=["Event_ID", "split", level2])
    dev_ids = [fire["event_id"] for fire in cfg["dev_fires"].values()]

    if not folds_module.same_epsg(manifest.crs, cfg["conventions"]["vector_crs"]):
        failed.append(f"{merge_qa.MANIFEST_FILE} is in {manifest.crs}, not the vector CRS")
    for name, ids in (
        (merge_qa.MANIFEST_FILE, manifest["Event_ID"]),
        (merge_qa.REJECTIONS_FILE, rejected["Event_ID"]),
    ):
        repeated = sorted(set(ids[ids.duplicated()]))
        if repeated:
            failed.append(f"{name}: {len(repeated)} Event_IDs repeat, for example {repeated[:3]}")

    expected = dict(zip(splits["Event_ID"], splits[level2], strict=True))
    expected |= dict.fromkeys(dev_ids, merge_qa.DEV_SPLIT)
    accepted, rejected_ids = set(manifest["Event_ID"]), set(rejected["Event_ID"])
    both = sorted(accepted & rejected_ids)
    missing = sorted(set(expected) - accepted - rejected_ids)
    extra = sorted((accepted | rejected_ids) - set(expected))
    if both:
        failed.append(f"{len(both)} fires are in both tables, for example {both[:3]}")
    if missing:
        failed.append(f"{len(missing)} fires are in neither table, for example {missing[:3]}")
    if extra:
        failed.append(f"{len(extra)} fires are not sampled fires or dev fires: {extra[:3]}")
    grid_rows = rejected[rejected["code"] == merge_qa.GRID_CODE]
    if len(grid_rows):
        ids = sorted(grid_rows["Event_ID"])
        failed.append(f"{len(ids)} {merge_qa.GRID_CODE} rows (wrong affine or CRS): {ids[:3]}")

    want_split = dict(zip(splits["Event_ID"], splits["split"], strict=True))
    want_split |= dict.fromkeys(dev_ids, merge_qa.DEV_SPLIT)
    for name, table in ((merge_qa.MANIFEST_FILE, manifest), (merge_qa.REJECTIONS_FILE, rejected)):
        wrong = sorted(
            e
            for e, s in zip(table["Event_ID"], table["split"], strict=True)
            if e in want_split and s != want_split[e]
        )
        if wrong:
            failed.append(
                f"{name}: {len(wrong)} fires have another split than splits_v1.parquet: {wrong[:3]}"
            )

    counts = stack_counts(expected, accepted, rejected)
    tally = f"{len(accepted)} accepted, {len(rejected_ids)} rejected, {len(missing)} missing"
    print(f"stacks --all: {tally}; fires by stratum ({level2}) and outcome:")
    print(counts.to_string())
    if "tier" in manifest.columns:
        tiers = manifest["tier"].fillna("none").value_counts().sort_index()
        print("accepted by tier: " + ", ".join(f"{t} {n}" for t, n in tiers.items()))

    # The tables agree with the files on disk, then the stack checks of every accepted fire.
    from burnmap.data import stage

    grids = pd.read_parquet(root / "grids" / "grids_v1.parquet").set_index("Event_ID")
    built = {}
    if "build_utc" in manifest.columns:
        built = dict(zip(manifest["Event_ID"], manifest["build_utc"], strict=True))
    again = "run merge_qa again"
    complete_ids = {p.parent.name for p in (root / "stacks").glob(f"*/*/{stage.COMPLETE}")}
    failed += stale_rejections(root, rejected, complete_ids)
    staged: dict[str, dict[str, Any]] = {}
    for event_id in sorted(accepted - rejected_ids):
        if event_id not in grids.index:
            failed.append(f"{event_id}: no grid in grids_v1.parquet")
            continue
        problems, meta = check_one_stack(root, config, event_id, grids)
        failed += problems
        if not problems and meta is None:
            failed.append(f"{event_id}: in {merge_qa.MANIFEST_FILE}, but rejected on disk; {again}")
        elif meta is not None and meta.get("build_utc") != built.get(event_id):
            failed.append(
                f"{event_id}: build_utc of meta.json differs from {merge_qa.MANIFEST_FILE}; {again}"
            )
        if meta is not None:
            staged[event_id] = meta
    return failed + check_restage(root, config, staged, grids, restage)


STAGES = {
    "splits": check_splits,
    "folds": check_folds,
    "grids": check_grids,
    "dates": check_dates,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Checks of the data stages.")
    parser.add_argument("--root", default=None, help="data root; default: BURNMAP_DATA")
    parser.add_argument("--config", default="configs/data_v1.yaml")
    parser.add_argument(
        "--stage", required=True, help="comma-separated: splits,folds,grids,dates,stacks"
    )
    parser.add_argument(
        "--list", default=None, help="file with one Event_ID per line (stage stacks)"
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="stage stacks: every sampled fire; stages two fires again (network)",
    )
    args = parser.parse_args(argv)
    root = data_root(args.root)
    config = load_config(args.config)
    cfg = config.values
    failed_any = False
    for stage in args.stage.split(","):
        stage = stage.strip()
        if stage == "stacks" and args.list and args.all:
            failed = ["give --list or --all, not both"]
        elif stage == "stacks" and args.all:
            failed = check_stacks_all(root, config)
        elif stage == "stacks" and args.list:
            failed = check_stacks(root, config, Path(args.list))
        elif stage == "folds":
            # The Config gives check_folds the path of train_v1.yaml for the seeds check.
            failed = check_folds(root, config)
        elif stage in STAGES:
            failed = STAGES[stage](root, cfg)
        else:
            print(f"FAILED: cannot run stage {stage!r} (stacks needs --list or --all)")
            failed_any = True
            continue
        for message in failed:
            print(f"FAILED [{stage}]: {message}")
        if not failed:
            print(f"{stage}: all checks passed")
        failed_any |= bool(failed)
    return 1 if failed_any else 0


if __name__ == "__main__":
    sys.exit(main())
