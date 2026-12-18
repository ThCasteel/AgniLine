"""STAC search and loading from Planetary Computer.

Network code. Items are signed at read time through `patch_url`; no signed URL is stored,
written to a file or logged. odc-loader logs a failed read with its signed source URL; the
filter `RedactUrlQueries`, put on that logger when this module is imported, removes the query
of every URL in the record. Loads always take the fire GeoBox, never `crs`/`resolution`.

Two tiers. `s2l2a`: `sentinel-2-l2a`, QA layer SCL. `hls`: `hls2-l30` and `hls2-s30`, QA layer
Fmask. `load_qa`, `qa_invalid` and `load_day` pick the loader of a tier.

HLS items carry their MGRS tile only in the item ID (`HLS.L30.T13SBD.2020198T175543.v2.0`);
there is no tile property. The EPSG of an HLS tile is 32600 + the zone of that tile ID, never
`proj:code`/`proj:epsg`: on some `hls2-l30` items `proj:code` names the southern zone
(T13SBD: EPSG:32713), and `hls2-l30` assets have no `proj:shape`/`proj:transform` (Planetary
Computer, Pine Gulch area, July 2020, checked 2026-11-17). Other HLS items have all three
fields, so the grid of an HLS asset is always read from the file (`_load`).
"""

import datetime as dt
import logging
import re
from collections.abc import Iterable
from typing import Any

import numpy as np
import odc.stac
import planetary_computer
import pystac
import pystac_client
import rasterio.errors
from shapely.geometry import box, mapping

from burnmap.data.grids import WGS84, Grid, reproject_geometry
from burnmap.imagery import masks
from burnmap.imagery.radiometry import (
    dn_to_stored,
    hls_epsg_from_tile,
    mask_any_band_nodata,
    s2_offset_dn,
    valid_mask,
)
from burnmap.imagery.select import MISSING_REASON, AssetMissing, solar_day
from burnmap.imagery.types import DayImage, ItemInfo

TIER_S2 = "s2l2a"
TIER_HLS = "hls"
HLS_OFFSET_DN = 0  # HLS rho = 1e-4 * DN, no offset
QA_DTYPE = "uint8"  # SCL and Fmask

_HLS_ITEM_ID = re.compile(r"^HLS\.[A-Z0-9]+\.T(\d{2}[A-Z]{3})\.")
# GDAL text for an asset that the store does not have (/vsicurl/, CPLE_HttpResponseError).
_HTTP_404 = re.compile(r"HTTP response code: 404(\D|$)")
# odc-loader logs every failed read with the signed source URL (odc/loader/_rio.py, `rio_read`).
ODC_READ_LOGGER = "odc.loader._rio"
_URL_QUERY = re.compile(r"(\b[A-Za-z][A-Za-z0-9+.-]*://[^\s?'\"]*)\?[^\s'\"]*")
_SIG = re.compile(r"sig=[^&\s'\"]*")
REDACTED = "<query removed>"


class RedactUrlQueries(logging.Filter):
    """Remove the query string of every URL in a log record (the SAS token with `sig=`).

    The path before "?" stays, so the asset can still be identified. A record that cannot be
    formatted cannot be checked and is dropped.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:  # noqa: BLE001 - an unformattable record could still hold a URL
            return False
        clean = _SIG.sub("sig=REDACTED", _URL_QUERY.sub(rf"\1?{REDACTED}", message))
        if clean != message:
            record.msg, record.args = clean, None
        return True


_odc_read_log = logging.getLogger(ODC_READ_LOGGER)
if not any(isinstance(f, RedactUrlQueries) for f in _odc_read_log.filters):
    _odc_read_log.addFilter(RedactUrlQueries())


def open_catalog(cfg: dict[str, Any]) -> pystac_client.Client:
    return pystac_client.Client.open(cfg["stac_api"])


def hls_tile_from_id(item_id: str) -> str:
    """MGRS tile of an HLS item from its ID ("HLS.L30.T13SBD.2018089T174907.v2.0" -> "13SBD")."""
    match = _HLS_ITEM_ID.match(item_id)
    if match is None:
        raise ValueError(f"no HLS tile ID in item id {item_id!r}")
    return match.group(1)


def item_info(item: pystac.Item, cfg: dict[str, Any]) -> ItemInfo:
    """The selection fields of a STAC item.

    HLS items (`hls.collections`): tile and EPSG from the tile ID in the item ID, EPSG = 32600 +
    zone (`conventions.utm_epsg_base`); `proj:code` and `proj:epsg` are ignored. Sentinel-2 items:
    tile from `s2:mgrs_tile`, EPSG from `proj:epsg` or `proj:code`.
    """
    props = item.properties
    when = item.datetime or dt.datetime.fromisoformat(props["datetime"].replace("Z", "+00:00"))
    collection = item.collection_id or ""
    if collection in cfg["hls"]["collections"]:
        tile = hls_tile_from_id(item.id)
        epsg = hls_epsg_from_tile(tile, int(cfg["conventions"]["utm_epsg_base"]))
    else:
        tile = str(props.get("s2:mgrs_tile", ""))
        epsg = props.get("proj:epsg")
        if epsg is None and isinstance(props.get("proj:code"), str):
            epsg = int(props["proj:code"].split(":")[-1])
    return ItemInfo(
        id=item.id,
        datetime=when,
        collection=collection,
        tile=tile,
        baseline=props.get("s2:processing_baseline"),
        cloud_cover=props.get("eo:cloud_cover"),
        epsg=int(epsg) if epsg is not None else None,
        datatake=props.get("s2:datatake_id"),
    )


def grid_footprint_wgs84(grid: Grid) -> dict[str, Any]:
    """GeoJSON polygon of the grid footprint in EPSG:4326, for STAC `intersects`."""
    footprint = box(*grid.bounds).segmentize(max(grid.res_m * 100.0, 1.0))
    return mapping(reproject_geometry(footprint, grid.crs, WGS84))


def grid_centre_lon(grid: Grid) -> float:
    """Longitude of the grid centre in degrees east (used for the solar day)."""
    west, south, east, north = grid.bounds
    centre = reproject_geometry(box(west, south, east, north).centroid, grid.crs, WGS84)
    return float(centre.x)


def search_items(
    client: pystac_client.Client,
    collections: list[str],
    grid: Grid,
    start: dt.date,
    end: dt.date,
) -> list[pystac.Item]:
    """Items of `collections` that intersect the grid footprint from `start` to `end` (UTC days).

    The UTC range is one day wider than the solar-day window on each side; the caller filters
    by solar day.
    """
    lo = start - dt.timedelta(days=1)
    hi = end + dt.timedelta(days=1)
    search = client.search(
        collections=collections,
        intersects=grid_footprint_wgs84(grid),
        datetime=f"{lo.isoformat()}T00:00:00Z/{hi.isoformat()}T23:59:59Z",
    )
    return list(search.items())


def items_by_id(
    client: pystac_client.Client, collection: str, ids: Iterable[str]
) -> list[pystac.Item]:
    """Fetch items by ID, in the order given. Raises when an ID is missing."""
    ids = list(ids)
    found = {item.id: item for item in client.search(collections=[collection], ids=ids).items()}
    missing = [i for i in ids if i not in found]
    if missing:
        raise LookupError(f"items not found in {collection}: {missing}")
    return [found[i] for i in ids]


def overpass_mates(
    client: pystac_client.Client,
    item: pystac.Item,
    grid: Grid,
    collection: str,
    cfg: dict[str, Any],
) -> list[pystac.Item]:
    """The other tiles of the same overpass (same datatake and solar day) that touch the grid."""
    info = item_info(item, cfg)
    lon = grid_centre_lon(grid)
    day = solar_day(info.datetime, lon)
    mates = []
    for other in search_items(client, [collection], grid, day, day):
        other_info = item_info(other, cfg)
        same_day = solar_day(other_info.datetime, lon) == day
        if same_day and other_info.datatake == info.datatake and other.id != item.id:
            mates.append(other)
    return mates


def stac_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
    """`stac_cfg` of `odc.stac.load`: data type and nodata per collection and asset.

    Sentinel-2 L2A: DN `s2l2a.dn_dtype` with nodata `s2l2a.dn_nodata`; SCL uint8, class 0 = no
    data. HLS L30 and S30: DN `hls.dn_dtype` with nodata `hls.dn_nodata`; Fmask uint8 with
    nodata `hls.fmask_fill`.
    """
    s2, hls = cfg["s2l2a"], cfg["hls"]
    out: dict[str, Any] = {
        s2["collection"]: {
            "assets": {
                "*": {"data_type": s2["dn_dtype"], "nodata": s2["dn_nodata"]},
                s2["qa_asset"]: {"data_type": QA_DTYPE, "nodata": 0},
            }
        }
    }
    for collection in hls["collections"]:
        out[collection] = {
            "assets": {
                "*": {"data_type": hls["dn_dtype"], "nodata": hls["dn_nodata"]},
                hls["qa_asset"]: {"data_type": QA_DTYPE, "nodata": hls["fmask_fill"]},
            }
        }
    return out


def _native_first(items: list[pystac.Item], grid: Grid, cfg: dict[str, Any]) -> list[pystac.Item]:
    """Sort items so that tiles in the fire UTM zone come first (they win where tiles overlap)."""
    return sorted(items, key=lambda it: (item_info(it, cfg).epsg != grid.epsg, it.id))


def is_missing_asset(error: BaseException) -> bool:
    """True only for the read error of an asset that the store does not have (HTTP 404).

    GDAL reports it as "HTTP response code: 404". rasterio raises RasterioIOError with that
    text when it opens the asset, and odc.stac raises that error unchanged (odc.loader._rio,
    `rio_read`). Other HTTP codes (403, 5xx), timeouts and connection errors give another text,
    so they stay errors: the task fails and can be run again.
    """
    return isinstance(error, rasterio.errors.RasterioIOError) and bool(_HTTP_404.match(str(error)))


def _without_proj(item: pystac.Item) -> pystac.Item:
    """A copy of an item without projection metadata: odc-stac then reads each asset grid
    (CRS, transform, shape) from the file itself."""
    copy = item.clone()
    copy.stac_extensions = [ext for ext in copy.stac_extensions if "/projection/" not in ext]
    for fields in (copy.properties, *(asset.extra_fields for asset in copy.assets.values())):
        for key in [key for key in fields if key.startswith("proj:")]:
            del fields[key]
    return copy


def _load(
    items: list[pystac.Item], bands: list[str], grid: Grid, resampling: str, cfg: dict[str, Any]
) -> np.ndarray:
    """Load `bands` of one solar day onto the grid. Returns an array of shape (bands, H, W).

    HLS items go to odc-stac without projection metadata, so the grid of every HLS asset comes
    from the file. The projection fields of HLS items are not reliable: some items have
    `proj:code`, `proj:shape` and `proj:transform` of their tile, others only a `proj:code` of
    the southern zone. When one day mixes both kinds, odc-stac takes the grid from the metadata
    of the first item and fails on the others (Planetary Computer, hls2-l30, T16SGG and T17SKB,
    2021-11-17, checked 2026-12-01).

    Raises `AssetMissing` (asset keys and item IDs, no URL) when an asset gives HTTP 404.
    """
    hls = set(cfg["hls"]["collections"])
    items = [_without_proj(it) if item_info(it, cfg).collection in hls else it for it in items]
    odc.stac.configure_rio(cloud_defaults=True)
    try:
        dataset = odc.stac.load(
            items,
            bands=bands,
            geobox=grid.geobox(),
            groupby="solar_day",
            resampling=resampling,
            stac_cfg=stac_cfg(cfg),
            patch_url=planetary_computer.sign,
            preserve_original_order=True,
        )
    except rasterio.errors.RasterioIOError as error:
        if not is_missing_asset(error):
            raise
        ids = ", ".join(sorted(item.id for item in items))
        raise AssetMissing(f"{MISSING_REASON} ({', '.join(bands)} of {ids})") from error
    if dataset.sizes.get("time", 0) != 1:
        raise RuntimeError(
            f"expected one solar day, got {dataset.sizes.get('time', 0)}; "
            "an image must take all its pixels from one day"
        )
    return np.stack([dataset[band].values[0] for band in bands])


def load_scl(items: list[pystac.Item], grid: Grid, cfg: dict[str, Any]) -> np.ndarray:
    """Scene classification of one solar day on the grid (uint8, nearest). 0 = no data."""
    s2 = cfg["s2l2a"]
    ordered = _native_first(items, grid, cfg)
    return _load(ordered, [s2["qa_asset"]], grid, cfg["resampling"]["qa"], cfg)[0].astype(np.uint8)


def load_fmask(items: list[pystac.Item], grid: Grid, cfg: dict[str, Any]) -> np.ndarray:
    """HLS Fmask of one solar day on the grid (uint8, nearest). `hls.fmask_fill` = no data."""
    hls = cfg["hls"]
    ordered = _native_first(items, grid, cfg)
    return _load(ordered, [hls["qa_asset"]], grid, cfg["resampling"]["qa"], cfg)[0].astype(np.uint8)


def scl_valid_fraction(
    items: list[pystac.Item], grid: Grid, cfg: dict[str, Any], zone: np.ndarray | None
) -> float:
    """Valid fraction over the core zone (or the whole grid) from the QA layer only."""
    scl = load_scl(items, grid, cfg)
    return masks.valid_fraction(~masks.scl_invalid(scl, cfg["s2l2a"]), zone)


def load_s2_day(
    items: list[pystac.Item], grid: Grid, cfg: dict[str, Any], scl: np.ndarray | None = None
) -> DayImage:
    """Load one single-date Sentinel-2 L2A image (all tiles of one overpass) onto the grid.

    Items are loaded per (zone, baseline class) group, the DN offset is applied per baseline
    class, and the groups are then fused: native-zone tiles first. Pixels that come from a
    tile of another UTM zone get the `warped` QA bit.
    """
    s2 = cfg["s2l2a"]
    refl = cfg["conventions"]["reflectance"]
    nodata = int(refl["nodata"])
    infos = {item.id: item_info(item, cfg) for item in items}
    lon = grid_centre_lon(grid)
    days = {solar_day(info.datetime, lon) for info in infos.values()}
    if len(days) != 1:
        raise ValueError(f"items span {len(days)} solar days: {sorted(days)}")

    groups: dict[tuple[bool, int], list[pystac.Item]] = {}
    for item in items:
        info = infos[item.id]
        if info.baseline is None:
            raise ValueError(f"{item.id}: no s2:processing_baseline")
        offset = s2_offset_dn(info.baseline, s2)
        groups.setdefault((info.epsg != grid.epsg, offset), []).append(item)

    stored = np.full((len(s2["assets"]), *grid.shape), nodata, dtype=np.dtype(refl["dtype"]))
    warped = np.zeros(grid.shape, dtype=bool)
    for (other_zone, offset), group in sorted(groups.items(), key=lambda kv: kv[0]):
        dn = _load(
            sorted(group, key=lambda it: it.id),
            list(s2["assets"]),
            grid,
            cfg["resampling"]["s2_reflectance"],
            cfg,
        )
        part = mask_any_band_nodata(dn_to_stored(dn, int(s2["dn_nodata"]), offset, refl), refl)
        fill = (stored == nodata).all(axis=0) & (part != nodata).all(axis=0)
        stored[:, fill] = part[:, fill]
        if other_zone:
            warped |= fill

    if scl is None:
        scl = load_scl(items, grid, cfg)
    qa = masks.s2_qa(scl, stored, cfg, warped)
    stored = masks.apply_invalid(stored, masks.scl_invalid(scl, s2), cfg)
    return DayImage(
        stored=stored,
        qa=qa,
        valid=valid_mask(stored, refl),
        day=days.pop(),
        tier=TIER_S2,
        item_ids=sorted(infos),
        baselines=sorted({info.baseline for info in infos.values() if info.baseline}),
    )


def load_hls_day(
    items: list[pystac.Item], grid: Grid, cfg: dict[str, Any], fmask: np.ndarray | None = None
) -> DayImage:
    """Load one single-date HLS image (all tiles of one overpass of one collection) onto the grid.

    Bands `hls.assets[collection]`, in the order blue, green, red, nir, swir16, swir22.
    rho = 1e-4 * DN with no offset; DN `hls.dn_nodata` is nodata in all six bands. Tiles in the
    fire UTM zone (zone from the tile ID) are loaded with `resampling.hls_same_zone`: their 30 m
    grid is the fire grid. Tiles of another zone are loaded with `resampling.hls_other_zone`
    (GDAL leaves nodata out of the kernel); their pixels get the `warped` QA bit. The groups are
    fused native zone first. Fmask (nearest) gives the hard-invalid mask (no dilation) and the
    shadow and water flags.
    """
    hls = cfg["hls"]
    refl = cfg["conventions"]["reflectance"]
    nodata = int(refl["nodata"])
    infos = {item.id: item_info(item, cfg) for item in items}
    collections = sorted({info.collection for info in infos.values()})
    if len(collections) != 1:
        raise ValueError(f"an HLS image is one overpass of one collection, got {collections}")
    bands = list(hls["assets"][collections[0]])
    if len(bands) != len(cfg["bands"]):
        raise ValueError(f"{collections[0]}: {len(bands)} assets for {len(cfg['bands'])} bands")
    lon = grid_centre_lon(grid)
    days = {solar_day(info.datetime, lon) for info in infos.values()}
    if len(days) != 1:
        raise ValueError(f"items span {len(days)} solar days: {sorted(days)}")

    groups: dict[bool, list[pystac.Item]] = {}
    for item in items:
        groups.setdefault(infos[item.id].epsg != grid.epsg, []).append(item)

    stored = np.full((len(bands), *grid.shape), nodata, dtype=np.dtype(refl["dtype"]))
    warped = np.zeros(grid.shape, dtype=bool)
    for other_zone, group in sorted(groups.items(), key=lambda kv: kv[0]):
        resampling = cfg["resampling"]["hls_other_zone" if other_zone else "hls_same_zone"]
        dn = _load(sorted(group, key=lambda it: it.id), bands, grid, resampling, cfg)
        part = dn_to_stored(dn, int(hls["dn_nodata"]), HLS_OFFSET_DN, refl)
        part = mask_any_band_nodata(part, refl)
        fill = (stored == nodata).all(axis=0) & (part != nodata).all(axis=0)
        stored[:, fill] = part[:, fill]
        if other_zone:
            warped |= fill

    if fmask is None:
        fmask = load_fmask(items, grid, cfg)
    qa = masks.hls_qa(fmask, stored, cfg, warped)
    stored = masks.apply_invalid(stored, masks.fmask_invalid(fmask, hls), cfg)
    return DayImage(
        stored=stored,
        qa=qa,
        valid=valid_mask(stored, refl),
        day=days.pop(),
        tier=TIER_HLS,
        item_ids=sorted(infos),
        baselines=[],
    )


def load_qa(tier: str, items: list[pystac.Item], grid: Grid, cfg: dict[str, Any]) -> np.ndarray:
    """The QA layer of a tier on the grid: SCL (`s2l2a`) or Fmask (`hls`), uint8, nearest."""
    if tier == TIER_S2:
        return load_scl(items, grid, cfg)
    if tier == TIER_HLS:
        return load_fmask(items, grid, cfg)
    raise ValueError(f"unknown tier {tier!r}")


def qa_invalid(tier: str, qa: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    """Hard-invalid mask from the QA layer of a tier. Shape (H, W)."""
    if tier == TIER_S2:
        return masks.scl_invalid(qa, cfg["s2l2a"])
    if tier == TIER_HLS:
        return masks.fmask_invalid(qa, cfg["hls"])
    raise ValueError(f"unknown tier {tier!r}")


def load_day(
    tier: str,
    items: list[pystac.Item],
    grid: Grid,
    cfg: dict[str, Any],
    qa: np.ndarray | None = None,
) -> DayImage:
    """Load one single-date image of a tier; `qa` is its QA layer when already loaded."""
    if tier == TIER_S2:
        return load_s2_day(items, grid, cfg, scl=qa)
    if tier == TIER_HLS:
        return load_hls_day(items, grid, cfg, fmask=qa)
    raise ValueError(f"unknown tier {tier!r}")
