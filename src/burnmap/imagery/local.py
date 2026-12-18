"""Supplied GeoTIFFs in the First Point format.

Such a file has uint16 DN with rho = 1e-4 * DN and no offset. DN 0 in any of the six bands is
nodata. Bands are found by description (`B2, B3, B4, B8A, B11, B12`). The file has no QA band.
QA source order: SCL of the Planetary Computer item of the same solar day; if there is none, a
brightness screen on blue reflectance with flag F07.
"""

import datetime as dt
import re
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.warp import Resampling, reproject

from burnmap.data.grids import Grid, grid_from_bounds
from burnmap.imagery import masks
from burnmap.imagery.radiometry import dn_to_stored, mask_any_band_nodata, valid_mask
from burnmap.imagery.types import DayImage

FLAG_F07 = "F07"
TIER_LOCAL = "s2l2a"

_DATE = re.compile(r"(?<!\d)(\d{4})(\d{2})(\d{2})(?!\d)")


def date_from_name(name: str) -> dt.date | None:
    """Acquisition day from a file name: the last yyyymmdd group that is a real date."""
    found = None
    for year, month, day in _DATE.findall(Path(name).name):
        try:
            found = dt.date(int(year), int(month), int(day))
        except ValueError:
            continue
    return found


def band_indexes(descriptions: tuple[str | None, ...], wanted: list[str]) -> list[int]:
    """1-based band indexes of `wanted` descriptions, in the order of `wanted`."""
    names = [d.strip() if d else "" for d in descriptions]
    indexes = []
    for name in wanted:
        if names.count(name) != 1:
            raise ValueError(f"band description {name!r} occurs {names.count(name)} times: {names}")
        indexes.append(names.index(name) + 1)
    return indexes


def footprint_grid(path: str | Path, res_m: float, utm_epsg_base: int) -> Grid:
    """Fire grid from the raster footprint: the file's bounds snapped outward to `res_m`.

    The file must be in a WGS 84 / UTM north CRS (EPSG:326zz).
    """
    with rasterio.open(path) as dataset:
        epsg = dataset.crs.to_epsg() if dataset.crs is not None else None
        if epsg is None or not utm_epsg_base < epsg <= utm_epsg_base + 60:
            raise ValueError(f"{path}: CRS {dataset.crs} is not WGS 84 / UTM north")
        bounds = dataset.bounds
    return grid_from_bounds((bounds.left, bounds.bottom, bounds.right, bounds.top), epsg, res_m)


def read_dn_on_grid(path: str | Path, grid: Grid, cfg: dict[str, Any]) -> np.ndarray:
    """Read the six bands and area-average them to the fire grid. Returns DN, shape (6, H, W).

    A source pixel with DN 0 in any of the six bands is nodata in all six before averaging, so
    nodata never enters a mean.
    """
    local = cfg["local"]
    dn_nodata = int(local["dn_nodata"])
    with rasterio.open(path) as dataset:
        indexes = band_indexes(dataset.descriptions, local["band_descriptions"])
        source = dataset.read(indexes)
        src_transform, src_crs = dataset.transform, dataset.crs
    source[:, (source == dn_nodata).any(axis=0)] = dn_nodata

    out = np.full((len(indexes), *grid.shape), dn_nodata, dtype=source.dtype)
    reproject(
        source=source,
        destination=out,
        src_transform=src_transform,
        src_crs=src_crs,
        src_nodata=dn_nodata,
        dst_transform=grid.transform,
        dst_crs=CRS.from_epsg(grid.epsg),
        dst_nodata=dn_nodata,
        resampling=Resampling[cfg["resampling"]["local_reflectance"]],
    )
    return out


def local_image(
    path: str | Path,
    grid: Grid,
    cfg: dict[str, Any],
    day: dt.date | None = None,
    scl: np.ndarray | None = None,
    scl_item_ids: list[str] | None = None,
) -> DayImage:
    """Build a single-date image from a supplied GeoTIFF.

    `scl` is the scene classification of the same solar day on the fire grid (nearest
    resampling), or None. Without SCL the brightness screen is used and flag F07 is set.
    """
    refl = cfg["conventions"]["reflectance"]
    day = day or date_from_name(str(path))
    if day is None:
        raise ValueError(
            f"{path}: no acquisition day in the file name; give the day as an argument"
        )

    dn = read_dn_on_grid(path, grid, cfg)
    stored = dn_to_stored(dn, int(cfg["local"]["dn_nodata"]), int(cfg["local"]["offset_dn"]), refl)
    stored = mask_any_band_nodata(stored, refl)

    flags: list[str] = []
    if scl is not None:
        invalid = masks.scl_invalid(scl, cfg["s2l2a"])
        qa = masks.s2_qa(scl, stored, cfg)
    else:
        invalid = masks.brightness_invalid(stored, cfg)
        qa = masks.s2_qa(np.zeros(grid.shape, dtype=np.uint8), stored, cfg)
        flags.append(FLAG_F07)
    stored = masks.apply_invalid(stored, invalid, cfg)

    return DayImage(
        stored=stored,
        qa=qa,
        valid=valid_mask(stored, refl),
        day=day,
        tier=TIER_LOCAL,
        item_ids=list(scl_item_ids or []),
        flags=flags,
        source=f"file:{Path(path).name}",
    )
