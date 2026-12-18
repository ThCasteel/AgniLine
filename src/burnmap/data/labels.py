"""Burn labels.

`label.tif` is uint8 on the fire grid and does not depend on imagery:

- 1 burned: the pixel centre is inside the target MTBS polygon;
- 0 unburned;
- 255 ignore: the target boundary buffered by 30 m (pixel-centre rule), and every other MTBS
  burn in the other-burn time window (`select_other_burns`) buffered by 30 m. The target fire
  wins where they overlap.

The label is rasterized directly on the fire grid. It is never resampled. All geometries in
this module are in the fire UTM CRS (metres) unless a name says otherwise.
"""

import datetime as dt
from dataclasses import dataclass
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry.base import BaseGeometry

from burnmap.data.grids import Grid, geometry_mask

AREA_ERROR = "R08"
TOO_FEW_BURNED = "R09"


@dataclass
class LabelResult:
    """A label raster with its checks. `code` is None, R08 or R09."""

    label: np.ndarray
    area_err: float
    polygon_area_m2: float
    burned_px: int
    unburned_px: int
    ignore_px: int
    other_burns: int
    code: str | None

    def stats(self) -> dict[str, Any]:
        return {
            "area_err": round(self.area_err, 6),
            "polygon_area_m2": round(self.polygon_area_m2, 1),
            "burned_px": self.burned_px,
            "unburned_px": self.unburned_px,
            "ignore_px": self.ignore_px,
            "other_burns": self.other_burns,
        }


def build_label(
    target: BaseGeometry,
    other_burns: list[BaseGeometry],
    grid: Grid,
    labels_cfg: dict[str, Any],
) -> LabelResult:
    """Rasterize the target perimeter, its boundary band and the other-burn mask on `grid`.

    The area check compares the pixel-centre raster area of the target with the polygon area
    in the fire UTM plane, before any pixel is set to 255.
    """
    burned, unburned, ignore = labels_cfg["burned"], labels_cfg["unburned"], labels_cfg["ignore"]
    pixel_area = grid.res_m * grid.res_m
    inside = geometry_mask(target, grid)

    polygon_area = float(target.area)
    raster_area = float(inside.sum()) * pixel_area
    area_err = abs(raster_area - polygon_area) / polygon_area if polygon_area > 0 else float("inf")

    label = np.full(grid.shape, unburned, dtype=np.uint8)
    for other in other_burns:
        band = other.buffer(float(labels_cfg["other_burn_buffer_m"]))
        label[geometry_mask(band, grid)] = ignore
    label[inside] = burned  # the target fire wins where burns overlap
    boundary = target.boundary.buffer(float(labels_cfg["boundary_band_m"]))
    label[geometry_mask(boundary, grid)] = ignore

    burned_px = int((label == burned).sum())
    code = None
    if area_err > float(labels_cfg["max_area_err"]):
        code = AREA_ERROR
    elif burned_px < int(labels_cfg["min_burned_px"]):
        code = TOO_FEW_BURNED
    return LabelResult(
        label=label,
        area_err=area_err,
        polygon_area_m2=polygon_area,
        burned_px=burned_px,
        unburned_px=int((label == unburned).sum()),
        ignore_px=int((label == ignore).sum()),
        other_burns=len(other_burns),
        code=code,
    )


def select_other_burns(
    mtbs_all: gpd.GeoDataFrame,
    target_id: str,
    aoi: BaseGeometry,
    t0: dt.date,
    t1: dt.date,
    labels_cfg: dict[str, Any],
) -> gpd.GeoDataFrame:
    """Every other MTBS perimeter (any type, any size) that intersects the AOI and has
    ignition in [t0 - 270 d, t1 + 80 d].

    `mtbs_all` uses the portal field names (`Event_ID`, `Ig_Date` as dates). `aoi` is in the
    CRS of `mtbs_all`.
    """
    lo, hi = labels_cfg["other_burn_window_d"]
    start = t0 + dt.timedelta(days=int(lo))
    end = t1 + dt.timedelta(days=int(hi))
    # A GeoPackage gives the dates back as text or as timestamps, depending on the reader.
    ignition = pd.to_datetime(mtbs_all["Ig_Date"], errors="coerce")
    in_window = (ignition >= pd.Timestamp(start)) & (ignition <= pd.Timestamp(end))
    keep = (mtbs_all["Event_ID"] != target_id) & in_window & mtbs_all.intersects(aoi)
    return mtbs_all[keep]


def pair_label(
    label: np.ndarray,
    pre_valid: np.ndarray,
    post_valid: np.ndarray,
    post_qa: np.ndarray,
    cfg: dict[str, Any],
) -> np.ndarray:
    """Training label of one pre/post pair: `label`, then 255 wherever either date is
    nodata or the post date has the water bit."""
    out = label.copy()
    water = (post_qa >> int(cfg["qa_bits"]["water"])) & 1 == 1
    out[~pre_valid | ~post_valid | water] = cfg["labels"]["ignore"]
    return out
