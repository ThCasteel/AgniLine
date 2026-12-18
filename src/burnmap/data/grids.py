"""Per-fire raster grid.

One WGS 84 / UTM north CRS per fire (EPSG:326zz). The grid is north up with square pixels
of `res_m` metres. Its affine transform is `(res, 0, x0, 0, -res, y1)` with `x0 mod res = 0`
and `y1 mod res = 0`. All coordinates in this module are metres in the fire UTM CRS unless
a name ends in `_deg`.
"""

import math
from dataclasses import dataclass

import numpy as np
import shapely
from affine import Affine
from odc.geo.geobox import GeoBox
from pyproj import Transformer
from rasterio.features import rasterize
from shapely.geometry.base import BaseGeometry

WGS84 = "EPSG:4326"


@dataclass(frozen=True)
class Grid:
    """A north-up grid. `x0` is the west edge and `y1` the north edge, in metres (fire UTM)."""

    epsg: int
    x0: float
    y1: float
    width: int
    height: int
    res_m: float

    @property
    def crs(self) -> str:
        return f"EPSG:{self.epsg}"

    @property
    def shape(self) -> tuple[int, int]:
        """(height, width) in pixels."""
        return (self.height, self.width)

    @property
    def transform(self) -> Affine:
        return Affine(self.res_m, 0.0, self.x0, 0.0, -self.res_m, self.y1)

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """(west, south, east, north) in metres (fire UTM)."""
        return (
            self.x0,
            self.y1 - self.height * self.res_m,
            self.x0 + self.width * self.res_m,
            self.y1,
        )

    def geobox(self) -> GeoBox:
        return GeoBox(self.shape, self.transform, self.crs)


def geometry_mask(geom: BaseGeometry, grid: Grid) -> np.ndarray:
    """True for every pixel whose centre is inside `geom` (same CRS as the grid). Shape (H, W)."""
    return rasterize(
        [(geom, 1)],
        out_shape=grid.shape,
        transform=grid.transform,
        fill=0,
        all_touched=False,
        dtype="uint8",
    ).astype(bool)


def utm_zone(lon_deg: float) -> int:
    """UTM zone from a longitude in degrees east: floor((lon + 180) / 6) + 1."""
    return int(math.floor((lon_deg + 180.0) / 6.0)) + 1


def utm_epsg(lon_deg: float, epsg_base: int) -> int:
    """EPSG code of WGS 84 / UTM north for a longitude; `epsg_base` is 32600."""
    return epsg_base + utm_zone(lon_deg)


def reproject_geometry(geom: BaseGeometry, src_crs: str, dst_crs: str) -> BaseGeometry:
    """Transform every vertex of a geometry from `src_crs` to `dst_crs` (x = east, y = north)."""
    transformer = Transformer.from_crs(src_crs, dst_crs, always_xy=True)

    def _apply(xy: np.ndarray) -> np.ndarray:
        x, y = transformer.transform(xy[:, 0], xy[:, 1])
        return np.column_stack([x, y])

    return shapely.transform(geom, _apply)


def aoi_footprint(grid: Grid, dst_crs: str) -> BaseGeometry:
    """Footprint of a fire grid (its AOI) as a polygon in `dst_crs` (EPSG:5070 for cross-fire work).

    The grid box (metres, fire UTM) gets a vertex every 100 pixels before the reprojection,
    so the edges follow the curvature of the projection change.
    """
    box = shapely.box(*grid.bounds).segmentize(grid.res_m * 100.0)
    return reproject_geometry(box, grid.crs, dst_crs)


def snap_outward(
    bounds: tuple[float, float, float, float], res_m: float
) -> tuple[float, float, float, float]:
    """Move (west, south, east, north) outward to multiples of `res_m` (metres)."""
    west, south, east, north = bounds
    return (
        math.floor(west / res_m) * res_m,
        math.floor(south / res_m) * res_m,
        math.ceil(east / res_m) * res_m,
        math.ceil(north / res_m) * res_m,
    )


def grid_from_bounds(
    bounds: tuple[float, float, float, float], epsg: int, res_m: float, buffer_m: float = 0.0
) -> Grid:
    """Grid that covers `bounds` (metres, CRS `epsg`) buffered by `buffer_m`, snapped outward."""
    west, south, east, north = bounds
    west, south, east, north = snap_outward(
        (west - buffer_m, south - buffer_m, east + buffer_m, north + buffer_m), res_m
    )
    width = int(round((east - west) / res_m))
    height = int(round((north - south) / res_m))
    if width <= 0 or height <= 0:
        raise ValueError(f"empty grid from bounds {bounds}")
    return Grid(epsg=epsg, x0=west, y1=north, width=width, height=height, res_m=res_m)


def grid_for_geometry(
    geom: BaseGeometry,
    geom_crs: str,
    res_m: float,
    buffer_m: float,
    epsg_base: int,
    epsg: int | None = None,
) -> Grid:
    """Grid for a fire perimeter or an AOI polygon.

    The UTM zone comes from the centroid longitude of the geometry unless `epsg` is given.
    The envelope is taken in the fire UTM CRS, buffered by `buffer_m` metres
    (8,000 m for a training fire, 0 m for a supplied AOI) and snapped outward to `res_m`.
    """
    if geom.is_empty:
        raise ValueError("empty geometry")
    if epsg is None:
        lon_deg = reproject_geometry(geom, geom_crs, WGS84).centroid.x
        epsg = utm_epsg(lon_deg, epsg_base)
    utm_geom = reproject_geometry(geom, geom_crs, f"EPSG:{epsg}")
    return grid_from_bounds(utm_geom.bounds, epsg, res_m, buffer_m)


def build_table(root, cfg):  # noqa: ANN001, ANN201 - imported lazily to keep this module light
    """Grids of the sampled fires, Pine Gulch and First Point (`grids/grids_v1.parquet`)."""
    import geopandas as gpd
    import pandas as pd
    import pyogrio

    res = float(cfg["grid"]["res_m"])
    buffer_m = float(cfg["grid"]["aoi_buffer_m"])
    base = int(cfg["conventions"]["utm_epsg_base"])
    splits = gpd.read_parquet(root / "splits" / "splits_v1.parquet")
    mtbs = gpd.read_file(root / cfg["sources"]["mtbs_5070"], engine="pyogrio")
    pine_id = cfg["dev_fires"]["pine_gulch"]["event_id"]
    pine = mtbs[mtbs["Event_ID"] == pine_id]
    fires = pd.concat([splits[["Event_ID", "geometry"]], pine[["Event_ID", "geometry"]]])
    crs = str(splits.crs)
    rows = []
    for event, geom in zip(fires["Event_ID"], fires["geometry"], strict=True):
        grid = grid_for_geometry(geom, crs, res, buffer_m, base)
        rows.append({"Event_ID": event, "aoi_src": "perimeter", **_row(grid)})
    fire = cfg["dev_fires"]["first_point"]
    aoi = pyogrio.read_dataframe(root / fire["aoi"])
    grid = grid_for_geometry(aoi.geometry.iloc[0], str(aoi.crs), res, 0.0, base)
    rows.append({"Event_ID": fire["event_id"], "aoi_src": "aoi", **_row(grid)})
    return pd.DataFrame(rows).drop_duplicates("Event_ID").sort_values("Event_ID")


def _row(grid: Grid) -> dict:
    return {
        "epsg": grid.epsg,
        "x0": grid.x0,
        "y1": grid.y1,
        "height": grid.height,
        "width": grid.width,
        "res_m": grid.res_m,
    }


def main(argv: list[str] | None = None) -> int:
    import argparse

    from burnmap.config import data_root, load_config

    parser = argparse.ArgumentParser(description="Write grids/grids_v1.parquet.")
    parser.add_argument("--root", default=None, help="data root; default: BURNMAP_DATA")
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)
    root = data_root(args.root)
    table = build_table(root, load_config(args.config).values)
    out = root / "grids" / "grids_v1.parquet"
    out.parent.mkdir(exist_ok=True)
    table.to_parquet(out, index=False)
    pixels = (table["height"] * table["width"]).sum()
    print(f"wrote {out}: {len(table)} fires, {pixels / 1e6:.1f} million pixels in total")
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
