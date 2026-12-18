"""COG GeoTIFF output.

Every raster of a fire is a COG on the identical fire grid. After each write the file is read
back and its CRS, transform, shape, dtype, nodata and pixels are checked.
"""

import re
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.io import MemoryFile
from rasterio.shutil import copy as rio_copy

from burnmap.data.grids import Grid

# GDAL names of the TIFF predictor numbers. The number comes from the config.
_PREDICTOR_NAMES = {1: "NO", 2: "STANDARD", 3: "FLOATING_POINT"}
# rio-cogeo errors that come from its test "block width == image width" (see `is_valid_cog`).
_NOT_TILED = re.compile(
    r"The file is greater than 512xH or 512xW, but is not tiled|Overview of index \d+ is not tiled"
)


def write_cog(
    path: str | Path,
    data: np.ndarray,
    grid: Grid,
    nodata: int | None,
    descriptions: list[str] | None,
    kind: str,
    cog_cfg: dict[str, Any],
    tags: dict[str, str] | None = None,
) -> Path:
    """Write `data` (shape (bands, H, W) or (H, W)) as a COG on `grid` and verify it.

    `kind` is "reflectance", "qa" or "label"; it selects the overview resampling
    (average for reflectance, nearest for class and QA layers).
    """
    path = Path(path)
    array = data[np.newaxis] if data.ndim == 2 else data
    if array.shape[1:] != grid.shape:
        raise ValueError(f"array shape {array.shape[1:]} is not the grid shape {grid.shape}")
    if descriptions is not None and len(descriptions) != array.shape[0]:
        raise ValueError("one description per band is required")

    profile = {
        "driver": "GTiff",
        "height": grid.height,
        "width": grid.width,
        "count": array.shape[0],
        "dtype": array.dtype.name,
        "crs": CRS.from_epsg(grid.epsg),
        "transform": grid.transform,
        "nodata": nodata,
    }
    options = {
        "COMPRESS": str(cog_cfg["compress"]),
        "PREDICTOR": _PREDICTOR_NAMES[int(cog_cfg["predictor"])],
        "BLOCKSIZE": int(cog_cfg["blocksize"]),
        "OVERVIEW_RESAMPLING": str(cog_cfg["overview_resampling"][kind]).upper(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with MemoryFile() as memory:
        with memory.open(**profile) as dataset:
            dataset.write(array)
            if descriptions is not None:
                dataset.descriptions = tuple(descriptions)
            if tags:
                dataset.update_tags(**tags)
        with memory.open() as source:
            rio_copy(source, path, driver="COG", **options)

    verify_raster(path, grid, array, nodata, descriptions)
    return path


def verify_raster(
    path: str | Path,
    grid: Grid,
    expected: np.ndarray | None,
    nodata: int | None,
    descriptions: list[str] | None = None,
) -> None:
    """Read a raster back and assert CRS, transform, shape, dtype, nodata and pixel values."""
    with rasterio.open(path) as dataset:
        if dataset.crs is None or dataset.crs.to_epsg() != grid.epsg:
            raise AssertionError(f"{path}: CRS {dataset.crs} is not EPSG:{grid.epsg}")
        if tuple(dataset.transform)[:6] != tuple(grid.transform)[:6]:
            raise AssertionError(f"{path}: transform {dataset.transform} is not {grid.transform}")
        if (dataset.height, dataset.width) != grid.shape:
            raise AssertionError(f"{path}: shape {(dataset.height, dataset.width)} != {grid.shape}")
        if dataset.nodata != nodata and not (dataset.nodata is None and nodata is None):
            raise AssertionError(f"{path}: nodata {dataset.nodata} is not {nodata}")
        if descriptions is not None and list(dataset.descriptions) != list(descriptions):
            raise AssertionError(f"{path}: band descriptions {dataset.descriptions}")
        if expected is not None:
            array = expected[np.newaxis] if expected.ndim == 2 else expected
            if dataset.dtypes[0] != array.dtype.name or dataset.count != array.shape[0]:
                raise AssertionError(f"{path}: dtype or band count differs")
            if not np.array_equal(dataset.read(), array):
                raise AssertionError(f"{path}: pixel values differ after the write")


def is_valid_cog(path: str | Path, blocksize: int) -> tuple[bool, list[str]]:
    """Check that a file is a COG. Returns (valid, problems); `problems` is empty when valid.

    Valid when rio-cogeo `cog_validate` finds no error. Also valid when every rio-cogeo error
    is a "not tiled" error ("The file is greater than 512xH or 512xW, but is not tiled" or
    "Overview of index N is not tiled") and GDAL shows that the file is a tiled COG:
    - `LAYOUT=COG` in the IMAGE_STRUCTURE metadata. GDAL reports it for a file with its COG
      header (IFDs before the data, blocks in row-major order) that was not changed after it
      was written. A striped GTiff does not get it, also when it is written with
      COPY_SRC_OVERVIEWS (GDAL 3.12.2, checked 2026-11-24), and
    - every band of the image and of every overview has blocks of `blocksize` x `blocksize`
      pixels (`cog.blocksize` of the data config).
    Why: rio-cogeo calls a level "not tiled" when its block width equals its width. A tiled
    image or overview that is exactly one block wide and more than one block high (for example
    an image 512 x 700 px, or the first overview, 512 px wide, of an image 1024 or 1025 px
    wide) fails that test, although its tiles are correct. Any other rio-cogeo error makes the
    file invalid.
    """
    from rio_cogeo.cogeo import cog_validate

    _, errors, _ = cog_validate(path, quiet=True)
    if not errors:
        return True, []
    if not all(_NOT_TILED.fullmatch(error) for error in errors):
        return False, errors
    block = (blocksize, blocksize)
    with rasterio.open(path) as dataset:
        layout = dataset.tags(ns="IMAGE_STRUCTURE").get("LAYOUT")
        levels = len(dataset.overviews(1))
        blocks = set(dataset.block_shapes)
    for level in range(levels):
        with rasterio.open(path, OVERVIEW_LEVEL=level) as overview:
            blocks |= set(overview.block_shapes)
    problems = []
    if layout != "COG":
        problems.append(f"GDAL layout is {layout!r}, not 'COG'")
    if blocks != {block}:
        problems.append(f"blocks {sorted(blocks)} are not {block} px")
    if problems:
        return False, errors + problems
    return True, []


def read_raster(path: str | Path) -> tuple[np.ndarray, Grid, int | None, tuple[str | None, ...]]:
    """Read a raster of a fire stack. Returns (array (bands, H, W), grid, nodata, descriptions)."""
    with rasterio.open(path) as dataset:
        transform = dataset.transform
        if transform.b != 0 or transform.d != 0 or transform.a != -transform.e:
            raise ValueError(f"{path}: not a north-up grid with square pixels")
        epsg = dataset.crs.to_epsg() if dataset.crs is not None else None
        if epsg is None:
            raise ValueError(f"{path}: no EPSG code")
        grid = Grid(
            epsg=epsg,
            x0=transform.c,
            y1=transform.f,
            width=dataset.width,
            height=dataset.height,
            res_m=transform.a,
        )
        nodata = None if dataset.nodata is None else int(dataset.nodata)
        return dataset.read(), grid, nodata, dataset.descriptions
