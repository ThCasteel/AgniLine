"""Network smoke test of the imagery module.

    uv run python -m burnmap.imagery.smoke --root "$DATA" --config configs/data_v1.yaml \
        --fires pine_gulch,first_point

The command exits non-zero and prints the failed check on any failure.

First Point is loaded in three forms: explicit days, supplied item IDs, and the supplied
GeoTIFFs. The event-date form needs FIRMS dates and is not run here. Pine Gulch is selected
and loaded by the scene selection rule in the `s2l2a` tier; it needs its MTBS perimeter and
event dates (the outputs of `burnmap.data.pool`, `burnmap.data.grids` and
`burnmap.data.event_dates`).
"""

import argparse
import datetime as dt
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyogrio

from burnmap.config import data_root, load_config
from burnmap.data.grids import Grid, geometry_mask, grid_for_geometry, reproject_geometry
from burnmap.imagery import local, masks, select, stac
from burnmap.imagery.radiometry import s2_offset_dn, stored_to_reflectance
from burnmap.imagery.types import DayImage


class SmokeFailure(Exception):
    pass


def check(condition: bool, message: str) -> None:
    if not condition:
        raise SmokeFailure(message)
    print(f"  ok: {message}")


def check_image(image: DayImage, grid: Grid, cfg: dict[str, Any], expect_offset: bool) -> None:
    """Assertions on one loaded image."""
    limits = cfg["checks"]
    refl = cfg["conventions"]["reflectance"]
    check(image.stored.shape == (len(cfg["bands"]), *grid.shape), "raster is on the fire grid")
    check(image.valid.any(), "image has valid pixels")
    if image.baselines:
        offsets = {s2_offset_dn(b, cfg["s2l2a"]) != 0 for b in image.baselines}
        check(offsets == {expect_offset}, f"baseline class as expected ({image.baselines})")
    rho = stored_to_reflectance(image.stored, refl)
    lo, hi = limits["smoke_percentile_range"]
    for index, band in enumerate(cfg["bands"]):
        p1, p99 = np.nanpercentile(rho[index], [1, 99])
        check(lo <= p1 and p99 <= hi, f"{band}: p1 {p1:.4f}, p99 {p99:.4f} inside [{lo}, {hi}]")
    blue_lo, blue_hi = limits["smoke_blue_p1_range"]
    blue_p1 = float(np.nanpercentile(rho[cfg["bands"].index("blue")], 1))
    check(blue_lo <= blue_p1 <= blue_hi, f"blue p1 {blue_p1:.4f} inside [{blue_lo}, {blue_hi}]")


def find_local_file(folder: Path, day: dt.date) -> Path:
    matches = [
        path
        for path in sorted(folder.glob("*.tif"))
        if not path.name.startswith("._") and local.date_from_name(path.name) == day
    ]
    if len(matches) != 1:
        raise SmokeFailure(f"{folder}: {len(matches)} GeoTIFFs for day {day}")
    return matches[0]


def compare(a: DayImage, b: DayImage, cfg: dict[str, Any], label: str) -> None:
    """Print the per-band reflectance difference a - b on pixels that are valid in both."""
    refl = cfg["conventions"]["reflectance"]
    both = a.valid & b.valid
    diff = stored_to_reflectance(a.stored, refl) - stored_to_reflectance(b.stored, refl)
    print(f"  {label}: {int(both.sum())} common valid pixels")
    for index, band in enumerate(cfg["bands"]):
        values = diff[index][both]
        absolute = np.abs(values)
        print(
            f"    {band:7s} median {np.median(values):+.4f}  "
            f"median|d| {np.median(absolute):.4f}  p95|d| {np.percentile(absolute, 95):.4f}"
        )


def smoke_first_point(root: Path, cfg: dict[str, Any]) -> None:
    fire = cfg["dev_fires"]["first_point"]
    res = float(cfg["grid"]["res_m"])
    aoi = pyogrio.read_dataframe(root / fire["aoi"])
    geom = aoi.geometry.iloc[0]
    grid = grid_for_geometry(
        geom, str(aoi.crs), res, 0.0, cfg["conventions"]["utm_epsg_base"], fire["epsg"]
    )
    zone = geometry_mask(reproject_geometry(geom, str(aoi.crs), grid.crs), grid)
    lon = stac.grid_centre_lon(grid)
    print(f"first_point grid: EPSG:{grid.epsg} x0={grid.x0} y1={grid.y1} shape={grid.shape}")
    print(f"  AOI covers {zone.mean():.3f} of the grid")
    check(grid.epsg == fire["epsg"], f"EPSG is {fire['epsg']}")

    client = stac.open_catalog(cfg)
    collection = cfg["s2l2a"]["collection"]
    images: dict[str, DayImage] = {}
    scls: dict[str, np.ndarray] = {}
    for side, role in (("pre", "pre_near"), ("post", "post_early")):
        day = dt.date.fromisoformat(fire["clear_pair"][side])
        print(f"\n[{role}] explicit day {day}")
        start = time.monotonic()
        found = {it.id: it for it in stac.search_items(client, [collection], grid, day, day)}
        infos = select.items_of_day([stac.item_info(it, cfg) for it in found.values()], day, lon)
        check(len(infos) > 0, f"{len(infos)} items on solar day {day}")
        items = [found[info.id] for info in infos]
        scl = stac.load_scl(items, grid, cfg)
        valid_core = masks.valid_fraction(~masks.scl_invalid(scl, cfg["s2l2a"]), zone)
        print(f"  valid fraction over the AOI from SCL: {valid_core:.3f}")
        image = stac.load_s2_day(items, grid, cfg, scl=scl)
        print(f"  items: {image.item_ids}")
        print(f"  loaded in {time.monotonic() - start:.1f} s")
        check_image(image, grid, cfg, expect_offset=True)
        images[role], scls[role] = image, scl

        print(f"[{role}] supplied item IDs (one item given, other tiles of the overpass added)")
        first = stac.items_by_id(client, collection, [image.item_ids[0]])
        mates = {it.id: it for it in stac.overpass_mates(client, first[0], grid, collection, cfg)}
        expanded, added = select.expand_supplied(
            [stac.item_info(first[0], cfg)],
            lambda _info, mates=mates: [stac.item_info(it, cfg) for it in mates.values()],
            strict=False,
        )
        by_id = {first[0].id: first[0], **mates}
        again = stac.load_s2_day([by_id[info.id] for info in expanded], grid, cfg)
        print(f"  added tiles: {added}")
        check(sorted(again.item_ids) == sorted(image.item_ids), "same item set as the day search")
        check(np.array_equal(again.stored, image.stored), "identical reflectance arrays")
        check(np.array_equal(again.qa, image.qa), "identical QA arrays")

        print(f"[{role}] supplied GeoTIFF")
        path = find_local_file(root / fire[f"{side}_dir"], day)
        from_file = local.local_image(path, grid, cfg, scl=scl, scl_item_ids=image.item_ids)
        footprint = local.footprint_grid(path, res, cfg["conventions"]["utm_epsg_base"])
        print(f"  file {path.name}; raster footprint grid shape {footprint.shape}")
        check(from_file.day == day, f"day from the file name is {day}")
        check(from_file.flags == [], "SCL of the same solar day was used (no flag F07)")
        check_image(from_file, grid, cfg, expect_offset=True)
        compare(from_file, image, cfg, "supplied file minus Planetary Computer")
        no_scl = local.local_image(path, grid, cfg)
        check(no_scl.flags == [local.FLAG_F07], "without SCL the brightness screen sets flag F07")
        screen_valid = masks.valid_fraction(no_scl.valid, zone)
        print(f"  valid fraction over the AOI with the brightness screen: {screen_valid:.3f}")

    print("\nnot run: the event-date form for First Point (needs FIRMS dates)")


def smoke_pine_gulch(root: Path, cfg: dict[str, Any]) -> None:
    """Select and load `pre_near` and `post_early` of Pine Gulch by the scene selection rule."""
    from burnmap.data import stage  # lazy: the stager imports this package

    event_id = cfg["dev_fires"]["pine_gulch"]["event_id"]
    for name in (
        "splits/splits_v1.parquet",
        "grids/grids_v1.parquet",
        "dates/event_dates_v1.parquet",
    ):
        if not (root / name).is_file():
            raise SmokeFailure(f"pine_gulch: {name} is missing (run pool, grids, event_dates)")
    fire = stage.fire_record(root, cfg, event_id)
    grid: Grid = fire["grid"]
    print(f"\npine_gulch grid: EPSG:{grid.epsg} x0={grid.x0} y1={grid.y1} shape={grid.shape}")
    print(f"  t0 {fire['t0']}, t1 {fire['t1']} ({fire['date_src']})")
    check(grid.epsg == cfg["dev_fires"]["pine_gulch"]["epsg"], "EPSG is 32612")
    start = time.monotonic()
    try:
        images, fractions = stage.select_and_load_tier(
            fire, cfg, stac.TIER_S2, roles=list(cfg["canonical_pair"])
        )
    except stage.Rejection as error:
        raise SmokeFailure(f"pine_gulch: {error}") from error
    print(f"  selected and loaded in {time.monotonic() - start:.1f} s")
    for role, image in images.items():
        print(f"[{role}] day {image.day}, valid core {fractions[role]:.3f}, items {image.item_ids}")
        check_image(image, grid, cfg, expect_offset=False)

    post = images[cfg["canonical_pair"][1]]
    inside = geometry_mask(fire["perimeter_utm"], grid) & post.valid
    water = (post.qa >> int(cfg["qa_bits"]["water"])) & 1 == 1
    share = float(water[inside].mean()) if inside.any() else 0.0
    limit = float(cfg["checks"]["smoke_max_water_frac"])
    check(
        share <= limit, f"water flag inside the perimeter on the post date: {share:.4f} <= {limit}"
    )


FIRES = {"first_point": smoke_first_point, "pine_gulch": smoke_pine_gulch}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default=None, help="data root; default: BURNMAP_DATA")
    parser.add_argument("--config", required=True)
    parser.add_argument("--fires", required=True, help="comma-separated: pine_gulch,first_point")
    args = parser.parse_args(argv)
    root = data_root(args.root)
    cfg = load_config(args.config).values
    failed = False
    for name in args.fires.split(","):
        try:
            FIRES[name.strip()](root, cfg)
        except SmokeFailure as error:
            print(f"FAILED: {error}")
            failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
