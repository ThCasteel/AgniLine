"""Stage one fire: write its stack to `stacks/<split>/<Event_ID>/`.

    uv run python -m burnmap.data.stage --root "$DATA" --config configs/data_v1.yaml \
        --event-id <Event_ID>

Sampled fires and Pine Gulch: event dates from `dates/event_dates_v1.parquet`, image roles by
the scene selection rule (`burnmap.imagery.select`), MTBS label. The tiers are tried in the
order of `tiers` (`s2l2a`, then `hls`); a fire never mixes tiers. First Point: the supplied
GeoTIFFs (`--source local`) or Planetary Computer on the same two days (`--source stac`); it
has no perimeter, so it is staged without `label.tif`.

Every staged fire ends in exactly one of a stack with `.complete` or a rejection row
`qa/rejections/<Event_ID>.json` (R04 to R09, with `tiers_tried`). A fire whose stack has
`.complete` is skipped, First Point too, unless `--force` is given. Before any load the fire
grid is checked (R06: affine and CRS). On failure the R06 row is written and the process exits
with `R06_EXIT_STATUS`, so that a job array can cancel all its tasks.

Exit status: 0 when the fire is staged, skipped or rejected with a row; `R06_EXIT_STATUS` after
an R06 rejection; any other value is a failure without a row (for example a network error).

Outputs, all rasters on the identical fire grid: `<role>.tif` (6 x int16, nodata -32768),
`<role>_qa.tif` (uint8), `label.tif` (uint8), `meta.json`, `quicklook.png`, `.complete`
(written last). `meta.json` holds STAC item IDs and never a URL.
"""

import argparse
import datetime as dt
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import shapely
from shapely.geometry.base import BaseGeometry

from burnmap.config import Config, data_root, load_config
from burnmap.data.grids import Grid, geometry_mask, grid_for_geometry, reproject_geometry
from burnmap.data.labels import LabelResult, build_label, select_other_burns
from burnmap.imagery import cog, local, masks, select
from burnmap.imagery.radiometry import stored_to_reflectance
from burnmap.imagery.types import DayImage

REPO = Path(__file__).resolve().parents[3]
COMPLETE = ".complete"
REJECTED = 3  # return value of `stage_fire` for a rejected fire
# Exit status of `main` (and return value of `stage_fire`) after an R06 rejection: the fire grid
# has a wrong affine or CRS. A job array script that cancels the whole array on this status must
# use the same number.
R06_EXIT_STATUS = 6
GRID_REJECTION = "R06"
TIER_OK = "ok"  # outcome of a tier in `tiers_tried` that gave every required role
STEP_IMAGERY = "8"  # `step` of a rejection row: grid check and imagery
STEP_LABEL = "9"  # label checks (R08, R09)
# Key of the fire record and of meta.json: "<tier>/<role>" -> texts of the skipped candidates.
SKIPPED_DAYS = "skipped_days"


def git_commit() -> str:
    """HEAD commit of the repository; `-dirty` is added when tracked files have changes."""
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=REPO,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        return f"{head}-dirty" if status else head
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def lock_sha256() -> str:
    lock = REPO / "uv.lock"
    return hashlib.sha256(lock.read_bytes()).hexdigest() if lock.is_file() else "unknown"


def write_quicklook(
    path: Path,
    images: dict[str, DayImage],
    pair: tuple[str, str],
    label: np.ndarray | None,
    cfg: dict[str, Any],
) -> None:
    """Pre and post false colour (swir22, nir, red) with one shared 2-98% stretch."""
    import matplotlib

    matplotlib.use("Agg")  # no display is needed on a compute node
    import matplotlib.pyplot as plt

    refl = cfg["conventions"]["reflectance"]
    indexes = [cfg["bands"].index(name) for name in cfg["quicklook"]["rgb"]]
    panels = {role: stored_to_reflectance(images[role].stored, refl)[indexes] for role in pair}
    lo_pct, hi_pct = cfg["quicklook"]["stretch_percent"]
    limits = []
    for band in range(3):
        values = np.concatenate([panels[role][band].ravel() for role in pair])
        values = values[np.isfinite(values)]
        limits.append(np.percentile(values, [lo_pct, hi_pct]) if values.size else (0.0, 1.0))

    figure, axes = plt.subplots(1, 2, figsize=(12, 6.2), constrained_layout=True)
    for axis, role in zip(axes, pair, strict=True):
        rgb = np.zeros((*panels[role].shape[1:], 3), dtype=np.float32)
        for band, (lo, hi) in enumerate(limits):
            scaled = (panels[role][band] - lo) / max(float(hi - lo), 1e-6)
            rgb[..., band] = np.clip(np.nan_to_num(scaled, nan=0.0), 0.0, 1.0)
        axis.imshow(rgb, interpolation="nearest")
        if label is not None:
            axis.contour(
                label == cfg["labels"]["burned"], levels=[0.5], colors="yellow", linewidths=0.6
            )
        axis.set_title(f"{role}  {images[role].day.isoformat()}")
        axis.set_axis_off()
    figure.savefig(path, dpi=110)
    plt.close(figure)


def write_stack(
    out_dir: Path,
    grid: Grid,
    images: dict[str, DayImage],
    label: LabelResult | None,
    meta: dict[str, Any],
    cfg: dict[str, Any],
) -> Path:
    """Write the rasters, `meta.json`, the quicklook and, last, the `.complete` marker."""
    refl = cfg["conventions"]["reflectance"]
    out_dir.mkdir(parents=True, exist_ok=True)
    marker = out_dir / COMPLETE
    marker.unlink(missing_ok=True)
    if label is not None and label.code is not None:
        raise ValueError(
            f"the label has rejection code {label.code}; write a rejection row, not a stack"
        )
    for role, image in images.items():
        cog.write_cog(
            out_dir / f"{role}.tif",
            image.stored,
            grid,
            int(refl["nodata"]),
            list(cfg["bands"]),
            "reflectance",
            cfg["cog"],
        )
        cog.write_cog(out_dir / f"{role}_qa.tif", image.qa, grid, None, ["qa"], "qa", cfg["cog"])
    if label is not None:
        cog.write_cog(
            out_dir / "label.tif", label.label, grid, None, ["label"], "label", cfg["cog"]
        )

    text = json.dumps(meta, indent=2, sort_keys=True)
    if "://" in text or "sig=" in text:
        raise ValueError("meta.json must hold item IDs only, never a URL or a signature")
    (out_dir / "meta.json").write_text(text + "\n")

    pair = tuple(role for role in cfg["canonical_pair"] if role in images)
    if len(pair) == 2:
        write_quicklook(
            out_dir / "quicklook.png", images, pair, None if label is None else label.label, cfg
        )
    marker.write_text(dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ") + "\n")
    return out_dir


def build_meta(
    event_id: str,
    split: str,
    grid: Grid,
    images: dict[str, DayImage],
    valid_core: dict[str, float],
    label: LabelResult | None,
    config: Config,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The manifest row of one fire.

    A role whose selection skipped a candidate with a missing asset has the key `skipped` in
    its `roles` entry: one text per skipped candidate, "<day> <collection>: <reason>". The
    skips of every tier and role tried, also of a role or tier that ended without an image, go
    to the top-level key `skipped_days` through `extra` (`skipped_days`).
    """
    flags = sorted({flag for image in images.values() for flag in image.flags})
    tiers = sorted({image.tier for image in images.values()})
    if len(tiers) != 1:
        raise ValueError(f"a fire never mixes tiers: {tiers}")
    meta: dict[str, Any] = {
        "Event_ID": event_id,
        "split": split,
        "tier": tiers[0],
        "epsg": grid.epsg,
        "affine": [grid.res_m, 0.0, grid.x0, 0.0, -grid.res_m, grid.y1],
        "shape": [grid.height, grid.width],
        "roles": {
            role: {
                "day": image.day.isoformat(),
                "item_ids": image.item_ids,
                "source": image.source,
                "valid_core": round(valid_core[role], 6),
                "valid_grid": round(float(image.valid.mean()), 6),
                "s2_baselines": sorted(image.baselines),
            }
            for role, image in images.items()
        },
        "s2_baselines": sorted({b for image in images.values() for b in image.baselines}),
        "flags": flags,
        "label": None if label is None else label.stats(),
        "git_commit": git_commit(),
        "config_sha256": config.sha256,
        "lock_sha256": lock_sha256(),
        "build_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    for role, image in images.items():
        if image.skipped:
            meta["roles"][role]["skipped"] = list(image.skipped)
    meta.update(extra or {})
    return meta


def record_skips(fire: dict[str, Any], tier: str, role: str, lines: list[str]) -> None:
    """Keep the skipped candidates of one role in one tier in the fire record."""
    if lines:
        fire.setdefault(SKIPPED_DAYS, {})[f"{tier}/{role}"] = list(lines)


def skipped_days(fire: dict[str, Any]) -> dict[str, Any]:
    """`{"skipped_days": {"<tier>/<role>": [texts]}}` for meta.json, or {} when none."""
    found = fire.get(SKIPPED_DAYS) or {}
    return {SKIPPED_DAYS: dict(sorted(found.items()))} if found else {}


def stage_supplied_pair(
    out_dir: Path,
    event_id: str,
    split: str,
    pre_file: Path,
    post_file: Path,
    aoi: BaseGeometry | None,
    aoi_crs: str | None,
    config: Config,
    scl: dict[str, np.ndarray] | None = None,
    scl_item_ids: dict[str, list[str]] | None = None,
    pre_day: dt.date | None = None,
    post_day: dt.date | None = None,
    epsg: int | None = None,
) -> Path:
    """Stage a fire from two supplied GeoTIFFs instead of a STAC search.

    The AOI is `aoi` when given, else the raster footprint of the pre-fire file. `scl` maps a
    role to its scene classification on the fire grid; without it the brightness screen and
    flag F07 are used.
    """
    cfg = config.values
    res = float(cfg["grid"]["res_m"])
    base = cfg["conventions"]["utm_epsg_base"]
    if aoi is not None and aoi_crs is not None:
        grid = grid_for_geometry(aoi, aoi_crs, res, 0.0, base, epsg)
        zone = geometry_mask(reproject_geometry(aoi, aoi_crs, grid.crs), grid)
    else:
        grid = local.footprint_grid(pre_file, res, base)
        zone = np.ones(grid.shape, dtype=bool)

    roles = cfg["canonical_pair"]
    files = dict(zip(roles, (pre_file, post_file), strict=True))
    days = dict(zip(roles, (pre_day, post_day), strict=True))
    images = {
        role: local.local_image(
            files[role],
            grid,
            cfg,
            day=days[role],
            scl=(scl or {}).get(role),
            scl_item_ids=(scl_item_ids or {}).get(role),
        )
        for role in roles
    }
    if images[roles[0]].day >= images[roles[1]].day:
        raise ValueError("the pre-fire image must be earlier than the post-fire image")
    valid_core = {role: masks.valid_fraction(image.valid, zone) for role, image in images.items()}
    meta = build_meta(
        event_id,
        split,
        grid,
        images,
        valid_core,
        None,
        config,
        {"date_src": "supplied", "t0": None, "t1": None, "input_form": "local_geotiff"},
    )
    return write_stack(out_dir, grid, images, None, meta, cfg)


def stage_first_point(root: Path, config: Config, source: str) -> int:
    """Stage First Point on its clear pair, from the supplied files or from Planetary Computer.

    Returns 0 (staged) or `R06_EXIT_STATUS` (the grid failed the R06 check; a row is written).
    """
    from burnmap.imagery import stac  # network code is imported only when it is needed

    cfg = config.values
    fire = cfg["dev_fires"]["first_point"]
    event_id, split = fire["event_id"], "dev"
    out_dir = root / "stacks" / split / event_id
    aoi_frame = pyogrio.read_dataframe(root / fire["aoi"])
    aoi, aoi_crs = aoi_frame.geometry.iloc[0], str(aoi_frame.crs)
    res = float(cfg["grid"]["res_m"])
    grid = grid_for_geometry(
        aoi, aoi_crs, res, 0.0, cfg["conventions"]["utm_epsg_base"], fire["epsg"]
    )
    problems = grid_problems(grid, cfg)
    if problems:
        rejection = Rejection(GRID_REJECTION, STEP_IMAGERY, "; ".join(problems), tiers_tried={})
        (out_dir / COMPLETE).unlink(missing_ok=True)
        write_rejection(root, {"event_id": event_id, "split": split, "design": {}}, rejection, cfg)
        print(f"rejected {event_id}: {rejection}")
        return R06_EXIT_STATUS
    zone = geometry_mask(reproject_geometry(aoi, aoi_crs, grid.crs), grid)
    lon = stac.grid_centre_lon(grid)
    client = stac.open_catalog(cfg)
    collection = cfg["s2l2a"]["collection"]
    roles = cfg["canonical_pair"]
    days = {
        roles[0]: dt.date.fromisoformat(fire["clear_pair"]["pre"]),
        roles[1]: dt.date.fromisoformat(fire["clear_pair"]["post"]),
    }
    folders = {roles[0]: root / fire["pre_dir"], roles[1]: root / fire["post_dir"]}

    images: dict[str, DayImage] = {}
    for role in roles:
        day = days[role]
        found = {it.id: it for it in stac.search_items(client, [collection], grid, day, day)}
        infos = select.items_of_day([stac.item_info(it, cfg) for it in found.values()], day, lon)
        items = [found[info.id] for info in infos]
        if source == "stac":
            if not items:
                raise SystemExit(f"{event_id}: no {collection} items on {day}")
            images[role] = stac.load_s2_day(items, grid, cfg)
        else:
            matches = [
                p
                for p in sorted(folders[role].glob("*.tif"))
                if not p.name.startswith("._") and local.date_from_name(p.name) == day
            ]
            if len(matches) != 1:
                raise SystemExit(f"{folders[role]}: {len(matches)} GeoTIFFs for day {day}")
            scl = stac.load_scl(items, grid, cfg) if items else None
            images[role] = local.local_image(
                matches[0],
                grid,
                cfg,
                day=day,
                scl=scl,
                scl_item_ids=sorted(it.id for it in items) if items else None,
            )
    valid_core = {role: masks.valid_fraction(image.valid, zone) for role, image in images.items()}
    form = "explicit_days" if source == "stac" else "local_geotiff"
    meta = build_meta(
        event_id,
        split,
        grid,
        images,
        valid_core,
        None,
        config,
        {"date_src": "supplied", "t0": None, "t1": None, "input_form": form},
    )
    write_stack(out_dir, grid, images, None, meta, cfg)
    (root / "qa" / "rejections" / f"{event_id}.json").unlink(missing_ok=True)
    print(f"staged {event_id} -> {out_dir}")
    return 0


def peak_rss_mb() -> float | None:
    """Peak resident memory of this process in MB; None where the platform does not give it."""
    try:
        import resource
    except ImportError:  # Windows
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # ru_maxrss is in bytes on macOS and in kilobytes on Linux.
    return round(peak / 1e6 if sys.platform == "darwin" else peak / 1e3, 1)


class Rejection(Exception):
    """A fire that cannot be staged. `code` is a rejection code (R04-R09).

    `fields` go to the rejection row: `tiers_tried`, `valid_pre`, `valid_post`, `area_err`.
    """

    def __init__(self, code: str, step: str, detail: str, **fields: Any) -> None:
        super().__init__(f"{code} at step {step}: {detail}")
        self.code, self.step, self.detail, self.fields = code, step, detail, fields


def fire_record(root: Path, cfg: dict[str, Any], event_id: str) -> dict[str, Any]:
    """Everything the stager needs about one fire: split, perimeter, design columns, grid, dates."""
    crs = cfg["conventions"]["vector_crs"]
    pine_id = cfg["dev_fires"]["pine_gulch"]["event_id"]
    splits = gpd.read_parquet(root / "splits" / "splits_v1.parquet")
    row = splits[splits["Event_ID"] == event_id]
    design_columns = [
        cfg["strata"]["level2"],
        cfg["strata"]["level1"],
        cfg["strata"]["level3"],
        "n_h",
        "N_h",
        "cluster",
        "reserve",
        "draw_rank",
        "design",
        "BurnBndAc",
    ]
    if len(row) == 1:
        split = str(row["split"].iloc[0])
        perimeter = row.geometry.iloc[0]
        design = {c: row[c].iloc[0] for c in design_columns}
        design = {k: (v.item() if hasattr(v, "item") else v) for k, v in design.items()}
    elif event_id == pine_id:
        mtbs = pyogrio.read_dataframe(
            root / cfg["sources"]["mtbs_5070"], where=f"Event_ID = '{event_id}'"
        )
        if len(mtbs) != 1:
            raise SystemExit(f"{event_id}: {len(mtbs)} records in mtbs_5070.gpkg")
        split, perimeter, design = "dev", mtbs.geometry.iloc[0], {}
    else:
        raise SystemExit(f"{event_id} is not a sampled fire and not a development fire")

    grids = pd.read_parquet(root / "grids" / "grids_v1.parquet").set_index("Event_ID")
    dates = pd.read_parquet(root / "dates" / "event_dates_v1.parquet").set_index("Event_ID")
    if event_id not in grids.index or event_id not in dates.index:
        raise SystemExit(f"{event_id}: no grid or no event dates; run grids and event_dates first")
    g, d = grids.loc[event_id], dates.loc[event_id]
    grid = Grid(
        int(g["epsg"]),
        float(g["x0"]),
        float(g["y1"]),
        int(g["width"]),
        int(g["height"]),
        float(g["res_m"]),
    )
    return {
        "event_id": event_id,
        "split": split,
        "perimeter_5070": perimeter,
        "perimeter_utm": reproject_geometry(perimeter, crs, grid.crs),
        "design": design,
        "grid": grid,
        "t0": pd.Timestamp(d["t0"]).date(),
        "t1": pd.Timestamp(d["t1"]).date(),
        "date_src": str(d["date_src"]),
        "date_flags": [f for f in str(d["flags"]).split(",") if f],
    }


def other_burns_utm(root: Path, cfg: dict[str, Any], fire: dict[str, Any]) -> list[BaseGeometry]:
    """The other MTBS burns in the time window that intersect the AOI, in the fire UTM CRS."""
    crs = cfg["conventions"]["vector_crs"]
    grid: Grid = fire["grid"]
    footprint = reproject_geometry(
        shapely.box(*grid.bounds).segmentize(grid.res_m * 100.0), grid.crs, crs
    )
    nearby = pyogrio.read_dataframe(root / cfg["sources"]["mtbs_all_5070"], bbox=footprint.bounds)
    others = select_other_burns(
        nearby, fire["event_id"], footprint, fire["t0"], fire["t1"], cfg["labels"]
    )
    return [reproject_geometry(geom, crs, grid.crs) for geom in others.geometry]


def check_reflectance_range(image: DayImage, role: str, cfg: dict[str, Any]) -> None:
    """R07: in a band, more than 1% of the valid pixels are outside the reflectance range."""
    lo, hi = cfg["checks"]["reflectance_range"]
    limit = float(cfg["checks"]["reflectance_range_max_frac"])
    rho = stored_to_reflectance(image.stored, cfg["conventions"]["reflectance"])
    for index, band in enumerate(cfg["bands"]):
        values = rho[index][image.valid]
        if values.size == 0:
            continue
        outside = float(((values < lo) | (values > hi)).mean())
        if outside > limit:
            raise Rejection(
                "R07", "8", f"{role} {band}: {outside:.4f} of valid pixels outside [{lo}, {hi}]"
            )


def low_severity_flag(
    images: dict[str, DayImage], label: np.ndarray, fire: dict[str, Any], cfg: dict[str, Any]
) -> bool:
    """F03: median dNBR in the label minus median dNBR in a ring 1-3 km outside is under 50."""
    from burnmap.train.baselines import nbr

    pre, post = (images[role] for role in cfg["canonical_pair"])
    scale = float(cfg["checks"]["f03_dnbr_scale"])
    dnbr = scale * (nbr(pre.stored, cfg) - nbr(post.stored, cfg))
    inner_m, outer_m = cfg["checks"]["f03_ring_m"]
    grid: Grid = fire["grid"]
    perimeter = fire["perimeter_utm"]
    ring = geometry_mask(perimeter.buffer(outer_m).difference(perimeter.buffer(inner_m)), grid)
    inside = dnbr[(label == cfg["labels"]["burned"]) & np.isfinite(dnbr)]
    outside = dnbr[ring & np.isfinite(dnbr)]
    if inside.size == 0 or outside.size == 0:
        return True
    return float(np.median(inside) - np.median(outside)) < float(cfg["checks"]["f03_min_dnbr"])


def grid_problems(grid: Grid, cfg: dict[str, Any]) -> list[str]:
    """R06 check of a fire grid, run before any load.

    The affine must be (res, 0, x0, 0, -res, y1) with res = `grid.res_m` (metres) and x0, y1
    multiples of res; the EPSG must be WGS 84 / UTM north within `conventions.utm_epsg_range`.
    Returns the problems found; an empty list means the grid is right.
    """
    res = float(cfg["grid"]["res_m"])
    lo, hi = (int(v) for v in cfg["conventions"]["utm_epsg_range"])
    a, b, x0, d, e, y1 = tuple(grid.transform)[:6]
    problems = []
    if (a, b, d, e) != (res, 0.0, 0.0, -res):
        problems.append(f"affine {(a, b, x0, d, e, y1)} is not ({res}, 0, x0, 0, {-res}, y1)")
    if not (x0 % res == 0 and y1 % res == 0):
        problems.append(f"x0 {x0} m or y1 {y1} m is not a multiple of {res} m")
    if not lo <= grid.epsg <= hi:
        problems.append(f"EPSG:{grid.epsg} is outside EPSG:{lo} to EPSG:{hi}")
    if grid.width <= 0 or grid.height <= 0:
        problems.append(f"empty grid of {grid.height} x {grid.width} pixels")
    return problems


def select_and_load_tier(
    fire: dict[str, Any], cfg: dict[str, Any], tier: str, roles: list[str] | None = None
) -> tuple[dict[str, DayImage], dict[str, float]]:
    """Select and load the image roles of one fire in one tier.

    The required roles come first, in config order, so `pre_near` is tested and loaded before
    `post_early` is searched. A required role that fails raises `Rejection` R04 (no items) or
    R05 (not enough valid pixels); the caller then tries the next tier. Once every required role
    is loaded, the R07 range check runs on them; an R07 rejects the fire. An optional role that
    fails or fails the range check is left out (flag F05). `roles` limits the roles (the smoke
    test loads the two required roles only); the default is every role.

    The image of a candidate is loaded inside the selection, before the candidate is accepted.
    A candidate whose QA layer or reflectance gives HTTP 404 is skipped (`select.AssetMissing`):
    the skip is printed, kept in `fire["skipped_days"]` under "<tier>/<role>" (also when the
    role ends without an image), and goes into the `skipped` list of the image or into the
    detail of the R05 rejection.
    """
    from burnmap.imagery import stac

    grid: Grid = fire["grid"]
    core = geometry_mask(fire["perimeter_utm"].buffer(float(cfg["core_zone"]["buffer_m"])), grid)
    lon = stac.grid_centre_lon(grid)
    client = stac.open_catalog(cfg)
    collections = select.tier_collections(tier, cfg)
    found: dict[str, Any] = {}
    qa_cache: dict[tuple[str, ...], np.ndarray] = {}

    def search(start: dt.date, end: dt.date) -> list:
        items = stac.search_items(client, collections, grid, start, end)
        found.update({item.id: item for item in items})
        return [stac.item_info(item, cfg) for item in items]

    def qa_of(infos: list) -> np.ndarray:
        key = tuple(sorted(info.id for info in infos))
        if key not in qa_cache:
            qa_cache[key] = stac.load_qa(tier, [found[i] for i in key], grid, cfg)
        return qa_cache[key]

    def valid_core(infos: list) -> float:
        return masks.valid_fraction(~stac.qa_invalid(tier, qa_of(infos), cfg), core)

    loaded: dict[tuple[str, ...], DayImage] = {}

    def load(infos: list) -> None:
        """Load the image of the candidate that the selection is about to accept."""
        loaded.clear()
        key = tuple(sorted(info.id for info in infos))
        loaded[key] = stac.load_day(tier, [found[i.id] for i in infos], grid, cfg, qa_of(infos))

    images: dict[str, DayImage] = {}
    fractions: dict[str, float] = {}
    chosen: dict[str, dt.date] = {}

    def select_and_load(role: str) -> tuple[DayImage, select.RoleSelection] | select.RoleOutcome:
        outcome = select.select_role(
            role, tier, cfg, fire["t0"], fire["t1"], chosen, lon, search, valid_core, load
        )
        for line in outcome.skipped:
            print(f"{fire['event_id']}: {role} in tier {tier}: skipped {line}")
        record_skips(fire, tier, role, outcome.skipped)
        if outcome.selection is None:
            return outcome
        picked = outcome.selection
        image = loaded.pop(tuple(sorted(info.id for info in picked.items)))
        image.flags.extend(picked.flags)
        image.skipped = list(outcome.skipped)
        return image, picked

    required = [r for r in cfg["roles"] if cfg["roles"][r]["required"]]
    optional = [r for r in cfg["roles"] if not cfg["roles"][r]["required"]]
    if roles is not None:
        required = [r for r in required if r in roles]
        optional = [r for r in optional if r in roles]
    for role in required:
        result = select_and_load(role)
        if isinstance(result, select.RoleOutcome):
            skipped = [f"skipped {line}" for line in result.skipped]
            detail = "; ".join([f"{role} failed in tier {tier}", *skipped])
            code = result.code or select.NOT_ENOUGH_VALID
            raise Rejection(code, STEP_IMAGERY, detail, tier=tier)
        image, picked = result
        images[role], fractions[role], chosen[role] = image, picked.valid_core, picked.day
    for role in required:
        check_reflectance_range(images[role], role, cfg)
    for role in optional:
        result = select_and_load(role)
        if isinstance(result, select.RoleOutcome):
            continue
        image, picked = result
        try:
            check_reflectance_range(image, role, cfg)
        except Rejection:
            continue  # an optional role with bad radiometry is left out (flag F05)
        images[role], fractions[role], chosen[role] = image, picked.valid_core, picked.day
    return images, fractions


def select_and_load_tiers(
    fire: dict[str, Any], cfg: dict[str, Any]
) -> tuple[str, dict[str, DayImage], dict[str, float], dict[str, str]]:
    """Try the tiers in the order of `tiers` until one gives every required role.

    Returns (tier, images, valid core fractions, tiers_tried). `tiers_tried` maps each tier
    tried to its outcome: "ok", "R04" or "R05"; later tiers are not tried. All images come from
    the returned tier. When every tier fails, raises `Rejection` R04 if no tier had items for a
    required role (every tier R04), else R05. An R07 rejects the fire at once; its tier is "ok"
    in `tiers_tried`, because the required roles were selected there. The skipped candidates of
    every tier tried are in `fire["skipped_days"]` afterwards (`skipped_days`).
    """
    fire[SKIPPED_DAYS] = {}
    tiers_tried: dict[str, str] = {}
    details: list[str] = []
    for tier in cfg["tiers"]:
        try:
            images, fractions = select_and_load_tier(fire, cfg, tier)
        except Rejection as error:
            if error.code in (select.NO_ITEMS, select.NOT_ENOUGH_VALID):
                tiers_tried[tier] = error.code
                details.append(f"{error.code} {error.detail}")
                print(f"{fire['event_id']}: tier {tier}: {error}")
                continue
            tiers_tried[tier] = TIER_OK
            error.fields["tiers_tried"] = dict(tiers_tried)
            raise
        tiers_tried[tier] = TIER_OK
        return tier, images, fractions, tiers_tried
    codes = set(tiers_tried.values())
    code = select.NO_ITEMS if codes <= {select.NO_ITEMS} else select.NOT_ENOUGH_VALID
    raise Rejection(
        code, STEP_IMAGERY, "every tier failed: " + "; ".join(details), tiers_tried=tiers_tried
    )


def write_rejection(
    root: Path, fire: dict[str, Any], rejection: Rejection, cfg: dict[str, Any]
) -> Path:
    """Write the rejection row of one fire to `qa/rejections/<Event_ID>.json`."""
    row = {
        "Event_ID": fire["event_id"],
        "split": fire["split"],
        "stratum": fire["design"].get(cfg["strata"]["level2"]),
        "code": rejection.code,
        "step": rejection.step,
        "tiers_tried": rejection.fields.get("tiers_tried", {}),
        "valid_pre": rejection.fields.get("valid_pre"),
        "valid_post": rejection.fields.get("valid_post"),
        "area_err": rejection.fields.get("area_err"),
        "detail": rejection.detail,
        "git_commit": git_commit(),
    }
    out = root / "qa" / "rejections" / f"{fire['event_id']}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(row, indent=2, sort_keys=True)
    out.write_text(text + "\n")
    if json.loads(out.read_text()) != json.loads(text):
        raise OSError(f"{out}: the rejection row did not read back as written")
    return out


def stage_fire(root: Path, config: Config, event_id: str, stacks_root: Path | None = None) -> int:
    """Stage one sampled fire or Pine Gulch end to end.

    Returns 0 (staged), `REJECTED` (a rejection row R04, R05, R07, R08 or R09 is written) or
    `R06_EXIT_STATUS` (the grid failed the R06 check before any load; an R06 row is written).
    Every row carries `tiers_tried`; it is empty for R06. With `stacks_root` (the second staging
    of `verify`), the stack goes there and no rejection row is written or removed.
    """
    cfg = config.values
    started = time.monotonic()
    fire = fire_record(root, cfg, event_id)
    grid: Grid = fire["grid"]
    out_dir = (stacks_root or root / "stacks") / fire["split"] / event_id
    rejection_file = root / "qa" / "rejections" / f"{event_id}.json"
    tiers_tried: dict[str, str] = {}
    try:
        problems = grid_problems(grid, cfg)
        if problems:
            raise Rejection(GRID_REJECTION, STEP_IMAGERY, "; ".join(problems))
        tier, images, valid_core, tiers_tried = select_and_load_tiers(fire, cfg)
        label = build_label(
            fire["perimeter_utm"], other_burns_utm(root, cfg, fire), grid, cfg["labels"]
        )
        if label.code is not None:
            pre, post = cfg["canonical_pair"]
            raise Rejection(
                label.code,
                STEP_LABEL,
                "label check failed",
                area_err=round(label.area_err, 6),
                valid_pre=round(valid_core[pre], 6),
                valid_post=round(valid_core[post], 6),
            )
    except Rejection as rejection:
        rejection.fields.setdefault("tiers_tried", dict(tiers_tried))
        if stacks_root is None:
            (out_dir / COMPLETE).unlink(missing_ok=True)
            write_rejection(root, fire, rejection, cfg)
        print(f"rejected {event_id}: {rejection}; tiers tried {rejection.fields['tiers_tried']}")
        return R06_EXIT_STATUS if rejection.code == GRID_REJECTION else REJECTED

    flags = set(fire["date_flags"])
    if low_severity_flag(images, label.label, fire, cfg):
        flags.add("F03")
    # F04: share of valid pixels from a tile of another UTM zone (QA bit `warped`). In the hls
    # tier these pixels were resampled with `resampling.hls_other_zone`.
    warped_bit = int(cfg["qa_bits"]["warped"])
    for image in images.values():
        warped = ((image.qa >> warped_bit) & 1 == 1) & image.valid
        if (
            image.valid.any()
            and warped.sum() / image.valid.sum() > cfg["checks"]["f04_max_warped_frac"]
        ):
            flags.add("F04")
    if any(role not in images for role in cfg["roles"] if not cfg["roles"][role]["required"]):
        flags.add("F05")
    for image in images.values():
        flags.update(image.flags)

    peak_mb = peak_rss_mb()
    design = {
        k: (v.isoformat() if hasattr(v, "isoformat") else v) for k, v in fire["design"].items()
    }
    meta = build_meta(
        event_id,
        fire["split"],
        grid,
        images,
        valid_core,
        label,
        config,
        {
            **design,
            "t0": fire["t0"].isoformat(),
            "t1": fire["t1"].isoformat(),
            "date_src": fire["date_src"],
            "input_form": "event_dates",
            "tiers_tried": tiers_tried,
            **skipped_days(fire),
            "wall_s": round(time.monotonic() - started, 1),
            "peak_rss_mb": peak_mb,
        },
    )
    meta["flags"] = sorted(flags)
    write_stack(out_dir, grid, images, label, meta, cfg)
    if stacks_root is None:
        rejection_file.unlink(missing_ok=True)
    roles = ", ".join(f"{role} {image.day}" for role, image in images.items())
    print(
        f"staged {event_id} -> {out_dir} in {meta['wall_s']} s; tier {tier}; {roles}; "
        f"flags {meta['flags']}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage one fire.")
    parser.add_argument("--root", default=None, help="data root; default: BURNMAP_DATA")
    parser.add_argument("--config", required=True)
    parser.add_argument("--event-id", required=True)
    parser.add_argument(
        "--source", choices=["local", "stac"], default="local", help="First Point only"
    )
    parser.add_argument("--force", action="store_true", help="stage again when .complete exists")
    args = parser.parse_args(argv)
    root = data_root(args.root)
    config = load_config(args.config)
    done = list((root / "stacks").glob(f"*/{args.event_id}/{COMPLETE}"))
    if done and not args.force:
        print(f"skip {args.event_id}: {done[0]} exists")
        return 0
    if args.event_id == config["dev_fires"]["first_point"]["event_id"]:
        return stage_first_point(root, config, args.source)
    code = stage_fire(root, config, args.event_id)
    # A rejection with a rejection row is a normal result of staging, not a failure. R06 is not:
    # it has a row too, but its own status stops the array.
    return 0 if code == REJECTED else code


if __name__ == "__main__":
    sys.exit(main())
