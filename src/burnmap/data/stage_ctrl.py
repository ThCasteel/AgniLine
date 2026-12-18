"""Stage the control pair of one fire.

    uv run python -m burnmap.data.stage_ctrl --root "$DATA" --config configs/controls_v1.yaml \
        --data-config configs/data_v1.yaml --event-id <Event_ID> [--force]
    uv run python -m burnmap.data.stage_ctrl --root "$DATA" --config configs/controls_v1.yaml \
        --verify [--list <file>]

A control pair is the image pair of a fire one year before the fire: the same ground, the same
two days of the year, no fire. It lives in its own sub-root (`root` of controls_v1.yaml,
`controls/`). The fire stacks, the fire `qa/` folder and configs/data_v1.yaml do not change.

Input: the finished fire stack `stacks/<split>/<Event_ID>/` (`.complete` and `meta.json`). Its
`meta.json` gives the tier, the grid and the day of each fire role in `source_roles`. The grid
must equal `grids/grids_v1.parquet` and the split must equal `splits/splits_v1.parquet`; the
perimeter comes from `stage.fire_record`. First Point has no perimeter and is skipped.

Days: for each control role the target day is the day of its fire role minus `shift_d` days.
The collections of the fire's tier are searched on the fire grid from target - `window_d` to
target + `window_d` (days, both inclusive). Items are deduplicated and grouped by (solar day,
collection) as for the fire roles. The candidates are tried nearest to the target first (ties:
the earlier day, then the collection order of the tier), after the cloud-cover screen and within
the `max_days` limit of `selection` in the data config. A candidate is accepted by the validity
rule of the fire roles: valid fraction over the core zone (the perimeter buffered by
`core_zone.buffer_m` metres, fire UTM CRS) at least `accept_valid_core`, else the best candidate
at or above `min_valid_core` with flag F06. The `post_ctrl` day must be later than the
`pre_ctrl` day, so the pair keeps the time order of the fire pair, and every control day must
be before the fire's t0, so no control image shows the fire. Both images then pass the R07
reflectance range check of the fire stager.

Label: `label_ctrl.tif` (uint8, no nodata) is `labels.unburned` everywhere and `labels.ignore`
where another MTBS burn can show: every perimeter of `other_burns.source` (any type, any size)
other than the target fire, with ignition from `window_before_d` days before the `pre_ctrl` day
to `window_after_d` days after the `post_ctrl` day, that intersects the AOI, buffered by
`buffer_m` metres in the fire UTM CRS and rasterized with the pixel-centre rule. The target
perimeter keeps the unburned value.

Outputs in `controls/stacks/<split>/<Event_ID>/`, every raster on the fire grid:
`<role>.tif` (6 x int16, nodata -32768), `<role>_qa.tif` (uint8) for `pre_ctrl` and
`post_ctrl`, `label_ctrl.tif`, `meta.json` (item IDs only, never a URL), `quicklook.png` and
`.complete` (written last). Each raster is read back after the write; CRS, transform, shape,
dtype and nodata must equal the fire grid and the stack format.

Rejections go to `controls/qa/rejections/<Event_ID>.json` only: RC1 (no finished fire stack),
RC4 (no image in a control window), RC5 (no candidate meets the validity rule) and R07 (the
fire stager's range check; controls_v1.yaml has no code of its own for it). Every row and every
control `meta.json` records `fire_build_utc`, the `build_utc` of the fire stack it was made
from. When the fire is staged again, the record is stale: `--verify` fails on it, and the next
call stages it again (a finished control pair is skipped only while it is not stale).

Exit status: 0 when the control pair is staged, skipped or rejected with a row. Any other value
is a failure without a row, for example a network error or a fire stack that disagrees with
`grids_v1.parquet` or `splits_v1.parquet` (status 1). The status is never
`stage.R06_EXIT_STATUS`: that status cancels the fire array.

Reused from the fire stager: `fire_record`, `grid_problems`, `build_meta`, `write_rejection`,
`write_quicklook`, `check_reflectance_range`, `Rejection`, `peak_rss_mb`; from the imagery
module: `select.dedup_items`, `select.group_candidates`, `select.order_candidates` (cloud
screen), `select.choose_candidate` and the `stac` search and loaders; from `labels`:
`select_other_burns`.
"""

import argparse
import datetime as dt
import json
import sys
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyogrio
from shapely.geometry.base import BaseGeometry

from burnmap.config import Config, data_root, load_config
from burnmap.data import merge_qa, stage
from burnmap.data.folds import same_epsg
from burnmap.data.grids import Grid, aoi_footprint, geometry_mask, reproject_geometry
from burnmap.data.labels import select_other_burns
from burnmap.data.stage import COMPLETE, Rejection
from burnmap.imagery import cog, masks, select
from burnmap.imagery.types import DayImage, ItemInfo

META = "meta.json"
QUICKLOOK = "quicklook.png"
LABEL_FILE = "label_ctrl.tif"
CLASS_DTYPE = "uint8"  # QA and label rasters
STEP = stage.STEP_IMAGERY  # `step` of a rejection row: staging and imagery
STAGED, SKIPPED, REJECTED = "staged", "skipped", "rejected"
TIER_SAME_AS_FIRE = "same_as_fire"  # the only `tier` mode of controls_v1.yaml


@dataclass(frozen=True)
class ControlTarget:
    """The search of one control role. Calendar days; `start` and `end` are inclusive."""

    role: str  # control role, for example pre_ctrl
    fire_role: str  # the fire role it mirrors, for example pre_near
    fire_day: dt.date
    target: dt.date  # fire_day - shift_d
    start: dt.date  # target - window_d
    end: dt.date  # target + window_d


def controls_root(root: Path, ctrl: dict[str, Any]) -> Path:
    """The control sub-root under the data root (`root` of controls_v1.yaml)."""
    return root / str(ctrl["root"])


def finished_stacks(stacks: Path, event_id: str) -> list[Path]:
    """Folders `<stacks>/<split>/<Event_ID>/` that hold `.complete`."""
    return sorted(marker.parent for marker in stacks.glob(f"*/{event_id}/{COMPLETE}"))


def grid_from_meta(meta: dict[str, Any]) -> Grid:
    """The grid of a `meta.json`: EPSG (fire UTM), affine (res, 0, x0, 0, -res, y1) in metres,
    shape [height, width] in pixels. Raises ValueError for a rotated or non-square affine."""
    a, b, x0, d, e, y1 = (float(v) for v in meta["affine"])
    if b != 0.0 or d != 0.0 or a != -e:
        raise ValueError(f"affine {meta['affine']} is not north up with square pixels")
    height, width = (int(v) for v in meta["shape"])
    return Grid(int(meta["epsg"]), x0, y1, width, height, a)


def control_targets(fire_meta: dict[str, Any], ctrl: dict[str, Any]) -> list[ControlTarget]:
    """Target day and search window (days) of each control role, in the order of `roles`.

    Target day = the day of the fire role in `source_roles` minus `shift_d` days; the window
    is target +- `window_d` days.
    """
    if list(ctrl["roles"]) != list(ctrl["source_roles"]):
        raise ValueError("controls config: `roles` and `source_roles` need the same keys in order")
    shift = dt.timedelta(days=int(ctrl["shift_d"]))
    half = dt.timedelta(days=int(ctrl["window_d"]))
    targets = []
    for key, role in ctrl["roles"].items():
        fire_role = ctrl["source_roles"][key]
        fire_day = dt.date.fromisoformat(fire_meta["roles"][fire_role]["day"])
        target = fire_day - shift
        targets.append(
            ControlTarget(role, fire_role, fire_day, target, target - half, target + half)
        )
    return targets


def nearest_candidates(
    groups: dict[select.Candidate, list[ItemInfo]],
    target: dt.date,
    sel_cfg: dict[str, Any],
    collections: Sequence[str],
) -> list[select.Candidate]:
    """Candidates (solar day, collection) in the order they are tried.

    The cloud-cover screen of the fire roles (`select.order_candidates`) drops a candidate whose
    mean tile cloud cover is above `max_cloud_cover`. The rest are sorted by the distance to
    `target` in days, then the earlier day, then the collection order of the tier; at most
    `max_days` candidates are kept.
    """
    # max_days is applied after the nearness sort, so the screen keeps every candidate here.
    screened = select.order_candidates(
        groups, "earliest", {**sel_cfg, "max_days": len(groups)}, collections
    )
    order = list(collections)
    screened.sort(key=lambda key: (abs((key[0] - target).days), key[0], order.index(key[1])))
    return screened[: int(sel_cfg["max_days"])]


def select_control_day(
    target: ControlTarget,
    tier: str,
    cfg: dict[str, Any],
    codes: dict[str, str],
    lon_deg: float,
    search: Callable[[dt.date, dt.date], Iterable[ItemInfo]],
    valid_core: Callable[[list[ItemInfo]], float],
    after: dt.date | None = None,
    before: dt.date | None = None,
    load: Callable[[list[ItemInfo]], object] | None = None,
) -> select.RoleOutcome:
    """Select the image of one control role in one tier. No network code.

    `search(start, end)` returns the items of the tier that intersect the AOI from `start` to
    `end` (days). `valid_core(items)` returns the valid fraction over the core zone of one
    candidate. `after` is the accepted day of the earlier control role: only later days count.
    `before` is the fire's t0: only earlier days count, so a control image never shows the
    fire. `load(items)`, when given, loads the image of the candidate about to be accepted. A
    candidate with a missing asset is skipped (`select.choose_candidate`). `codes` is
    `rejections` of controls_v1.yaml. Returns the selection, or the code `no_items` (no
    candidate in the window) or `not_enough_valid`.
    """
    one_day = dt.timedelta(days=1)
    start = target.start if after is None else max(target.start, after + one_day)
    end = target.end if before is None else min(target.end, before - one_day)
    if start > end:
        return select.RoleOutcome(None, codes["no_items"])
    collections = select.tier_collections(tier, cfg)
    items = select.dedup_items(search(start, end))
    groups = {
        key: key_items
        for key, key_items in select.group_candidates(items, lon_deg, collections).items()
        if start <= key[0] <= end
    }
    if not groups:
        return select.RoleOutcome(None, codes["no_items"])
    candidates = nearest_candidates(groups, target.target, cfg["selection"], collections)
    skipped: dict[select.Candidate, str] = {}
    choice = select.choose_candidate(
        candidates,
        lambda key: valid_core(groups[key]),
        cfg["selection"],
        None if load is None else lambda key: load(groups[key]),
        skipped,
    )
    if choice is None:
        return select.RoleOutcome(None, codes["not_enough_valid"], select.skipped_lines(skipped))
    (day, collection), fraction, f06 = choice
    selection = select.RoleSelection(
        role=target.role,
        tier=tier,
        day=day,
        items=groups[(day, collection)],
        valid_core=fraction,
        flags=[select.FLAG_F06] if f06 else [],
        collection=collection,
    )
    return select.RoleOutcome(selection, None, select.skipped_lines(skipped))


def select_and_load_controls(
    fire: dict[str, Any],
    tier: str,
    targets: list[ControlTarget],
    cfg: dict[str, Any],
    codes: dict[str, str],
) -> tuple[dict[str, DayImage], dict[str, float]]:
    """Select and load both control images of one fire in the fire's tier (network).

    The roles are selected in the order of `targets`; each later role takes only days after the
    accepted day of the earlier one, and every role only days before the fire's t0 (`fire["t0"]`).
    A role without a candidate raises `Rejection` RC4, a role
    without a valid candidate RC5; both rows carry the valid fractions found so far. Once both
    images are loaded, the R07 range check of the fire stager runs on them. A candidate whose
    QA layer or reflectance gives HTTP 404 is skipped, as in the fire stager; its fraction does
    not count as a valid fraction found, and the skip is kept in `fire["skipped_days"]`.
    """
    from burnmap.imagery import stac  # network code is imported only when it is needed

    grid: Grid = fire["grid"]
    core = geometry_mask(fire["perimeter_utm"].buffer(float(cfg["core_zone"]["buffer_m"])), grid)
    lon = stac.grid_centre_lon(grid)
    client = stac.open_catalog(cfg)
    collections = select.tier_collections(tier, cfg)
    found: dict[str, Any] = {}
    qa_cache: dict[tuple[str, ...], np.ndarray] = {}
    probed: dict[tuple[str, ...], float] = {}  # valid core fraction by candidate (item IDs)
    fire[stage.SKIPPED_DAYS] = {}

    def search(start: dt.date, end: dt.date) -> list[ItemInfo]:
        items = stac.search_items(client, collections, grid, start, end)
        found.update({item.id: item for item in items})
        return [stac.item_info(item, cfg) for item in items]

    def qa_of(infos: list[ItemInfo]) -> np.ndarray:
        key = tuple(sorted(info.id for info in infos))
        if key not in qa_cache:
            qa_cache[key] = stac.load_qa(tier, [found[i] for i in key], grid, cfg)
        return qa_cache[key]

    def valid_core(infos: list[ItemInfo]) -> float:
        fraction = masks.valid_fraction(~stac.qa_invalid(tier, qa_of(infos), cfg), core)
        probed[tuple(sorted(info.id for info in infos))] = fraction
        return fraction

    loaded: dict[tuple[str, ...], DayImage] = {}

    def load(infos: list[ItemInfo]) -> None:
        """Load the image of the candidate that the selection is about to accept."""
        loaded.clear()
        key = tuple(sorted(info.id for info in infos))
        try:
            items = [found[info.id] for info in infos]
            loaded[key] = stac.load_day(tier, items, grid, cfg, qa_of(infos))
        except select.AssetMissing:
            probed.pop(key, None)  # a skipped candidate has no usable valid fraction
            raise

    images: dict[str, DayImage] = {}
    fractions: dict[str, float] = {}
    after: dt.date | None = None
    t0: dt.date = fire["t0"]
    for index, target in enumerate(targets):
        probed.clear()
        outcome = select_control_day(
            target, tier, cfg, codes, lon, search, valid_core, after, before=t0, load=load
        )
        for line in outcome.skipped:
            print(f"{fire['event_id']}: {target.role} in tier {tier}: skipped {line}")
        stage.record_skips(fire, tier, target.role, outcome.skipped)
        if outcome.selection is None:
            best = max(probed.values(), default=None)
            values = [fractions.get(t.role) for t in targets]
            values[index] = best
            fields = {
                name: None if value is None else round(value, 6)
                for name, value in zip(("valid_pre", "valid_post"), values, strict=True)
            }
            if outcome.code == codes["no_items"]:
                reason = "no image"
            elif best is not None:
                reason = f"best valid core fraction {best:.4f}"
            elif outcome.skipped:
                reason = "every candidate was skipped"
            else:
                reason = "every candidate is above selection.max_cloud_cover"
            detail = (
                f"{target.role}: no accepted day in tier {tier} from {target.start} to "
                f"{target.end} (target {target.target} = {target.fire_role} {target.fire_day} "
                f"- shift)"
                + ("" if after is None else f", after {after}")
                + ("" if target.end < t0 else f", before the fire's t0 {t0}")
                + f": {reason}"
                + "".join(f"; skipped {line}" for line in outcome.skipped)
            )
            raise Rejection(
                str(outcome.code), STEP, detail, tiers_tried={tier: outcome.code}, **fields
            )
        picked = outcome.selection
        image = loaded.pop(tuple(sorted(info.id for info in picked.items)))
        if image.day != picked.day or image.day >= t0:
            raise RuntimeError(
                f"{target.role}: loaded day {image.day}, selected {picked.day}, fire t0 {t0}"
            )
        image.flags.extend(picked.flags)
        image.skipped = list(outcome.skipped)
        images[target.role], fractions[target.role] = image, picked.valid_core
        after = picked.day
    for role, image in images.items():
        try:
            stage.check_reflectance_range(image, role, cfg)
        except Rejection as error:
            error.fields["tiers_tried"] = {tier: stage.TIER_OK}
            raise
    return images, fractions


def require_ignition_dates(burns: pd.DataFrame, source: str) -> pd.Series:
    """Ignition dates of MTBS records as timestamps. Raises ValueError when a record has none:
    such a burn cannot be placed in or out of the control window (`raw/mtbs/mtbs_5070.gpkg`
    keeps every record, unlike `pool/mtbs_all_5070.gpkg`)."""
    ignition = pd.to_datetime(burns["Ig_Date"], errors="coerce")
    if ignition.isna().any():
        ids = sorted(burns.loc[ignition.isna(), "Event_ID"].astype(str))
        raise ValueError(
            f"{source}: {len(ids)} records have no ignition date, for example {ids[:3]}"
        )
    return ignition


def other_burns_utm(
    root: Path,
    cfg: dict[str, Any],
    ctrl: dict[str, Any],
    event_id: str,
    grid: Grid,
    pre_day: dt.date,
    post_day: dt.date,
) -> list[BaseGeometry]:
    """Other MTBS burns that can show in the control pair, in the fire UTM CRS (metres).

    Every perimeter of `other_burns.source` (EPSG:5070, portal names) except the target fire,
    with ignition in [pre_day - window_before_d, post_day + window_after_d] (days) and that
    intersects the AOI. The selection runs in EPSG:5070 (`labels.select_other_burns`).
    """
    crs = cfg["conventions"]["vector_crs"]
    other = ctrl["other_burns"]
    footprint = aoi_footprint(grid, crs)
    nearby = pyogrio.read_dataframe(root / other["source"], bbox=footprint.bounds)
    if not same_epsg(nearby.crs, crs):
        raise ValueError(f"{other['source']} is in {nearby.crs}, not {crs}")
    require_ignition_dates(nearby, other["source"])
    window = {"other_burn_window_d": [-int(other["window_before_d"]), int(other["window_after_d"])]}
    burns = select_other_burns(nearby, event_id, footprint, pre_day, post_day, window)
    return [reproject_geometry(geom, crs, grid.crs) for geom in burns.geometry]


def control_label(
    burns_utm: list[BaseGeometry], grid: Grid, cfg: dict[str, Any], ctrl: dict[str, Any]
) -> np.ndarray:
    """`label_ctrl.tif` on the fire grid: unburned, and ignore inside each burn buffered by
    `other_burns.buffer_m` metres (fire UTM CRS, pixel-centre rule, as `labels.build_label`)."""
    labels = cfg["labels"]
    label = np.full(grid.shape, labels["unburned"], dtype=np.dtype(CLASS_DTYPE))
    buffer_m = float(ctrl["other_burns"]["buffer_m"])
    for burn in burns_utm:
        label[geometry_mask(burn.buffer(buffer_m), grid)] = labels["ignore"]
    return label


def label_stats(label: np.ndarray, n_burns: int, cfg: dict[str, Any]) -> dict[str, int]:
    labels = cfg["labels"]
    return {
        "unburned_px": int((label == labels["unburned"]).sum()),
        "ignore_px": int((label == labels["ignore"]).sum()),
        "other_burns": n_burns,
    }


def assert_on_grid(path: Path, grid: Grid, dtype: str, nodata: int | None) -> None:
    """Read a raster back; its CRS, transform, shape (via the grid), dtype and nodata must match."""
    array, got, got_nodata, _ = cog.read_raster(path)
    if got != grid:
        raise AssertionError(f"{path}: grid {got} is not the fire grid {grid}")
    if array.dtype.name != dtype:
        raise AssertionError(f"{path}: dtype {array.dtype.name} is not {dtype}")
    if got_nodata != nodata:
        raise AssertionError(f"{path}: nodata {got_nodata} is not {nodata}")


def write_control_stack(
    out_dir: Path,
    grid: Grid,
    images: dict[str, DayImage],
    label: np.ndarray,
    meta: dict[str, Any],
    cfg: dict[str, Any],
) -> Path:
    """Write the control rasters, `meta.json`, the quicklook and, last, `.complete`.

    `stage.write_stack` is not used: it names the label `label.tif` and draws the quicklook of
    `canonical_pair` (the fire roles).
    """
    refl = cfg["conventions"]["reflectance"]
    nodata = int(refl["nodata"])
    text = json.dumps(meta, indent=2, sort_keys=True)
    if "://" in text or "sig=" in text:
        raise ValueError("meta.json must hold item IDs only, never a URL or a signature")
    out_dir.mkdir(parents=True, exist_ok=True)
    marker = out_dir / COMPLETE
    marker.unlink(missing_ok=True)
    for role, image in images.items():
        path = cog.write_cog(
            out_dir / f"{role}.tif",
            image.stored,
            grid,
            nodata,
            list(cfg["bands"]),
            "reflectance",
            cfg["cog"],
        )
        assert_on_grid(path, grid, str(refl["dtype"]), nodata)
        path = cog.write_cog(
            out_dir / f"{role}_qa.tif", image.qa, grid, None, ["qa"], "qa", cfg["cog"]
        )
        assert_on_grid(path, grid, CLASS_DTYPE, None)
    path = cog.write_cog(out_dir / LABEL_FILE, label, grid, None, ["label"], "label", cfg["cog"])
    assert_on_grid(path, grid, CLASS_DTYPE, None)
    (out_dir / META).write_text(text + "\n")
    stage.write_quicklook(out_dir / QUICKLOOK, images, tuple(images), None, cfg)
    marker.write_text(dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ") + "\n")
    return out_dir


def fire_stack_problems(
    fire_dir: Path,
    fire_meta: dict[str, Any],
    fire: dict[str, Any],
    cfg: dict[str, Any],
    ctrl: dict[str, Any],
) -> list[str]:
    """Why a finished fire stack cannot be the input of a control pair; empty when it can."""
    problems = []
    event_id = fire["event_id"]
    if fire_meta.get("Event_ID") != event_id:
        problems.append(f"meta.json Event_ID is {fire_meta.get('Event_ID')!r}")
    folder = fire_dir.parent.name
    if not folder == fire_meta.get("split") == fire["split"]:
        problems.append(
            f"split: folder {folder!r}, meta.json {fire_meta.get('split')!r}, "
            f"splits_v1.parquet {fire['split']!r}"
        )
    try:
        if grid_from_meta(fire_meta) != fire["grid"]:
            problems.append("the meta.json grid differs from grids_v1.parquet")
    except (KeyError, TypeError, ValueError) as error:
        problems.append(f"meta.json has no usable grid: {error}")
    problems += stage.grid_problems(fire["grid"], cfg)
    if fire_meta.get("tier") not in cfg["tiers"]:
        problems.append(f"tier {fire_meta.get('tier')!r} is not in {cfg['tiers']}")
    roles = fire_meta.get("roles") or {}
    for role in ctrl["source_roles"].values():
        if "day" not in (roles.get(role) or {}):
            problems.append(f"meta.json has no day for role {role}")
    return problems


def reject(
    croot: Path,
    record: dict[str, Any],
    rejection: Rejection,
    cfg: dict[str, Any],
    fire_build_utc: str | None,
    markers: Iterable[Path] = (),
) -> Path:
    """Remove stale control markers and write `controls/qa/rejections/<Event_ID>.json`.

    The row has the fields of `stage.write_rejection` plus `fire_build_utc`, the `build_utc`
    of the fire `meta.json` the decision was made on (None for RC1). `--verify` compares it
    with the fire stack, so a row made before the fire was staged again counts as stale.
    """
    for marker in markers:
        marker.unlink(missing_ok=True)
    rejection.fields.setdefault("tiers_tried", {})
    path = stage.write_rejection(croot, record, rejection, cfg)
    row = json.loads(path.read_text())
    row["fire_build_utc"] = fire_build_utc
    text = json.dumps(row, indent=2, sort_keys=True)
    path.write_text(text + "\n")
    if json.loads(path.read_text()) != row:
        raise OSError(f"{path}: the rejection row did not read back as written")
    print(f"rejected control pair of {record['event_id']}: {rejection}")
    return path


def fire_build_utc(fire_dir: Path) -> str | None:
    """`build_utc` of a fire stack's `meta.json` (the identity of that staging)."""
    return json.loads((fire_dir / META).read_text()).get("build_utc")


def stale_reason(control_dirs: list[Path], fire_dirs: list[Path]) -> str | None:
    """Why a finished control pair no longer matches its fire stack; None when it matches."""
    if len(control_dirs) != 1:
        return f".complete in {len(control_dirs)} control split folders"
    if len(fire_dirs) != 1:
        return f"{len(fire_dirs)} finished fire stacks"
    try:
        recorded = json.loads((control_dirs[0] / META).read_text()).get("fire_build_utc")
    except (OSError, json.JSONDecodeError) as error:
        return f"the control meta.json cannot be read: {error}"
    current = fire_build_utc(fire_dirs[0])
    if recorded != current:
        return f"it was made from the fire staged at {recorded}; the fire stack is from {current}"
    return None


def rc1_record(root: Path, cfg: dict[str, Any], event_id: str) -> tuple[dict[str, Any], str]:
    """Event_ID, split and stratum of a fire without a finished stack, and a detail text.

    The split and stratum come from the fire's own rejection row when one exists, else they
    are empty.
    """
    record: dict[str, Any] = {"event_id": event_id, "split": None, "design": {}}
    path = root / merge_qa.QA_DIR / merge_qa.REJECTIONS_DIR / f"{event_id}.json"
    if not path.is_file():
        return record, "no stacks/<split>/<Event_ID>/.complete and no fire rejection row"
    row = json.loads(path.read_text())
    record["split"] = row.get("split")
    record["design"] = {cfg["strata"]["level2"]: row.get("stratum")}
    return record, f"no finished fire stack; the fire is rejected with {row.get('code')}"


def stage_control(
    root: Path,
    data_config: Config,
    ctrl_config: Config,
    event_id: str,
    force: bool = False,
    ctrl_root: Path | None = None,
) -> str:
    """Stage the control pair of one fire end to end. Returns STAGED, SKIPPED or REJECTED.

    `root` is the data root; it is only read. The control pair and its rejection row go under
    `ctrl_root` (default: `root` / controls_v1.yaml `root`). A control pair with `.complete` is
    skipped unless `force`, or unless it is stale (`stale_reason`: the fire was staged again).
    A rejection row is never skipped. Raises SystemExit (status 1, no row) when the finished
    fire stack disagrees with grids_v1.parquet or splits_v1.parquet, or has `.complete` in two
    splits.
    """
    cfg, ctrl = data_config.values, ctrl_config.values
    if ctrl["tier"] != TIER_SAME_AS_FIRE:
        raise ValueError(f"controls config: tier {ctrl['tier']!r}; only {TIER_SAME_AS_FIRE!r}")
    croot = ctrl_root if ctrl_root is not None else controls_root(root, ctrl)
    codes = ctrl["rejections"]
    if event_id == cfg["dev_fires"]["first_point"]["event_id"]:
        print(f"skip {event_id}: First Point has no perimeter, so it has no control pair")
        return SKIPPED
    done = finished_stacks(croot / "stacks", event_id)
    fire_dirs = finished_stacks(root / "stacks", event_id)
    if done and not force:
        reason = stale_reason(done, fire_dirs)
        if reason is None:
            print(f"skip {event_id}: {done[0] / COMPLETE} exists")
            return SKIPPED
        print(f"{event_id}: the control pair is stale ({reason}); staging it again")
    markers = [folder / COMPLETE for folder in done]
    started = time.monotonic()

    if len(fire_dirs) > 1:
        raise SystemExit(f"{event_id}: .complete in {len(fire_dirs)} fire stacks; run merge_qa")
    if not fire_dirs:
        record, detail = rc1_record(root, cfg, event_id)
        rejection = Rejection(codes["no_fire_stack"], STEP, detail)
        reject(croot, record, rejection, cfg, None, markers)
        return REJECTED

    fire_dir = fire_dirs[0]
    fire_meta = json.loads((fire_dir / META).read_text())
    fire = stage.fire_record(root, cfg, event_id)
    problems = fire_stack_problems(fire_dir, fire_meta, fire, cfg, ctrl)
    if problems:
        raise SystemExit(
            f"{event_id}: the fire stack {fire_dir} cannot be used: {'; '.join(problems)}. "
            "Stage the fire again first."
        )
    grid: Grid = fire["grid"]
    tier = str(fire_meta["tier"])
    targets = control_targets(fire_meta, ctrl)
    out_dir = croot / "stacks" / fire["split"] / event_id
    try:
        images, fractions = select_and_load_controls(fire, tier, targets, cfg, codes)
    except Rejection as rejection:
        markers.append(out_dir / COMPLETE)
        reject(croot, fire, rejection, cfg, fire_meta.get("build_utc"), markers)
        return REJECTED

    days = {target.role: images[target.role].day for target in targets}
    first, last = (days[target.role] for target in (targets[0], targets[-1]))
    burns = other_burns_utm(root, cfg, ctrl, event_id, grid, first, last)
    label = control_label(burns, grid, cfg, ctrl)

    meta = stage.build_meta(
        event_id,
        fire["split"],
        grid,
        images,
        fractions,
        None,
        data_config,
        {
            "input_form": "control_pair",
            "controls_config_sha256": ctrl_config.sha256,
            "fire_build_utc": fire_meta.get("build_utc"),
            **stage.skipped_days(fire),
            "label": label_stats(label, len(burns), cfg),
            "wall_s": round(time.monotonic() - started, 1),
            "peak_rss_mb": stage.peak_rss_mb(),
        },
    )
    if meta["tier"] != tier:
        raise RuntimeError(f"{event_id}: control tier {meta['tier']}, fire tier {tier}")
    for target in targets:
        meta["roles"][target.role].update(
            {
                "target_day": target.target.isoformat(),
                "fire_role": target.fire_role,
                "fire_day": target.fire_day.isoformat(),
            }
        )
    for marker in markers:
        marker.unlink(missing_ok=True)
    write_control_stack(out_dir, grid, images, label, meta, cfg)
    (croot / merge_qa.QA_DIR / merge_qa.REJECTIONS_DIR / f"{event_id}.json").unlink(missing_ok=True)
    roles = ", ".join(
        f"{role} {day} (target {t.target})"
        for (role, day), t in zip(days.items(), targets, strict=True)
    )
    print(
        f"staged control pair of {event_id} -> {out_dir} in {meta['wall_s']} s; tier {tier}; "
        f"{roles}; flags {meta['flags']}; {len(burns)} other burns"
    )
    return STAGED


# ---------------------------------------------------------------------------------------------
# --verify: checks over every staged control pair.


def expected_control_label(
    root: Path,
    cfg: dict[str, Any],
    ctrl: dict[str, Any],
    event_id: str,
    grid: Grid,
    pre_day: dt.date,
    post_day: dt.date,
) -> tuple[np.ndarray, int]:
    """The `label_ctrl.tif` a control pair must have, built apart from the staging code.

    Returns (label (H, W) uint8 on `grid`, number of other burns). Built here, not with the
    staging helpers: the selection (every perimeter of `other_burns.source` except `event_id`,
    ignition in [pre_day - window_before_d, post_day + window_after_d] days, pandas), the
    reprojection to the fire UTM CRS (geopandas `to_crs`), the `buffer_m` buffer in metres
    there, and one rasterization of all buffered burns (rasterio `rasterize`, pixel-centre
    rule, on the fire transform). Shared with the staging code: the AOI footprint and its
    intersects test in EPSG:5070 (`grids.aoi_footprint`, the AOI definition) and the ignition
    date check (`require_ignition_dates`).
    """
    from rasterio.features import rasterize

    crs = cfg["conventions"]["vector_crs"]
    other = ctrl["other_burns"]
    labels = cfg["labels"]
    footprint = aoi_footprint(grid, crs)
    burns = pyogrio.read_dataframe(root / other["source"], bbox=footprint.bounds)
    if not same_epsg(burns.crs, crs):
        raise ValueError(f"{other['source']} is in {burns.crs}, not {crs}")
    ignition = require_ignition_dates(burns, other["source"])
    start = pd.Timestamp(pre_day) - pd.Timedelta(days=int(other["window_before_d"]))
    end = pd.Timestamp(post_day) + pd.Timedelta(days=int(other["window_after_d"]))
    keep = (burns["Event_ID"] != event_id) & (ignition >= start) & (ignition <= end)
    keep &= burns.intersects(footprint)
    buffered = burns.loc[keep].geometry.to_crs(grid.crs).buffer(float(other["buffer_m"]))
    label = np.full(grid.shape, labels["unburned"], dtype=np.dtype(CLASS_DTYPE))
    if len(buffered):
        inside = rasterize(
            [(geom, 1) for geom in buffered],
            out_shape=grid.shape,
            transform=grid.transform,
            fill=0,
            all_touched=False,
            dtype="uint8",
        ).astype(bool)
        label[inside] = labels["ignore"]
    return label, int(keep.sum())


def check_one_control(
    root: Path,
    cfg: dict[str, Any],
    ctrl: dict[str, Any],
    ctrl_dir: Path,
    fire_dir: Path,
    want: Grid,
) -> list[str]:
    """Checks of one staged control pair against its fire stack and `want` (grids_v1.parquet)."""
    event_id = ctrl_dir.name
    where = f"{ctrl['root']}/stacks/{ctrl_dir.parent.name}/{event_id}"
    failed: list[str] = []
    try:
        text = (ctrl_dir / META).read_text()
        meta = json.loads(text)
        fire_meta = json.loads((fire_dir / META).read_text())
    except (OSError, json.JSONDecodeError) as error:
        return [f"{where}: meta.json cannot be read: {error}"]
    if "://" in text or "sig=" in text:
        failed.append(f"{where}: meta.json holds a URL or a signature")
    if meta.get("Event_ID") != event_id or meta.get("split") != ctrl_dir.parent.name:
        failed.append(f"{where}: meta.json says {meta.get('Event_ID')!r}, {meta.get('split')!r}")
    if ctrl_dir.parent.name != fire_dir.parent.name:
        failed.append(f"{where}: the fire stack is in split {fire_dir.parent.name!r}")
    if meta.get("fire_build_utc") != fire_meta.get("build_utc"):
        failed.append(
            f"{where}: stale, made from the fire staged at {meta.get('fire_build_utc')}; the "
            f"fire stack is from {fire_meta.get('build_utc')}; the next array submit stages it "
            "again"
        )
    if meta.get("tier") != fire_meta.get("tier"):
        failed.append(f"{where}: tier {meta.get('tier')!r}, fire tier {fire_meta.get('tier')!r}")
    try:
        if grid_from_meta(meta) != want or grid_from_meta(fire_meta) != want:
            failed.append(f"{where}: the meta.json grids differ from grids_v1.parquet")
    except (KeyError, TypeError, ValueError) as error:
        failed.append(f"{where}: meta.json has no usable grid: {error}")

    roles = list(ctrl["roles"].values())
    names = [f"{role}{end}" for role in roles for end in (".tif", "_qa.tif")]
    missing = [n for n in [*names, LABEL_FILE, QUICKLOOK] if not (ctrl_dir / n).is_file()]
    if missing:
        failed.append(f"{where}: missing {missing}")
    if sorted(meta.get("roles") or {}) != sorted(roles):
        failed.append(f"{where}: meta.json roles {sorted(meta.get('roles') or {})}")

    refl = cfg["conventions"]["reflectance"]
    labels = cfg["labels"]
    label = None
    for path in sorted(ctrl_dir.glob("[!.]*.tif")):
        valid, problems = cog.is_valid_cog(path, int(cfg["cog"]["blocksize"]))
        if not valid:
            failed.append(f"{where}: {path.name} is not a valid COG: {'; '.join(problems)}")
        array, grid, nodata, descriptions = cog.read_raster(path)
        if grid != want:
            failed.append(f"{where}: {path.name} is not on the fire grid")
        if path.name == LABEL_FILE:
            label = array[0]
            values = set(np.unique(label).tolist())
            if array.dtype.name != CLASS_DTYPE or nodata is not None:
                failed.append(f"{where}: {path.name} has a wrong type or nodata")
            if not values <= {labels["unburned"], labels["ignore"]}:
                failed.append(f"{where}: {path.name} holds values {sorted(values)}")
        elif path.name.endswith("_qa.tif"):
            if array.dtype.name != CLASS_DTYPE or nodata is not None or array.shape[0] != 1:
                failed.append(f"{where}: {path.name} has a wrong type, nodata or band count")
        elif array.dtype.name != refl["dtype"] or nodata != refl["nodata"]:
            failed.append(f"{where}: {path.name} has a wrong type or nodata")
        elif list(descriptions) != list(cfg["bands"]):
            failed.append(f"{where}: {path.name} has wrong band descriptions")

    accept = float(cfg["selection"]["accept_valid_core"])
    floor = float(cfg["selection"]["min_valid_core"])
    days: list[dt.date] = []
    try:
        for target in control_targets(fire_meta, ctrl):
            info = meta["roles"][target.role]
            day = dt.date.fromisoformat(info["day"])
            days.append(day)
            if info.get("target_day") != target.target.isoformat():
                failed.append(f"{where}: {target.role} target_day is not {target.target}")
            if not target.start <= day <= target.end:
                failed.append(f"{where}: {target.role} day {day} is outside its window")
            if not info.get("item_ids"):
                failed.append(f"{where}: {target.role} has no item IDs")
            value = float(info["valid_core"])
            if value < floor or (value < accept and select.FLAG_F06 not in meta["flags"]):
                failed.append(f"{where}: {target.role} valid_core {value} fails the thresholds")
    except (KeyError, TypeError, ValueError) as error:
        failed.append(f"{where}: meta.json roles cannot be read: {error}")
        return failed
    if any(a >= b for a, b in zip(days, days[1:], strict=False)):
        failed.append(f"{where}: the control days {days} are not in time order")
    t0 = fire_meta.get("t0")
    if t0 is not None and days and days[-1] >= dt.date.fromisoformat(t0):
        failed.append(f"{where}: control day {days[-1]} is on or after the fire's t0 {t0}")
    if label is not None and days:
        failed += label_problems(root, cfg, ctrl, meta, event_id, want, label, days, where)
    return failed


def label_problems(
    root: Path,
    cfg: dict[str, Any],
    ctrl: dict[str, Any],
    meta: dict[str, Any],
    event_id: str,
    grid: Grid,
    label: np.ndarray,
    days: list[dt.date],
    where: str,
) -> list[str]:
    """`label_ctrl.tif` must equal `expected_control_label` pixel for pixel, and the `label`
    counts of `meta.json` must equal the counts of the raster and of the other burns."""
    labels = cfg["labels"]
    failed = []
    want, n_burns = expected_control_label(root, cfg, ctrl, event_id, grid, days[0], days[-1])
    extra = int(((label == labels["ignore"]) & (want != labels["ignore"])).sum())
    lost = int(((label != labels["ignore"]) & (want == labels["ignore"])).sum())
    if extra or lost or not np.array_equal(label, want):
        failed.append(
            f"{where}: {LABEL_FILE} differs from the label built from MTBS: {extra} pixels "
            f"255 that should not be, {lost} pixels not 255 that should be"
        )
    counts = {
        "unburned_px": int((label == labels["unburned"]).sum()),
        "ignore_px": int((label == labels["ignore"]).sum()),
        "other_burns": n_burns,
    }
    recorded = meta.get("label") or {}
    wrong = {k: (recorded.get(k), v) for k, v in counts.items() if recorded.get(k) != v}
    if wrong:
        failed.append(f"{where}: meta.json label counts (recorded, found): {wrong}")
    return failed


def verify_controls(
    root: Path, data_config: Config, ctrl_config: Config, list_path: Path | None = None
) -> list[str]:
    """`--verify`: every expected fire has exactly one control outcome, and every staged control
    pair passes `check_one_control`. Returns the failed checks; prints the counts.

    Expected fires: every fire with a finished stack except First Point; with `list_path` (one
    Event_ID per line), only the listed ones. Stale records fail: an RC1 row of a fire that now
    has a finished stack; any other row, or a control pair, whose `fire_build_utc` differs
    from the `build_utc` of the current fire `meta.json` (the fire was staged again). The
    next array submit stages a stale record again.
    """
    cfg, ctrl = data_config.values, ctrl_config.values
    croot = controls_root(root, ctrl)
    first_point = cfg["dev_fires"]["first_point"]["event_id"]
    grids = pd.read_parquet(root / "grids" / "grids_v1.parquet").set_index("Event_ID")

    fires: dict[str, list[Path]] = {}
    for marker in (root / "stacks").glob(f"*/*/{COMPLETE}"):
        fires.setdefault(marker.parent.name, []).append(marker.parent)
    controls: dict[str, list[Path]] = {}
    for marker in (croot / "stacks").glob(f"*/*/{COMPLETE}"):
        controls.setdefault(marker.parent.name, []).append(marker.parent)
    rejected, failed = merge_qa.read_rejections(croot)
    failed = [f"{ctrl['root']}/qa/rejections: {message}" for message in failed]

    expected = set(fires) - {first_point}
    if list_path is not None:
        listed = {line.strip() for line in list_path.read_text().splitlines() if line.strip()}
        expected &= listed
    missing = sorted(expected - set(controls) - set(rejected))
    if missing:
        failed.append(f"{len(missing)} fires have no control outcome, for example {missing[:3]}")
    for event_id in sorted(set(controls) & set(rejected)):
        failed.append(f"{event_id}: control .complete and a control rejection row")
    rc1 = ctrl["rejections"]["no_fire_stack"]
    again = "the next array submit stages it again"
    for event_id, row in sorted(rejected.items()):
        code, fire_dirs = row.get("code"), fires.get(event_id, [])
        if code == rc1:
            if fire_dirs:
                failed.append(f"{event_id}: stale {rc1}, the fire now has a stack; {again}")
        elif len(fire_dirs) != 1:
            failed.append(f"{event_id}: stale {code}, {len(fire_dirs)} finished fire stacks")
        elif row.get("fire_build_utc") != fire_build_utc(fire_dirs[0]):
            failed.append(
                f"{event_id}: stale {code}, made from the fire staged at "
                f"{row.get('fire_build_utc')}; the fire stack is from "
                f"{fire_build_utc(fire_dirs[0])}; {again}"
            )

    checked = 0
    for event_id, folders in sorted(controls.items()):
        if len(folders) > 1:
            failed.append(f"{event_id}: control .complete in {len(folders)} split folders")
            continue
        if len(fires.get(event_id, [])) != 1:
            failed.append(f"{event_id}: control pair without exactly one finished fire stack")
            continue
        if event_id not in grids.index:
            failed.append(f"{event_id}: no grid in grids_v1.parquet")
            continue
        row = grids.loc[event_id]
        want = Grid(int(row.epsg), row.x0, row.y1, int(row.width), int(row.height), row.res_m)
        failed += check_one_control(root, cfg, ctrl, folders[0], fires[event_id][0], want)
        checked += 1

    codes = pd.Series([row.get("code") for row in rejected.values()], dtype=object)
    by_code = ", ".join(f"{c} {n}" for c, n in codes.value_counts().sort_index().items())
    print(
        f"controls: {checked} staged, {len(rejected)} rejected ({by_code or 'none'}), "
        f"{len(missing)} missing of {len(expected)} expected fires"
    )
    return failed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage the control pair of one fire.")
    parser.add_argument("--root", default=None, help="data root; default: BURNMAP_DATA")
    parser.add_argument("--config", required=True, help="configs/controls_v1.yaml")
    parser.add_argument("--data-config", default="configs/data_v1.yaml")
    parser.add_argument("--event-id", default=None)
    parser.add_argument("--force", action="store_true", help="stage again when .complete exists")
    parser.add_argument("--verify", action="store_true", help="check every staged control pair")
    parser.add_argument("--list", default=None, help="--verify: expect only these Event_IDs")
    args = parser.parse_args(argv)
    root = data_root(args.root)
    ctrl_config, data_config = load_config(args.config), load_config(args.data_config)
    if args.verify:
        list_path = Path(args.list) if args.list else None
        failed = verify_controls(root, data_config, ctrl_config, list_path)
        for message in failed:
            print(f"FAILED [controls]: {message}")
        if not failed:
            print("controls: all checks passed")
        return 1 if failed else 0
    if not args.event_id:
        parser.error("give --event-id or --verify")
    stage_control(root, data_config, ctrl_config, args.event_id, force=args.force)
    return 0  # staged, skipped or rejected with a row


if __name__ == "__main__":
    sys.exit(main())
