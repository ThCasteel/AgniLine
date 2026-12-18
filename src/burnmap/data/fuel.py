"""Fuel-group labels from LANDFIRE FBFM40.

    uv run python -m burnmap.data.fuel --root "$DATA" --config configs/fuel_v1.yaml \
        --extract LF2024 --zip <LF2024_FBFM40_CONUS.zip>          # once per LANDFIRE version
    uv run python -m burnmap.data.fuel --root "$DATA" --config configs/fuel_v1.yaml --list \
        > "$DATA/lists/fuel_v1.txt"
    uv run python -m burnmap.data.fuel --root "$DATA" --config configs/fuel_v1.yaml \
        --event-id <Event_ID>                                     # one event per call
    uv run python -m burnmap.data.fuel --root "$DATA" --config configs/fuel_v1.yaml --verify
    uv run python -m burnmap.data.fuel --root "$DATA" --config configs/fuel_v1.yaml --diagnostic

The layer is a training target only. It is never a model input and never a run-time input.

Events are the fires of `grids/grids_v1.parquet` and the no-fire scenes of
`negatives/grids/grids_v1.parquet` (same columns). For each event the newest LANDFIRE version
whose year is before the year of the reference date is chosen: the MTBS ignition date of a
fire, the `pre_near` day of a no-fire scene. A version of that year or later already holds
the burn and is refused. The FBFM40 codes (int16, LANDFIRE CONUS Albers, 30 m) are warped with
`nearest` to the event grid (WGS 84 / UTM north, EPSG:326zz, 30 m) and mapped to 5 groups;
LANDFIRE fill, codes in no group and pixels outside the source are 255. Output:
`fuel/<Event_ID>/fuel_fbfm40.tif` (1 x uint8 COG, nodata 255) and `meta.json` (version, source
hash, grid, pixel counts). After the write the file is read back and its CRS, transform, shape,
dtype and nodata are asserted. An event without a qualifying version, or whose grid has no
LANDFIRE pixel, gets no file and one log row `fuel/_log/<Event_ID>.json`; that is not an error.
An event whose chosen version is not extracted gets a `no_source` log row; `--verify` reports
it as not finished. `--verify` merges the log rows into `fuel/fuel_log_v1.csv`.

`--diagnostic` is a check that needs no GPU. For development fires it gives the share of the
Otsu dNBR' baseline commission (after the gate evaluator's post-processing) on water, on the
other non-burnable codes, on agriculture and on each burnable group, without and with the
training water ignore. It reads the LANDFIRE codes again, because the group file joins
water (98) with the other non-burnable codes. It also gives the share of commission on
shadow-suspect pixels (QA bit `shadow_suspect`: SCL 2 and 3) of the post image, of the pre image
and of either; that part needs no LANDFIRE layer, so a fire without one is scored too, with
empty fuel columns.
"""

import argparse
import datetime as dt
import hashlib
import json
import shutil
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import Window, from_bounds

from burnmap.config import Config, data_root, load_config
from burnmap.data.grids import Grid
from burnmap.data.stage import COMPLETE, git_commit
from burnmap.imagery import cog

GRIDS_FILE = "grids_v1.parquet"  # grids/ under the data root and under the negatives sub-root
DATES_FILE = "dates/event_dates_v1.parquet"
LOG_DIR = "_log"  # fuel/_log/<Event_ID>.json: one row per event without a file
NO_VERSION = "no_version"
NO_COVERAGE = "no_coverage"
SIDECAR = ".sha256.json"  # <tif>.sha256.json, written by --extract
NO_SOURCE = "no_source"  # the chosen version is not extracted: a log row, and --verify fails
FIRE, NEGATIVE = "fire", "negative"
GRID_COLUMNS = ["Event_ID", "epsg", "x0", "y1", "height", "width", "res_m"]
BAND = "fuel_group"


@dataclass(frozen=True)
class Event:
    """One event: a fire or a no-fire scene, on its grid (metres, WGS 84 / UTM north).

    `reference` is the date that the LANDFIRE version must precede; `reference_src` says where
    it comes from ("ignition", "pre_near_day" or "pre_near_window_start").
    """

    event_id: str
    kind: str
    grid: Grid
    reference: dt.date
    reference_src: str


@dataclass(frozen=True)
class Configs:
    fuel: Config
    data: Config
    negatives: Config


# --- groups -------------------------------------------------------------------------------


def group_table(fuel_cfg: dict[str, Any]) -> dict[int, int]:
    """FBFM40 code -> class value (0 to 4) from `classes` and `groups` of the fuel config.

    Raises ValueError when a group has no code list, a code is in two groups, a group name is
    not a class, or a class value equals the nodata value.
    """
    nodata = int(fuel_cfg["nodata"])
    classes = {int(value): str(name) for value, name in fuel_cfg["classes"].items()}
    groups = fuel_cfg["groups"]
    if set(groups) != set(classes.values()):
        raise ValueError(f"groups {sorted(groups)} differ from classes {sorted(classes.values())}")
    if nodata in classes:
        raise ValueError(f"class value {nodata} is the nodata value")
    by_name = {name: value for value, name in classes.items()}
    table: dict[int, int] = {}
    for name, codes in groups.items():
        if not codes:
            raise ValueError(f"group {name} has no FBFM40 codes")
        for code in codes:
            if int(code) in table:
                raise ValueError(f"FBFM40 code {code} is in two groups")
            table[int(code)] = by_name[name]
    return table


def codes_to_groups(codes: np.ndarray, fuel_cfg: dict[str, Any]) -> tuple[np.ndarray, list[int]]:
    """Map FBFM40 codes (int16, any shape) to class values (uint8); everything else is nodata.

    Returns (groups, unknown codes): the sorted codes that are in no group and are not the
    LANDFIRE fill value. They become nodata too.
    """
    table = group_table(fuel_cfg)
    nodata = int(fuel_cfg["nodata"])
    out = np.full(codes.shape, nodata, dtype=np.dtype(fuel_cfg["dtype"]))
    for code, value in table.items():
        out[codes == code] = value
    present = {int(v) for v in np.unique(codes)}
    unknown = sorted(present - set(table) - {int(fuel_cfg["source_fill"])})
    return out, unknown


# --- versions -----------------------------------------------------------------------------


def parse_versions(fuel_cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """The version table sorted by year. Raises ValueError for a missing table or field."""
    versions = fuel_cfg.get("versions")
    if not versions:
        raise ValueError("the fuel config has no LANDFIRE versions")
    fields = ("name", "year", "disturbance_end", "path")
    out = []
    for version in versions:
        missing = [f for f in fields if version.get(f) in (None, "")]
        if missing:
            raise ValueError(f"version {version.get('name')}: no {missing}")
        end = dt.date.fromisoformat(str(version["disturbance_end"]))
        if end.year > int(version["year"]):
            raise ValueError(f"version {version['name']}: disturbance_end {end} after its year")
        out.append(dict(version))
    years = [int(v["year"]) for v in out]
    names = [str(v["name"]) for v in out]
    if len(set(years)) != len(years) or len(set(names)) != len(names):
        raise ValueError("two LANDFIRE versions have the same year or name")
    return sorted(out, key=lambda v: int(v["year"]))


def check_version(version: dict[str, Any], reference: dt.date) -> None:
    """Raise ValueError unless `version` is from a year before `reference` (leakage rule).

    A version of the reference year or later can already hold the burn. The last disturbance
    day of the version must also be before `reference`.
    """
    if int(version["year"]) >= reference.year:
        raise ValueError(
            f"LANDFIRE {version['name']} (year {version['year']}) is not before {reference}"
        )
    end = dt.date.fromisoformat(str(version["disturbance_end"]))
    if end >= reference:
        raise ValueError(f"LANDFIRE {version['name']} holds disturbances up to {end}")


def choose_version(reference: dt.date, fuel_cfg: dict[str, Any]) -> dict[str, Any] | None:
    """The newest version whose year is before `reference.year`; None when no version qualifies."""
    chosen = None
    for version in parse_versions(fuel_cfg):
        if int(version["year"]) < reference.year:
            chosen = version
    if chosen is not None:
        check_version(chosen, reference)
    return chosen


# --- events -------------------------------------------------------------------------------


def _grid(row: Any) -> Grid:
    return Grid(
        int(row["epsg"]),
        float(row["x0"]),
        float(row["y1"]),
        int(row["width"]),
        int(row["height"]),
        float(row["res_m"]),
    )


def _read_grids(path: Path, event_id: str | None = None) -> pd.DataFrame:
    """Rows of a grids table (all, or one Event_ID); empty when the file does not exist."""
    if not path.is_file():
        return pd.DataFrame(columns=GRID_COLUMNS)
    filters = [("Event_ID", "==", event_id)] if event_id is not None else None
    return pd.read_parquet(path, columns=GRID_COLUMNS, filters=filters)


def negatives_root(root: Path, cfgs: Configs) -> Path:
    return root / str(cfgs.negatives["root"])


def event_ids(root: Path, cfgs: Configs) -> list[str]:
    """Fires (sorted), then no-fire scenes (sorted). An ID in both tables raises ValueError."""
    fires = sorted(_read_grids(root / "grids" / GRIDS_FILE)["Event_ID"].astype(str))
    negatives = sorted(
        _read_grids(negatives_root(root, cfgs) / "grids" / GRIDS_FILE)["Event_ID"].astype(str)
    )
    both = sorted(set(fires) & set(negatives))
    if both:
        raise ValueError(f"IDs in the fire and in the no-fire grids: {both[:5]}")
    return fires + negatives


def _date(value: Any) -> dt.date:
    return pd.Timestamp(value).date()


def fire_reference(root: Path, event_id: str, data_cfg: dict[str, Any]) -> dt.date:
    """Ignition date of a fire: `dates/event_dates_v1.parquet`, First Point from the config."""
    first_point = data_cfg["dev_fires"]["first_point"]
    if event_id == str(first_point["event_id"]):
        return dt.date.fromisoformat(str(first_point["ignition"]))
    dates = pd.read_parquet(
        root / DATES_FILE, columns=["Event_ID", "Ig_Date"], filters=[("Event_ID", "==", event_id)]
    )
    if len(dates) != 1:
        raise ValueError(f"{event_id}: {len(dates)} rows in {DATES_FILE}")
    return _date(dates["Ig_Date"].iloc[0])


def negative_reference(root: Path, event_id: str, cfgs: Configs) -> tuple[dt.date, str]:
    """Reference date of a no-fire scene and its source.

    The `pre_near` day in its stack `meta.json` when the scene is staged; before that, the first
    day of the `pre_near` window (t0 + data_v1.yaml `roles.pre_near.window_d[0]`), which is never
    later than the image day, so the version rule stays safe.
    """
    neg_root = negatives_root(root, cfgs)
    metas = [
        p
        for p in sorted((neg_root / "stacks").glob(f"*/{event_id}/meta.json"))
        if (p.parent / COMPLETE).is_file()
    ]
    if len(metas) > 1:
        raise ValueError(f"{event_id}: {len(metas)} complete stacks under {neg_root / 'stacks'}")
    if metas:
        meta = json.loads(metas[0].read_text())
        return dt.date.fromisoformat(str(meta["roles"]["pre_near"]["day"])), "pre_near_day"
    table = pd.read_parquet(
        neg_root / str(cfgs.negatives["table"]),
        columns=["Event_ID", "t0"],
        filters=[("Event_ID", "==", event_id)],
    )
    if len(table) != 1:
        raise ValueError(f"{event_id}: {len(table)} rows in {cfgs.negatives['table']}")
    start = int(cfgs.data["roles"]["pre_near"]["window_d"][0])
    return _date(table["t0"].iloc[0]) + dt.timedelta(days=start), "pre_near_window_start"


def load_event(root: Path, event_id: str, cfgs: Configs) -> Event:
    """The grid and reference date of one fire or no-fire scene."""
    fires = _read_grids(root / "grids" / GRIDS_FILE, event_id)
    negatives = _read_grids(negatives_root(root, cfgs) / "grids" / GRIDS_FILE, event_id)
    if len(fires) + len(negatives) != 1:
        raise ValueError(
            f"{event_id}: {len(fires)} fire grids and {len(negatives)} no-fire grids; expected 1"
        )
    if len(fires):
        reference = fire_reference(root, event_id, cfgs.data.values)
        return Event(event_id, FIRE, _grid(fires.iloc[0]), reference, "ignition")
    reference, source = negative_reference(root, event_id, cfgs)
    return Event(event_id, NEGATIVE, _grid(negatives.iloc[0]), reference, source)


# --- warp and write -----------------------------------------------------------------------


def warp_codes(source: Path, grid: Grid, fuel_cfg: dict[str, Any]) -> np.ndarray:
    """FBFM40 codes (int16) on `grid` (event UTM CRS, metres), resampled with `nearest`.

    Only the source window around the grid footprint (plus `window_margin_px` source pixels) is
    read. Pixels outside the source, pixels with the GeoTIFF nodata value and LANDFIRE fill
    pixels all become the LANDFIRE fill value (`source_fill`). Raises ValueError when the source
    has no CRS, is not an integer raster, or has a GeoTIFF nodata value that is neither
    `source_fill` nor `source_nodata` (32767 in the LANDFIRE CONUS GeoTIFFs).

    The warp has one nodata value, the fill, on both sides: the GeoTIFF nodata value is set to
    the fill in the window before the warp. (With the tag 32767 as source nodata, fill pixels
    entered the warp as data, and GDAL moved them to -10000 because they equal the destination
    nodata.) Every output value must be a value of the window that was read; any other value
    raises ValueError.
    """
    fill = int(fuel_cfg["source_fill"])
    allowed_nodata = {fill, int(fuel_cfg["source_nodata"])}
    margin = int(fuel_cfg["window_margin_px"])
    resampling = Resampling[str(fuel_cfg["resampling"])]
    if resampling != Resampling.nearest:
        raise ValueError(f"a class layer is resampled with nearest, not {resampling.name}")
    out = np.full(grid.shape, fill, dtype=np.int16)
    with rasterio.open(source) as src:
        if src.crs is None:
            raise ValueError(f"{source}: no CRS")
        if not np.issubdtype(np.dtype(src.dtypes[0]), np.integer):
            raise ValueError(f"{source}: dtype {src.dtypes[0]} is not an integer class raster")
        if src.nodata is not None and int(src.nodata) not in allowed_nodata:
            raise ValueError(f"{source}: nodata {src.nodata} is not in {sorted(allowed_nodata)}")
        tag = None if src.nodata is None else int(src.nodata)
        bounds = transform_bounds(grid.crs, src.crs, *grid.bounds, densify_pts=21)
        window = from_bounds(*bounds, transform=src.transform)
        col0 = int(np.floor(window.col_off)) - margin
        row0 = int(np.floor(window.row_off)) - margin
        col1 = int(np.ceil(window.col_off + window.width)) + margin
        row1 = int(np.ceil(window.row_off + window.height)) + margin
        col0, row0 = max(col0, 0), max(row0, 0)
        col1, row1 = min(col1, src.width), min(row1, src.height)
        if col1 <= col0 or row1 <= row0:
            return out
        read = Window(col0, row0, col1 - col0, row1 - row0)
        data = src.read(1, window=read).astype(np.int16)
        if tag is not None:
            data[data == tag] = fill
        reproject(
            source=data,
            destination=out,
            src_transform=src.window_transform(read),
            src_crs=src.crs,
            src_nodata=fill,
            dst_transform=grid.transform,
            dst_crs=grid.crs,
            dst_nodata=fill,
            resampling=resampling,
        )
    made = sorted({int(v) for v in np.unique(out)} - {int(v) for v in np.unique(data)} - {fill})
    if made:
        raise ValueError(f"{source}: the warp made values {made} that are not in the source")
    return out


def check_fuel_file(path: Path, grid: Grid, fuel_cfg: dict[str, Any]) -> np.ndarray:
    """Read a fuel file back; assert CRS, transform, shape, dtype, nodata and class values.

    Returns the array (H, W). Raises AssertionError on any difference.
    """
    nodata = int(fuel_cfg["nodata"])
    allowed = {int(v) for v in fuel_cfg["classes"]} | {nodata}
    with rasterio.open(path) as dataset:
        if dataset.crs is None or dataset.crs.to_epsg() != grid.epsg:
            raise AssertionError(f"{path}: CRS {dataset.crs} is not EPSG:{grid.epsg}")
        if tuple(dataset.transform)[:6] != tuple(grid.transform)[:6]:
            raise AssertionError(f"{path}: transform {dataset.transform} is not {grid.transform}")
        if (dataset.height, dataset.width) != grid.shape or dataset.count != 1:
            raise AssertionError(f"{path}: shape {dataset.count, dataset.height, dataset.width}")
        if dataset.dtypes[0] != np.dtype(fuel_cfg["dtype"]).name:
            raise AssertionError(f"{path}: dtype {dataset.dtypes[0]} is not {fuel_cfg['dtype']}")
        if dataset.nodata is None or int(dataset.nodata) != nodata:
            raise AssertionError(f"{path}: nodata {dataset.nodata} is not {nodata}")
        array = dataset.read(1)
    extra = sorted({int(v) for v in np.unique(array)} - allowed)
    if extra:
        raise AssertionError(f"{path}: values {extra} are not classes")
    return array


def _relative(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _write_json(path: Path, content: dict[str, Any]) -> None:
    text = json.dumps(content, indent=2, sort_keys=True) + "\n"
    if "sig=" in text:
        raise ValueError(f"{path}: never write a signed URL")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, newline="\n")
    if json.loads(path.read_text()) != json.loads(text):
        raise OSError(f"{path}: the file did not read back as written")


def event_dir(root: Path, event_id: str, fuel_cfg: dict[str, Any]) -> Path:
    return root / str(fuel_cfg["root"]) / event_id


def log_path(root: Path, event_id: str, fuel_cfg: dict[str, Any]) -> Path:
    return root / str(fuel_cfg["root"]) / LOG_DIR / f"{event_id}.json"


def _now() -> str:
    return dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_log_row(root: Path, event: Event, reason: str, detail: str, cfgs: Configs) -> Path:
    """Write the log row of an event without a fuel file; remove any old file of the event."""
    fuel_cfg = cfgs.fuel.values
    out_dir = event_dir(root, event.event_id, fuel_cfg)
    for name in (str(fuel_cfg["file"]), str(fuel_cfg["meta"])):
        (out_dir / name).unlink(missing_ok=True)
    path = log_path(root, event.event_id, fuel_cfg)
    _write_json(
        path,
        {
            "Event_ID": event.event_id,
            "kind": event.kind,
            "reason": reason,
            "reference_date": event.reference.isoformat(),
            "reference_src": event.reference_src,
            "detail": detail,
            "git_commit": git_commit(),
            "config_sha256": cfgs.fuel.sha256,
            "build_utc": _now(),
        },
    )
    return path


def stage_event(root: Path, event_id: str, cfgs: Configs) -> str:
    """Write the fuel file of one event, or its log row. Returns "staged", NO_VERSION,
    NO_COVERAGE or NO_SOURCE.

    NO_SOURCE: the version that the rule chooses is not extracted under the data root. The
    event gets a log row so that a partial setup (a trial with one version) runs on, but
    `verify` reports every NO_SOURCE row: the event is not finished. The rule never falls back
    to an older version."""
    fuel_cfg = cfgs.fuel.values
    event = load_event(root, event_id, cfgs)
    version = choose_version(event.reference, fuel_cfg)
    if version is None:
        detail = f"no LANDFIRE version before {event.reference.year}"
        write_log_row(root, event, NO_VERSION, detail, cfgs)
        return NO_VERSION
    source = root / str(version["path"])
    if not source.is_file():
        detail = f"LANDFIRE {version['name']} is not extracted at {version['path']}"
        write_log_row(root, event, NO_SOURCE, detail, cfgs)
        return NO_SOURCE
    digest, digest_src = check_source(source, version)
    codes = warp_codes(source, event.grid, fuel_cfg)
    if not (codes != int(fuel_cfg["source_fill"])).any():
        detail = f"no LANDFIRE {version['name']} pixel on the event grid"
        write_log_row(root, event, NO_COVERAGE, detail, cfgs)
        return NO_COVERAGE
    groups, unknown = codes_to_groups(codes, fuel_cfg)

    out_dir = event_dir(root, event_id, fuel_cfg)
    meta_path = out_dir / str(fuel_cfg["meta"])
    meta_path.unlink(missing_ok=True)  # written last: a file without meta.json is incomplete
    path = out_dir / str(fuel_cfg["file"])
    nodata = int(fuel_cfg["nodata"])
    cog.write_cog(path, groups, event.grid, nodata, [BAND], "label", cfgs.data["cog"])
    back = check_fuel_file(path, event.grid, fuel_cfg)
    if not np.array_equal(back, groups):
        raise AssertionError(f"{path}: pixel values differ after the write")

    classes = {int(v): str(n) for v, n in fuel_cfg["classes"].items()}
    counts = {name: int((groups == value).sum()) for value, name in sorted(classes.items())}
    counts["nodata"] = int((groups == nodata).sum())
    grid = event.grid
    meta = {
        "Event_ID": event_id,
        "kind": event.kind,
        "version": str(version["name"]),
        "lf_version": str(version.get("lf_version")),
        "version_year": int(version["year"]),
        "disturbance_end": str(version["disturbance_end"]),
        "reference_date": event.reference.isoformat(),
        "reference_src": event.reference_src,
        "source_path": str(version["path"]),
        "source_sha256": digest,
        "source_sha256_src": digest_src,
        "source_bytes": source.stat().st_size,
        "resampling": str(fuel_cfg["resampling"]),
        "epsg": grid.epsg,
        "affine": [grid.res_m, 0.0, grid.x0, 0.0, -grid.res_m, grid.y1],
        "shape": [grid.height, grid.width],
        "nodata": nodata,
        "classes": {str(v): n for v, n in sorted(classes.items())},
        "counts": counts,
        "covered_frac": round(1.0 - counts["nodata"] / groups.size, 6),
        "unknown_codes": unknown,
        "git_commit": git_commit(),
        "config_sha256": cfgs.fuel.sha256,
        "build_utc": _now(),
    }
    _write_json(meta_path, meta)
    log_path(root, event_id, fuel_cfg).unlink(missing_ok=True)
    return "staged"


# --- verify -------------------------------------------------------------------------------


def verify(
    root: Path, cfgs: Configs, only: set[str] | None = None, all_sources: bool = False
) -> tuple[list[str], list[str], pd.DataFrame, dict[str, int]]:
    """Check every event (or the events of `only`).

    Returns (problems, notes, merged log rows, counts). Notes do not fail the check.

    An ID of `only` that is not an event is a problem. Every event has exactly one of a fuel
    file with `meta.json` or a log row. Each file is read back against the event grid; its
    version must be the one the rule gives now and pass the leakage check; it must have no
    unknown code. A log row must agree with the rule; a `no_source` row is a problem.

    The LANDFIRE file of each version that a checked event used is hashed once (the file on
    disk, never the sidecar); with `all_sources` every extracted version is. The hash must equal
    the `source_sha256` of every `meta.json` of that version, and then:
    - config hash set: the file and the sidecar (when there is one) must equal it;
    - no config hash, a sidecar: the file must equal the sidecar, and a note
      "<name>: sha256 <value> is not pinned in the config" is given (not a problem);
    - neither: a problem.
    """
    fuel_cfg = cfgs.fuel.values
    versions = {str(v["name"]): v for v in parse_versions(fuel_cfg)}
    actual: dict[str, str | None] = {}

    def file_hash(name: str) -> str | None:
        """SHA-256 of the extracted file of a version; hashed once per call of verify."""
        if name not in actual:
            path = root / str(versions[name]["path"])
            actual[name] = sha256_file(path) if path.is_file() else None
        return actual[name]

    problems: list[str] = []
    rows: list[dict[str, Any]] = []
    counts = {"events": 0, "files": 0, "logged": 0}
    events = event_ids(root, cfgs)
    if only is not None:
        problems += [f"{e}: not an event of the grids tables" for e in sorted(only - set(events))]
        events = [e for e in events if e in only]
    for event_id in events:
        counts["events"] += 1
        event = load_event(root, event_id, cfgs)
        expected = choose_version(event.reference, fuel_cfg)
        out_dir = event_dir(root, event_id, fuel_cfg)
        meta_path = out_dir / str(fuel_cfg["meta"])
        file_path = out_dir / str(fuel_cfg["file"])
        row_path = log_path(root, event_id, fuel_cfg)
        has_file, has_row = meta_path.is_file() and file_path.is_file(), row_path.is_file()
        if has_file == has_row:
            state = "both a file and a log row" if has_file else "neither a file nor a log row"
            problems.append(f"{event_id}: {state}")
            continue
        if has_row:
            counts["logged"] += 1
            row = json.loads(row_path.read_text())
            rows.append(row)
            if row["reason"] == NO_SOURCE:
                problems.append(f"{event_id}: not finished: {row['detail']}")
            elif (row["reason"] == NO_VERSION) != (expected is None):
                problems.append(f"{event_id}: log row {row['reason']} disagrees with the rule")
            continue
        counts["files"] += 1
        meta = json.loads(meta_path.read_text())
        try:
            check_fuel_file(file_path, event.grid, fuel_cfg)
        except AssertionError as error:
            problems.append(str(error))
            continue
        if expected is None or meta["version"] != expected["name"]:
            want = None if expected is None else expected["name"]
            problems.append(f"{event_id}: version {meta['version']}, the rule gives {want}")
            continue
        try:
            check_version(expected, dt.date.fromisoformat(meta["reference_date"]))
        except ValueError as error:
            problems.append(f"{event_id}: {error}")
        if meta.get("unknown_codes"):
            problems.append(f"{event_id}: FBFM40 codes in no group: {meta['unknown_codes']}")
        name = str(meta["version"])
        have = file_hash(name)
        if have is None:
            problems.append(f"{event_id}: the {name} file is missing; its hash cannot be checked")
        elif meta.get("source_sha256") != have:
            problems.append(f"{event_id}: meta.json source_sha256 differs from the {name} file")
    if all_sources:
        for name, version in versions.items():
            if (root / str(version["path"])).is_file():
                file_hash(name)
    notes: list[str] = []
    for name, have in sorted(actual.items()):
        if have is None:
            continue
        path = root / str(versions[name]["path"])
        pinned = versions[name].get("sha256")
        side = read_sidecar(path)
        if pinned:
            if have != pinned:
                problems.append(
                    f"{name}: SHA-256 {have} of {path} differs from the config {pinned}"
                )
            if side is not None and side["sha256"] != pinned:
                problems.append(f"{name}: the sidecar SHA-256 differs from the config {pinned}")
        elif side is None:
            problems.append(f"{name}: no SHA-256 in the config and no sidecar next to {path}")
        elif side["sha256"] != have:
            problems.append(f"{name}: SHA-256 {have} of {path} differs from its sidecar")
        else:
            notes.append(f"{name}: sha256 {have} is not pinned in the config")
    counts["sources_hashed"] = sum(have is not None for have in actual.values())
    columns = ["Event_ID", "kind", "reason", "reference_date", "reference_src", "detail"]
    log = pd.DataFrame(rows).reindex(columns=columns)
    log = log.sort_values("Event_ID").reset_index(drop=True)
    return problems, notes, log, counts


def sidecar_path(path: Path) -> Path:
    """`<file>.sha256.json`: the SHA-256 of an extracted LANDFIRE file with its size and mtime."""
    return path.with_name(path.name + SIDECAR)


def write_sidecar(path: Path, digest: str) -> Path:
    """Write the sidecar of `path` with `digest` and the current size (bytes) and mtime (ns)."""
    stat = path.stat()
    side = sidecar_path(path)
    _write_json(side, {"sha256": digest, "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns})
    return side


def read_sidecar(path: Path) -> dict[str, Any] | None:
    """The sidecar of `path` ({"sha256", "bytes", "mtime_ns"}), or None when there is none."""
    side = sidecar_path(path)
    return json.loads(side.read_text()) if side.is_file() else None


def check_source(path: Path, version: dict[str, Any]) -> tuple[str, str]:
    """SHA-256 of the LANDFIRE file that staging reads, and its source ("sidecar" or "computed").

    The reference hash is the config hash of the version; without one, the hash in the sidecar
    that `--extract` wrote. A sidecar whose size and mtime equal those of the file gives the
    hash without reading the file (the normal case in an array task). Otherwise the file is
    hashed once (1.5 s for the 2.4 GB LF2016 file on a Windows workstation) and must equal the
    reference. Raises ValueError when the file or the sidecar differs from the config hash, the
    file differs from its sidecar, or there is neither a config hash nor a sidecar.
    """
    pinned = version.get("sha256")
    side = read_sidecar(path)
    name = version["name"]
    if pinned and side is not None and side["sha256"] != pinned:
        raise ValueError(f"{path}: the sidecar SHA-256 differs from the config ({name}: {pinned})")
    stat = path.stat()
    fresh = side is not None and (side.get("bytes"), side.get("mtime_ns")) == (
        stat.st_size,
        stat.st_mtime_ns,
    )
    if fresh:
        return str(side["sha256"]), "sidecar"
    reference = pinned or (None if side is None else str(side["sha256"]))
    if reference is None:
        raise ValueError(f"{path}: {name} has no SHA-256 in the config and no sidecar (--extract)")
    digest = sha256_file(path)
    if digest != reference:
        where = "the config" if pinned else "its sidecar"
        raise ValueError(f"{path}: SHA-256 {digest} differs from {where} ({name}: {reference})")
    return digest, "computed"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# --- extract ------------------------------------------------------------------------------


def extract_source(zip_path: Path, version: dict[str, Any], root: Path) -> tuple[Path, str]:
    """Extract the GeoTIFF of one version and its small sidecar files (not the overviews).

    The archive size must equal `bytes` of the version. Output names come from `path` of the
    version, never from the archive. An existing .tif and its sidecar are replaced: the old
    sidecar is removed first and each file is written to `<name>.partial` and then renamed.
    The .tif is hashed; when the version has a config hash, the two must be equal (else
    ValueError, and no sidecar is written). Then the sidecar `<tif>.sha256.json` (SHA-256,
    size, mtime) is written, so that staging need not hash the file again; for a version
    without a config hash the sidecar is the reference. Returns (path of the .tif, SHA-256).
    """
    if version.get("bytes") is not None and zip_path.stat().st_size != int(version["bytes"]):
        raise ValueError(
            f"{zip_path}: {zip_path.stat().st_size} bytes, the config says {version['bytes']}"
        )
    member = str(version["member"])
    stem = member[: -len(".tif")]
    out = root / str(version["path"])
    out.parent.mkdir(parents=True, exist_ok=True)
    sidecar_path(out).unlink(missing_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        names = set(archive.namelist())
        if member not in names:
            raise ValueError(f"{zip_path}: no member {member}")
        for name in sorted(names):
            suffix = name[len(stem) :] if name.startswith(stem) else None
            if suffix is None or suffix.endswith(".ovr"):
                continue
            if suffix not in (".tif", ".tfw") and not suffix.startswith(".tif."):
                continue
            target = out.parent / f"{out.stem}{suffix}"
            partial = target.with_name(target.name + ".partial")
            with archive.open(name) as source, open(partial, "wb") as handle:
                shutil.copyfileobj(source, handle, 8 * 1024 * 1024)
            partial.replace(target)
    digest = sha256_file(out)
    pinned = version.get("sha256")
    if pinned and digest != pinned:
        raise ValueError(f"{out}: SHA-256 {digest} differs from the config ({pinned})")
    write_sidecar(out, digest)
    return out, digest


# --- diagnostic ---------------------------------------------------------------------------


def commission_categories(
    final: np.ndarray,
    label: np.ndarray,
    post_qa: np.ndarray,
    codes: np.ndarray,
    fuel_cfg: dict[str, Any],
    data_cfg: dict[str, Any],
) -> dict[str, int]:
    """Commission pixels (final mask on label 0) by land category, on the event grid.

    Categories, in this order, each pixel in one only: `water` (the post QA water bit or a
    `water_codes` code), `other_non_burnable` (`other_nb_codes`), then each fuel class by its
    group, then `no_fuel_label` (fill or a code in no group). Also returns `commission_px`.
    """
    diag = fuel_cfg["diagnostic"]
    commission = final & (label == int(data_cfg["labels"]["unburned"]))
    water_bit = int(data_cfg["qa_bits"]["water"])
    water = ((post_qa >> water_bit) & 1 == 1) | np.isin(
        codes, [int(c) for c in diag["water_codes"]]
    )
    other_nb = np.isin(codes, [int(c) for c in diag["other_nb_codes"]]) & ~water
    groups, _ = codes_to_groups(codes, fuel_cfg)
    rest = commission & ~water & ~other_nb
    out = {
        "commission_px": int(commission.sum()),
        "water": int((commission & water).sum()),
        "other_non_burnable": int((commission & other_nb).sum()),
    }
    for value, name in sorted((int(v), str(n)) for v, n in fuel_cfg["classes"].items()):
        out[name] = int((rest & (groups == value)).sum())
    out["no_fuel_label"] = int((rest & (groups == int(fuel_cfg["nodata"]))).sum())
    return out


def fuel_categories(fuel_cfg: dict[str, Any]) -> list[str]:
    """The exclusive land categories of `commission_categories`, in order."""
    classes = [str(n) for _, n in sorted((int(v), n) for v, n in fuel_cfg["classes"].items())]
    return ["water", "other_non_burnable", *classes, "no_fuel_label"]


def qa_counts(
    final: np.ndarray,
    label: np.ndarray,
    observable: np.ndarray,
    pre_qa: np.ndarray,
    post_qa: np.ndarray,
    data_cfg: dict[str, Any],
) -> dict[str, int]:
    """QA-bit counts of one fire; they need no LANDFIRE layer.

    Commission = final mask on label 0. Returns the commission pixels with the shadow-suspect
    bit (`qa_bits.shadow_suspect`: SCL 2 and 3, or the Fmask shadow bit) on the post date, on
    the pre date and on either date; the commission pixels with the water bit of the post date
    (`water_qa`); and the base rate: the observable label-0 pixels (`unburned_px`) and those
    with the shadow-suspect bit on either date (`shadow_either_unburned_px`).
    """
    unburned = label == int(data_cfg["labels"]["unburned"])
    commission = final & unburned
    bit = int(data_cfg["qa_bits"]["shadow_suspect"])
    post = (post_qa >> bit) & 1 == 1
    pre = (pre_qa >> bit) & 1 == 1
    water = (post_qa >> int(data_cfg["qa_bits"]["water"])) & 1 == 1
    base = unburned & observable
    return {
        "shadow_post": int((commission & post).sum()),
        "shadow_pre": int((commission & pre).sum()),
        "shadow_either": int((commission & (post | pre)).sum()),
        "water_qa": int((commission & water).sum()),
        "unburned_px": int(base.sum()),
        "shadow_either_unburned_px": int((base & (post | pre)).sum()),
    }


def diagnostic_fire(
    fire_dir: Path,
    source: Path | None,
    cfgs: Configs,
    train_cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    """Two rows (label variants `no_ignore` and `water_ignore`) for one staged fire.

    `source` is the LANDFIRE GeoTIFF of the fire's version; with None the fuel columns are
    empty (NaN) and only the commission and shadow counts are filled.
    """
    from burnmap.data.labels import pair_label
    from burnmap.imagery.radiometry import valid_mask
    from burnmap.train import baselines, evaluate

    data_cfg, fuel_cfg = cfgs.data.values, cfgs.fuel.values
    refl = data_cfg["conventions"]["reflectance"]
    pre_role, post_role = train_cfg["evaluator"]["canonical_pair"]
    pre, grid, _, _ = cog.read_raster(fire_dir / f"{pre_role}.tif")
    post, post_grid, _, _ = cog.read_raster(fire_dir / f"{post_role}.tif")
    post_qa, qa_grid, _, _ = cog.read_raster(fire_dir / f"{post_role}_qa.tif")
    pre_qa, pre_qa_grid, _, _ = cog.read_raster(fire_dir / f"{pre_role}_qa.tif")
    raw, label_grid, _, _ = cog.read_raster(fire_dir / "label.tif")
    if not (grid == post_grid == qa_grid == pre_qa_grid == label_grid):
        raise ValueError(f"{fire_dir}: the rasters are not on one grid")
    pre_valid, post_valid = valid_mask(pre, refl), valid_mask(post, refl)
    observable = pre_valid & post_valid
    method = str(fuel_cfg["diagnostic"]["baseline"])
    mask, _ = baselines.predict(method, pre, post, observable, data_cfg, train_cfg["baselines"])
    final = evaluate.postprocess(mask, observable, train_cfg["evaluator"])
    if source is not None:
        codes = warp_codes(source, grid, fuel_cfg)
    else:
        codes = np.full(grid.shape, int(fuel_cfg["source_fill"]), dtype=np.int16)
    labels = {
        "no_ignore": raw[0],
        "water_ignore": pair_label(raw[0], pre_valid, post_valid, post_qa[0], data_cfg),
    }
    rows = []
    for variant, label in labels.items():
        part: dict[str, Any] = commission_categories(
            final, label, post_qa[0], codes, fuel_cfg, data_cfg
        )
        if source is None:
            part |= {name: float("nan") for name in fuel_categories(fuel_cfg)}
        rows.append(
            {"variant": variant, "pred_px": int(final.sum())}
            | part
            | qa_counts(final, label, observable, pre_qa[0], post_qa[0], data_cfg)
        )
    return rows


def summarize_diagnostic(table: pd.DataFrame, fuel_cfg: dict[str, Any]) -> list[str]:
    """Shares of commission per variant, pooled over pixels (fires with much commission weigh
    more; the per-fire medians are given too). QA-bit shares over all scored fires; land
    categories and the go share over the fires with a LANDFIRE layer."""
    diag = fuel_cfg["diagnostic"]
    lines = []
    for variant, part in table.groupby("variant", sort=True):
        total = int(part["commission_px"].sum())
        fires = part["Event_ID"].nunique()
        lines.append(f"[{variant}] {fires} fires, {total} commission pixels (30 m)")
        if total == 0:
            continue
        for name, what in (
            ("shadow_post", "post date"),
            ("shadow_pre", "pre date"),
            ("shadow_either", "either date"),
        ):
            lines.append(f"  shadow-suspect, {what:11s} {part[name].sum() / total:7.2%}")
        base = part["shadow_either_unburned_px"].sum() / max(int(part["unburned_px"].sum()), 1)
        lines.append(f"  shadow-suspect base rate (either date, unburned pixels) {base:7.2%}")
        lines.append(f"  water bit, post date (QA) {part['water_qa'].sum() / total:7.2%}")
        scored = part[part["commission_px"] > 0]
        shadow = (scored["shadow_either"] / scored["commission_px"]).median()
        water = (scored["water_qa"] / scored["commission_px"]).median()
        lines.append(
            f"  per-fire median over {len(scored)} fires with commission: shadow-suspect either "
            f"date {shadow:.2%}, water bit {water:.2%}"
        )
        with_fuel = part[part["version"].notna()]
        fuel_total = int(with_fuel["commission_px"].sum())
        lines.append(
            f"  with a LANDFIRE layer: {with_fuel['Event_ID'].nunique()} fires, "
            f"{fuel_total} commission pixels"
        )
        if fuel_total == 0:
            continue
        for name in fuel_categories(fuel_cfg):
            lines.append(f"  {name:24s} {with_fuel[name].sum() / fuel_total:7.2%}")
        go = (with_fuel["water"].sum() + with_fuel["other_non_burnable"].sum()) / fuel_total
        if variant == "no_ignore":
            verdict = "at or above" if go >= float(diag["go_share"]) else "below"
            lines.append(
                f"  go share (water + other non-burnable) {go:.2%}: {verdict} "
                f"{float(diag['go_share']):.0%}"
            )
    return lines


def run_diagnostic(
    root: Path,
    cfgs: Configs,
    train_cfg: dict[str, Any],
    folds: Path,
    only: list[str] | None,
    dev_ids: list[str] | None = None,
) -> pd.DataFrame:
    """Rows of the diagnostic for the staged development fires (rows of the folds table).

    `only` limits the folds rows to these IDs. `dev_ids` adds fires that are not in the folds
    table but have a labelled stack, such as Pine Gulch (`stacks/dev/`); a fire of a hold-out
    year is refused.
    """
    from burnmap.data.normstats import read_development_fires

    fuel_cfg = cfgs.fuel.values
    fires = read_development_fires(folds, cfgs.data.values, train_cfg)
    if only:
        fires = fires[fires["Event_ID"].isin(only)]
    pairs = [(str(e), str(s)) for e, s in fires[["Event_ID", "split"]].itertuples(index=False)]
    holdout = {int(y) for y in cfgs.data["splits"]["holdout_years"]}
    for event_id in dev_ids or []:
        found = sorted((root / "stacks").glob(f"*/{event_id}/{COMPLETE}"))
        if len(found) != 1:
            raise ValueError(f"{event_id}: {len(found)} complete stacks")
        if fire_reference(root, event_id, cfgs.data.values).year in holdout:
            raise ValueError(f"{event_id}: a fire of a hold-out year never enters the check")
        pairs.append((event_id, found[0].parent.parent.name))
    rows: list[dict[str, Any]] = []
    counts = {"no_stack": 0, "no_version": 0, "no_source": 0}
    for event_id, split in pairs:
        fire_dir = root / "stacks" / split / event_id
        if not (fire_dir / COMPLETE).is_file():
            counts["no_stack"] += 1
            continue
        version = choose_version(fire_reference(root, event_id, cfgs.data.values), fuel_cfg)
        source = None if version is None else root / str(version["path"])
        if version is None:
            counts["no_version"] += 1
        elif not source.is_file():
            counts["no_source"] += 1
            source = None
        name = None if source is None else str(version["name"])
        for row in diagnostic_fire(fire_dir, source, cfgs, train_cfg):
            rows.append({"Event_ID": event_id, "version": name} | row)
    print(
        f"diagnostic: {len(rows) // 2} fires scored; {counts['no_stack']} without a stack "
        f"skipped; scored without a LANDFIRE layer: {counts['no_version']} (no version), "
        f"{counts['no_source']} (source not extracted)"
    )
    return pd.DataFrame(rows)


# --- command line -------------------------------------------------------------------------


def load_configs(args: argparse.Namespace) -> Configs:
    return Configs(
        load_config(args.config), load_config(args.data_config), load_config(args.negatives_config)
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fuel-group labels from LANDFIRE FBFM40.")
    parser.add_argument("--root", default=None, help="data root; default: BURNMAP_DATA")
    parser.add_argument("--config", required=True, help="configs/fuel_v1.yaml")
    parser.add_argument("--data-config", default="configs/data_v1.yaml")
    parser.add_argument("--negatives-config", default="configs/negatives_v1.yaml")
    parser.add_argument("--train-config", default="configs/train_v1.yaml", help="--diagnostic")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--event-id", help="stage the fuel file of one event")
    mode.add_argument("--list", action="store_true", help="print every event ID, one per line")
    mode.add_argument("--verify", action="store_true", help="check every event; merge the log")
    mode.add_argument(
        "--diagnostic",
        action="store_true",
        help="share of baseline commission per land category; needs no GPU",
    )
    mode.add_argument("--extract", metavar="VERSION", help="extract one LANDFIRE version")
    parser.add_argument("--zip", help="--extract: the downloaded archive")
    parser.add_argument("--force", action="store_true", help="stage again when a file exists")
    parser.add_argument(
        "--hash-sources",
        action="store_true",
        help="--verify: also hash extracted versions that no checked event uses",
    )
    parser.add_argument("--folds", default=None, help="--diagnostic; default splits/folds_v1")
    parser.add_argument("--event-ids", default=None, help="--diagnostic: comma-separated subset")
    parser.add_argument("--out", default=None, help="--diagnostic: the table; default under fuel/")
    parser.add_argument("--events", default=None, help="--verify: a file of Event_IDs to check")
    parser.add_argument(
        "--dev-fires", default="", help="--diagnostic: dev_fires keys to add, e.g. pine_gulch"
    )
    args = parser.parse_args(argv)

    root = data_root(args.root)
    cfgs = load_configs(args)
    fuel_cfg = cfgs.fuel.values

    if args.list:
        for event_id in event_ids(root, cfgs):
            print(event_id)
        return 0

    if args.extract:
        if not args.zip:
            parser.error("--extract needs --zip")
        version = next((v for v in parse_versions(fuel_cfg) if v["name"] == args.extract), None)
        if version is None:
            parser.error(f"no version {args.extract} in {args.config}")
        path, digest = extract_source(Path(args.zip), version, root)
        pinned = "equals the config" if version.get("sha256") else "is not pinned in the config"
        print(f"wrote {path} and {sidecar_path(path).name}\nsha256 {digest} ({pinned})")
        return 0

    if args.event_id:
        out_dir = event_dir(root, args.event_id, fuel_cfg)
        if (out_dir / str(fuel_cfg["meta"])).is_file() and not args.force:
            print(f"skip {args.event_id}: {out_dir / str(fuel_cfg['meta'])} exists")
            return 0
        result = stage_event(root, args.event_id, cfgs)
        print(f"{args.event_id}: {result}")
        return 0

    if args.verify:
        only = None
        if args.events:
            only = {line.strip() for line in Path(args.events).read_text().splitlines()}
            only.discard("")
        problems, notes, log, counts = verify(root, cfgs, only, args.hash_sources)
        for note in notes:
            print(note)
        out = root / str(fuel_cfg["root"]) / str(fuel_cfg["log"])
        out.parent.mkdir(parents=True, exist_ok=True)
        log.to_csv(out, index=False, lineterminator="\n")
        print(
            f"{counts['events']} events: {counts['files']} fuel files, {counts['logged']} log "
            f"rows ({log['reason'].value_counts().to_dict() if len(log) else {}}); "
            f"{counts['sources_hashed']} LANDFIRE files hashed; wrote {out}"
        )
        if problems:
            print(f"FAILED: {len(problems)} problems")
            for problem in problems[:50]:
                print(f"  {problem}")
            return 1
        print("PASSED")
        return 0

    train_cfg = load_config(args.train_config).values
    folds = Path(args.folds) if args.folds else root / "splits" / "folds_v1.parquet"
    only = [e.strip() for e in args.event_ids.split(",")] if args.event_ids else None
    dev = [n.strip() for n in args.dev_fires.split(",") if n.strip()]
    unknown = [n for n in dev if n not in cfgs.data["dev_fires"]]
    if unknown:
        parser.error(f"--dev-fires: {unknown} are not keys of dev_fires")
    dev_ids = [str(cfgs.data["dev_fires"][n]["event_id"]) for n in dev]
    table = run_diagnostic(root, cfgs, train_cfg, folds, only, dev_ids)
    default = root / str(fuel_cfg["root"]) / str(fuel_cfg["diagnostic"]["table"])
    out = Path(args.out) if args.out else default
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False, lineterminator="\n")
    if len(table):
        for line in summarize_diagnostic(table, fuel_cfg):
            print(line)
    print(f"wrote {out} ({len(table)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
