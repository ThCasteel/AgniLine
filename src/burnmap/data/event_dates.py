"""Event dates t0 and t1 from VIIRS 375 m active-fire detections.

    uv run python -m burnmap.data.event_dates --root "$DATA" --config configs/data_v1.yaml

Detections are searched inside the perimeter buffered by 750 m, from ignition - 5 d to
ignition + 120 d (`dates.days_before_ignition`, `dates.days_after_ignition`). The pre-fire
images must show no burn and the post-fire images must show the finished burn scar. So t0 is
the first detection day or the MTBS ignition day (`Ig_Date`), whichever is earlier (the first
detection can come days after the ignition). t1 is the last detection day; when no detection
is on or after the ignition day, t1 = ignition + 7 d (`dates.fallback_span_d`, the end of a
fire with no detection). Flag F01 uses the detection days only (first to last detection, and
the gaps between detections), not t0 or t1. Flag F08: the end of the fire is not confirmed (the
last detection is less than `dates.flag_gap_d` days before the end of the search, or no
detection is on or after the ignition day). With no detection, t0 = ignition and
t1 = t0 + 7 d (`date_src` = fallback, flag F02). VIIRS gives dates only; it never changes a
label. Distances are metres in EPSG:5070.
Output: `dates/event_dates_v1.parquet`.

Sampled fires and Pine Gulch take their detections from the FIRMS yearly files. First Point
takes them from the FIRMS area-API files of burnmap.data.firms_api (`sources.firms_api.dir`):
the search zone is its AOI polygon in EPSG:5070 with no buffer, the window is the same, and
`date_src` is api_sp when the SP files have detections in zone and window, else api_nrt from
the NRT files, else fallback. Only the files of the planned requests are read. With none of
them on disk, First Point is left out of the table and the command says so; `verify --stage
dates` then reports it.
"""

import argparse
import datetime as dt
import sys
from pathlib import Path, PurePosixPath
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer
from shapely.geometry.base import BaseGeometry

from burnmap.config import data_root, load_config
from burnmap.data import firms_api

FLAG_SPAN, FLAG_NO_DETECTION, FLAG_OPEN_END = "F01", "F02", "F08"
API_SOURCES = {"sp": "api_sp", "nrt": "api_nrt"}  # product class -> date_src, in this order


def read_firms(path: Path, cfg: dict[str, Any], crs: str | None = None) -> pd.DataFrame:
    """Read one FIRMS yearly CSV: x and y in metres, `day` and `low` confidence.

    x and y are in `crs`, by default `conventions.vector_crs` (EPSG:5070). Fires outside CONUS
    (burnmap.data.field_test, Alaska) give their UTM CRS, because EPSG:5070 is valid only for
    CONUS. Rows whose `type` is not the vegetation-fire type are dropped. A file without a
    `type` column is not filtered on it.
    """
    sources = cfg["sources"]
    header = pd.read_csv(path, nrows=0).columns
    columns = list(sources["firms_fields"]) + (["type"] if "type" in header else [])
    frame = pd.read_csv(path, usecols=columns, dtype={"confidence": str})
    if "type" in frame.columns:
        frame = frame[frame["type"] == int(sources["firms_vegetation_type"])]
    target = crs or cfg["conventions"]["vector_crs"]
    to_xy = Transformer.from_crs("EPSG:4326", target, always_xy=True)
    x, y = to_xy.transform(frame["longitude"].to_numpy(), frame["latitude"].to_numpy())
    return pd.DataFrame(
        {
            "x": x,
            "y": y,
            "day": pd.to_datetime(frame["acq_date"]).dt.date.to_numpy(),
            "low": (frame["confidence"].str.lower() == sources["firms_low_confidence"]).to_numpy(),
        }
    )


def search_window(ignition: dt.date, dates_cfg: dict[str, Any]) -> tuple[dt.date, dt.date]:
    return (
        ignition - dt.timedelta(days=int(dates_cfg["days_before_ignition"])),
        ignition + dt.timedelta(days=int(dates_cfg["days_after_ignition"])),
    )


def match_detections(
    fires: gpd.GeoDataFrame, firms: pd.DataFrame, cfg: dict[str, Any]
) -> pd.DataFrame:
    """Detections inside each fire's buffered perimeter and search window.

    `fires` is in EPSG:5070 with `Event_ID` and `Ig_Date`, and `firms` from `read_firms` in the
    same CRS (another metre CRS works the same way). Returns rows (Event_ID, day, low).
    """
    dates_cfg = cfg["dates"]
    zones = fires.geometry.buffer(float(dates_cfg["firms_buffer_m"])).to_numpy()
    tree = shapely.STRtree(zones)
    points = shapely.points(firms["x"].to_numpy(), firms["y"].to_numpy())
    point_index, zone_index = tree.query(points, predicate="within")
    if len(point_index) == 0:
        return pd.DataFrame({"Event_ID": [], "day": [], "low": []})
    hits = pd.DataFrame(
        {
            "Event_ID": fires["Event_ID"].to_numpy()[zone_index],
            "ignition": fires["Ig_Date"].to_numpy()[zone_index],
            "day": firms["day"].to_numpy()[point_index],
            "low": firms["low"].to_numpy()[point_index],
        }
    )
    before = dt.timedelta(days=int(dates_cfg["days_before_ignition"]))
    after = dt.timedelta(days=int(dates_cfg["days_after_ignition"]))
    keep = [
        ignition - before <= day <= ignition + after
        for ignition, day in zip(hits["ignition"], hits["day"], strict=True)
    ]
    return hits.loc[keep, ["Event_ID", "day", "low"]]


def dates_for_fire(
    ignition: dt.date, days: list[dt.date], low: list[bool], dates_cfg: dict[str, Any]
) -> dict[str, Any]:
    """t0, t1 and the review flags of one fire from its detection days (dates, no time).

    With detections (`date_src` viirs): t0 is the first detection day or `ignition`,
    whichever is earlier. t1 is the last detection day; when the last detection day is before
    `ignition`, t1 = ignition + `fallback_span_d` days (no detection confirms the end of the
    fire, so the post-fire images start after the end of a fire with no detection). F01: the
    first and last detection days are more than `flag_span_d` days apart, or two consecutive
    detection days are more than `flag_gap_d` days apart; F01 uses the detection days only,
    not t0 or t1. F02: every detection has low confidence. F08, the end of the fire is not
    confirmed: the last detection day is less than `flag_gap_d` days before the end of the
    search (ignition + `days_after_ignition`), so the fire can have burned on after the
    search; or no detection is on or after `ignition`.

    Without detections (`date_src` fallback): t0 = ignition, t1 = t0 + `fallback_span_d` days
    and flag F02. `max_gap_d` is the largest gap between detection days, in days.

    For detections inside the search window (`search_window`), t0 <= t1 and t1 - t0 is at most
    `days_before_ignition` + `days_after_ignition` days. t0 is not earlier than the window
    start. When the last detection is on or after `ignition`, t1 is that day: not later than
    the window end and not earlier than t0. Else t1 = ignition + `fallback_span_d`, later than
    every detection, and t1 - t0 is at most `days_before_ignition` + `fallback_span_d` days.
    """
    if not days:
        return {
            "t0": ignition,
            "t1": ignition + dt.timedelta(days=int(dates_cfg["fallback_span_d"])),
            "date_src": "fallback",
            "n_det": 0,
            "n_low": 0,
            "max_gap_d": 0,
            "flags": FLAG_NO_DETECTION,
        }
    unique = sorted(set(days))
    gaps = [(b - a).days for a, b in zip(unique[:-1], unique[1:], strict=True)]
    first, last = unique[0], unique[-1]
    t0 = min(first, ignition)  # the pre-fire images end before the ignition day
    # No detection on or after the ignition day: the post-fire images start after the end of
    # a fire with no detection, not before the ignition day.
    ends_before_ignition = last < ignition
    t1 = (
        ignition + dt.timedelta(days=int(dates_cfg["fallback_span_d"]))
        if ends_before_ignition
        else last
    )
    max_gap = max(gaps) if gaps else 0
    flag_gap_d = int(dates_cfg["flag_gap_d"])
    flags = []
    if (last - first).days > int(dates_cfg["flag_span_d"]) or max_gap > flag_gap_d:
        flags.append(FLAG_SPAN)
    if all(low):
        flags.append(FLAG_NO_DETECTION)
    if ends_before_ignition or (search_window(ignition, dates_cfg)[1] - last).days < flag_gap_d:
        flags.append(FLAG_OPEN_END)
    return {
        "t0": t0,
        "t1": t1,
        "date_src": "viirs",
        "n_det": len(days),
        "n_low": int(sum(low)),
        "max_gap_d": max_gap,
        "flags": ",".join(flags),
    }


def firms_files(root: Path, cfg: dict[str, Any]) -> list[tuple[int, Path]]:
    sources = cfg["sources"]
    out = []
    for spec in sources["firms_files"].values():
        first, last = spec["years"]
        for year in range(first, last + 1):
            out.append((year, root / sources["firms_dir"] / spec["pattern"].format(year=year)))
    return out


def build(root: Path, cfg: dict[str, Any], fires: gpd.GeoDataFrame) -> pd.DataFrame:
    """Event dates for `fires` (EPSG:5070; `Event_ID`, `Ig_Date`, geometry)."""
    fires = fires.sort_values("Event_ID").reset_index(drop=True)
    windows = [search_window(d, cfg["dates"]) for d in fires["Ig_Date"]]
    parts = []
    for year, path in firms_files(root, cfg):
        in_year = np.array([lo.year <= year <= hi.year for lo, hi in windows])
        if not in_year.any():
            continue
        parts.append(match_detections(fires[in_year], read_firms(path, cfg), cfg))
    hits = pd.concat(parts) if parts else pd.DataFrame({"Event_ID": [], "day": [], "low": []})
    grouped = {event: group for event, group in hits.groupby("Event_ID")}
    rows = []
    for event, ignition in zip(fires["Event_ID"], fires["Ig_Date"], strict=True):
        group = grouped.get(event)
        days = list(group["day"]) if group is not None else []
        low = list(group["low"]) if group is not None else []
        rows.append(
            {
                "Event_ID": event,
                "Ig_Date": ignition,
                **dates_for_fire(ignition, days, low, cfg["dates"]),
            }
        )
    return pd.DataFrame(rows)


def zone_hits(
    zone: BaseGeometry, window: tuple[dt.date, dt.date], firms: pd.DataFrame
) -> pd.DataFrame:
    """Detections of `firms` (x, y in EPSG:5070) inside `zone` (EPSG:5070) and the window.

    The window is inclusive. Returns the columns `day` and `low`.
    """
    lo, hi = window
    inside = shapely.contains_xy(zone, firms["x"].to_numpy(), firms["y"].to_numpy())
    in_window = np.array([lo <= day <= hi for day in firms["day"]], dtype=bool)
    return firms.loc[inside & in_window, ["day", "low"]]


def first_point_dates(root: Path, cfg: dict[str, Any]) -> dict[str, Any] | None:
    """The event-dates row of First Point from the FIRMS area-API files, or None without files.

    Only the files of the planned requests (`firms_api.requests`) are read: their days do not
    overlap, so no detection is counted twice. Other files that match the pattern (left from
    another ignition, window or day_range) are ignored with a warning. With no planned file on
    disk the result is None.

    Zone: the AOI polygon in EPSG:5070, no buffer. Window: as for every fire. SP files
    with detections give `api_sp`; else NRT files with detections give `api_nrt`; else the
    fallback dates with flag F02. t0, t1, the counts and the flags follow `dates_for_fire`, with
    the ignition day `dev_fires.first_point.ignition`: t0 is never later than that day.
    """
    fire = cfg["dev_fires"]["first_point"]
    planned = {PurePosixPath(r.path).name for r in firms_api.requests(cfg)}
    on_disk = firms_api.api_files(root, cfg)
    extra = sorted(p.name for paths in on_disk.values() for p in paths if p.name not in planned)
    if extra:
        print(
            f"WARNING First Point: {len(extra)} FIRMS API files are not planned requests and "
            f"are ignored (another ignition, window or day_range): {', '.join(extra)}"
        )
    files = {c: [p for p in paths if p.name in planned] for c, paths in on_disk.items()}
    if not any(files.values()):
        return None
    found = {path.name for paths in files.values() for path in paths}
    if planned - found:
        print(
            f"WARNING First Point: {len(planned - found)} of {len(planned)} planned FIRMS API "
            "files are missing; the dates use the files present (run burnmap.data.firms_api)"
        )
    ignition = firms_api.ignition_date(cfg)
    zone = firms_api.aoi_5070(root, cfg)
    window = search_window(ignition, cfg["dates"])
    row = dates_for_fire(ignition, [], [], cfg["dates"])
    for product_class, date_src in API_SOURCES.items():
        parts = [zone_hits(zone, window, read_firms(p, cfg)) for p in files[product_class]]
        hits = pd.concat(parts) if parts else pd.DataFrame({"day": [], "low": []})
        if len(hits):
            days, low = list(hits["day"]), [bool(v) for v in hits["low"]]
            row = dates_for_fire(ignition, days, low, cfg["dates"]) | {"date_src": date_src}
            break
    return {"Event_ID": fire["event_id"], "Ig_Date": ignition, **row}


def target_fires(root: Path, cfg: dict[str, Any]) -> gpd.GeoDataFrame:
    """Sampled fires plus Pine Gulch, in EPSG:5070."""
    splits = gpd.read_parquet(root / "splits" / "splits_v1.parquet")
    mtbs = gpd.read_file(root / cfg["sources"]["mtbs_5070"], engine="pyogrio")
    pine = mtbs[mtbs["Event_ID"] == cfg["dev_fires"]["pine_gulch"]["event_id"]]
    fires = pd.concat(
        [splits[["Event_ID", "Ig_Date", "geometry"]], pine[["Event_ID", "Ig_Date", "geometry"]]]
    )
    fires = gpd.GeoDataFrame(fires, geometry="geometry", crs=splits.crs)
    fires["Ig_Date"] = pd.to_datetime(fires["Ig_Date"]).dt.date
    return fires.drop_duplicates("Event_ID")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Event dates from VIIRS detections.")
    parser.add_argument("--root", default=None, help="data root; default: BURNMAP_DATA")
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)
    root = data_root(args.root)
    cfg = load_config(args.config).values
    table = build(root, cfg, target_fires(root, cfg))
    first = first_point_dates(root, cfg)
    if first is None:
        api_dir = cfg["sources"]["firms_api"]["dir"]
        note = f"First Point is not in the table: no planned FIRMS API file in {api_dir}"
    else:
        table = pd.concat([table, pd.DataFrame([first])], ignore_index=True)
        table = table.sort_values("Event_ID").reset_index(drop=True)
        note = (
            f"First Point: {first['date_src']}, t0 {first['t0']}, t1 {first['t1']}, "
            f"{first['n_det']} detections"
        )
    out = root / "dates" / "event_dates_v1.parquet"
    out.parent.mkdir(exist_ok=True)
    table.to_parquet(out, index=False)
    back = pd.read_parquet(out)
    if list(back.columns) != list(table.columns) or list(back["Event_ID"]) != list(
        table["Event_ID"]
    ):
        raise ValueError(f"{out}: the read-back table differs from the table written")
    print(table["date_src"].value_counts().to_string())
    print(
        f"flags: F01 {table['flags'].str.contains(FLAG_SPAN).sum()}, "
        f"F02 {table['flags'].str.contains(FLAG_NO_DETECTION).sum()}, "
        f"F08 {table['flags'].str.contains(FLAG_OPEN_END).sum()}"
    )
    print(f"wrote {out} ({len(table)} fires); {note}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
