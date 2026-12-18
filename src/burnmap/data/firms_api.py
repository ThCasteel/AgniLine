"""First Point FIRMS area-API downloads.

    uv run python -m burnmap.data.firms_api --root "$DATA" --config configs/data_v1.yaml --dry-run
    uv run python -m burnmap.data.firms_api --root "$DATA" --config configs/data_v1.yaml
    uv run python -m burnmap.data.register --root "$DATA" --config configs/data_v1.yaml --init

The FIRMS yearly country files end in 2025, so First Point (ignition 2026) takes its event
dates from the FIRMS area API (https://firms.modaps.eosdis.nasa.gov/api/area/). The request is

    /api/area/csv/[MAP_KEY]/[SOURCE]/[west,south,east,north]/[DAY_RANGE]/[DATE]

and the reply covers the UTC days DATE .. DATE + DAY_RANGE - 1. Every value comes from
`sources.firms_api`, `dev_fires.first_point` and `dates` in configs/data_v1.yaml:

- Query box: the First Point AOI in EPSG:5070, buffered by `query_buffer_m` metres; its
  bounds are transformed to EPSG:4326 (degrees) and rounded outward to 4 decimals. The box is
  only a query; burnmap.data.event_dates selects detections with the AOI polygon itself.
- Days: ignition - `dates.days_before_ignition` .. ignition + `dates.days_after_ignition`,
  both included, in consecutive requests of `day_range` days; the last request takes the
  remaining days.
- Products: every product of `products.sp` and `products.nrt`. One file per request at
  `dir`/`pattern`, where {date} is the first day of the request.

The key comes only from the environment variable FIRMS_MAP_KEY. The URL in the download log
keeps `{key}` unfilled; the key is put into the URL just before the request and never reaches
a file, the log or the output. A reply whose first line does not hold the columns of
`sources.firms_fields` is a failed download; its body is deleted and never printed, because
an error page might echo the key. A file that exists with data is skipped. `--dry-run` lists
the planned files and their state, with no key and no network. The command exits 1 on any
failure. Afterwards run `register --init`: raw/SHA256SUMS and the register list these files.
"""

import argparse
import csv
import datetime as dt
import http.client
import os
import re
import string
import sys
import time
import urllib.parse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from pathlib import Path
from typing import Any

import pyogrio
import shapely
from pyproj import Transformer
from shapely.geometry.base import BaseGeometry

from burnmap.config import data_root, load_config
from burnmap.data import download
from burnmap.data.grids import WGS84, reproject_geometry

KEY_ENV = "FIRMS_MAP_KEY"
KEY_FIELD = "{key}"
CLASSES = ("sp", "nrt")  # product classes, in the order of preference for the event dates
# Decimals of the query box in degrees (about 11 m at 4 decimals); the box is rounded outward,
# so it only grows. Format of the API request, not a distance.
BBOX_DECIMALS = 4
_HEADER_BYTES = 4096  # a first line longer than this is not a FIRMS CSV header


class RequestFailed(OSError):
    """A request failed with an unexpected error. The message never holds the URL or the key."""


@dataclass(frozen=True)
class Request:
    """One area-API request. `date` is the first UTC day; `days` is DAY_RANGE.

    `path` is relative to the data root and starts with raw/.
    """

    product: str
    product_class: str
    date: dt.date
    days: int
    path: str


def request_windows(ignition: dt.date, cfg: dict[str, Any]) -> list[tuple[dt.date, int]]:
    """(first day, DAY_RANGE) of each request: the date search window in `day_range` steps."""
    dates_cfg = cfg["dates"]
    step = int(cfg["sources"]["firms_api"]["day_range"])
    if step < 1:
        raise ValueError(f"sources.firms_api.day_range must be 1 or more, not {step}")
    day = ignition - dt.timedelta(days=int(dates_cfg["days_before_ignition"]))
    end = ignition + dt.timedelta(days=int(dates_cfg["days_after_ignition"]))
    windows = []
    while day <= end:
        days = min(step, (end - day).days + 1)
        windows.append((day, days))
        day += dt.timedelta(days=days)
    return windows


def ignition_date(cfg: dict[str, Any]) -> dt.date:
    return dt.date.fromisoformat(str(cfg["dev_fires"]["first_point"]["ignition"]))


def requests(cfg: dict[str, Any]) -> list[Request]:
    """Every request: by product class (SP, then NRT), product in config order, then day."""
    api = cfg["sources"]["firms_api"]
    windows = request_windows(ignition_date(cfg), cfg)
    out = []
    for product_class in CLASSES:
        for product in api["products"][product_class]:
            for day, days in windows:
                name = api["pattern"].format(product=product, date=day.isoformat())
                path = f"{api['dir']}/{name}"
                download.check_path(path)
                out.append(Request(product, product_class, day, days, path))
    if len({r.path for r in out}) != len(out):
        raise ValueError("sources.firms_api.pattern gives two requests the same file name")
    return out


def _name_regex(pattern: str, products: Sequence[str]) -> re.Pattern[str]:
    """A regex for the file names of `pattern`, with groups `product` and `date`."""
    parts = []
    for literal, field, _spec, _conversion in string.Formatter().parse(pattern):
        parts.append(re.escape(literal))
        if field == "product":
            parts.append(f"(?P<product>{'|'.join(re.escape(p) for p in products)})")
        elif field == "date":
            parts.append(r"(?P<date>\d{4}-\d{2}-\d{2})")
        elif field is not None:
            raise ValueError(f"sources.firms_api.pattern has an unknown field {{{field}}}")
    return re.compile("".join(parts))


def api_files(root: Path, cfg: dict[str, Any]) -> dict[str, list[Path]]:
    """Files with data in `sources.firms_api.dir`, by product class (`sp`, `nrt`).

    The class comes from the {product} part of the file name. Names that do not follow the
    pattern (macOS `._*` files, `.part` files, unknown products) and empty files are ignored.
    """
    api = cfg["sources"]["firms_api"]
    classes = {p: c for c in CLASSES for p in api["products"][c]}
    regex = _name_regex(api["pattern"], list(classes))
    out: dict[str, list[Path]] = {c: [] for c in CLASSES}
    folder = root / api["dir"]
    if not folder.is_dir():
        return out
    for path in sorted(folder.iterdir()):
        match = regex.fullmatch(path.name)
        if match and path.is_file() and path.stat().st_size > 0:
            out[classes[match["product"]]].append(path)
    return out


def aoi_5070(root: Path, cfg: dict[str, Any]) -> BaseGeometry:
    """The First Point AOI (`dev_fires.first_point.aoi`) as one geometry in EPSG:5070 (metres)."""
    path = root / cfg["dev_fires"]["first_point"]["aoi"]
    if not path.is_file():
        raise FileNotFoundError(f"the First Point AOI is missing: {path}")
    aoi = pyogrio.read_dataframe(path)
    if aoi.crs is None or len(aoi) == 0:
        raise ValueError(f"{path}: the AOI has no CRS or no feature")
    geom = shapely.union_all(aoi.geometry.to_numpy())
    return reproject_geometry(geom, str(aoi.crs), cfg["conventions"]["vector_crs"])


def _outward(value: float, rounding: str) -> float:
    step = Decimal(1).scaleb(-BBOX_DECIMALS)
    return float(Decimal(repr(value)).quantize(step, rounding=rounding))


def query_box(zone_5070: BaseGeometry, cfg: dict[str, Any]) -> tuple[float, float, float, float]:
    """(west, south, east, north) in degrees, EPSG:4326: the query box of the area API.

    `zone_5070` is in EPSG:5070. It is buffered by `query_buffer_m` metres in EPSG:5070; the
    bounds are transformed with densified edges and rounded outward to BBOX_DECIMALS decimals.
    """
    buffer_m = float(cfg["sources"]["firms_api"]["query_buffer_m"])
    bounds_m = zone_5070.buffer(buffer_m).bounds
    to_wgs84 = Transformer.from_crs(cfg["conventions"]["vector_crs"], WGS84, always_xy=True)
    west, south, east, north = to_wgs84.transform_bounds(*bounds_m)
    return (
        _outward(west, ROUND_FLOOR),
        _outward(south, ROUND_FLOOR),
        _outward(east, ROUND_CEILING),
        _outward(north, ROUND_CEILING),
    )


def bbox_text(box: tuple[float, float, float, float]) -> str:
    return ",".join(f"{v:.{BBOX_DECIMALS}f}" for v in box)


def downloads(
    cfg: dict[str, Any], box: tuple[float, float, float, float]
) -> list[download.Download]:
    """One `download.Download` per request. The URL keeps `{key}` unfilled (it is logged)."""
    template = cfg["sources"]["firms_api"]["url"]
    if KEY_FIELD not in template:
        raise ValueError(f"sources.firms_api.url must hold {KEY_FIELD}")
    bbox = bbox_text(box)
    items = []
    for request in requests(cfg):
        url = template.format(
            key=KEY_FIELD,
            product=request.product,
            bbox=bbox,
            days=request.days,
            date=request.date.isoformat(),
        )
        download.check_url(url)
        items.append(download.Download(path=request.path, url=url))
    return items


def csv_header_check(fields: Sequence[str]) -> download.Validator:
    """A validator: the first line of the reply must hold every column of `fields`.

    The problem text never quotes the reply.
    """
    required = set(fields)

    def check(reply: Path, target: Path) -> str | None:
        with reply.open("rb") as handle:
            first = handle.readline(_HEADER_BYTES)
        text = first.decode("utf-8", errors="replace").lstrip("﻿").strip()
        names = {name.strip() for name in next(csv.reader([text]), [])}
        if not required <= names:
            return "reply is not a FIRMS CSV"
        return None

    return check


def keyed_fetcher(key: str, fetch: download.Fetcher | None = None) -> download.Fetcher:
    """A fetcher that puts `key` into the URL just before the request.

    Network and HTTP errors pass through: `download_one` records only their type or HTTP
    code. Any other error, whose message might hold the URL, becomes `RequestFailed` with the
    error type only.
    """
    quoted = urllib.parse.quote(key, safe="")

    def fetcher(url: str, part: Path, timeout_s: float) -> int:
        inner = fetch or download.fetch
        try:
            return inner(url.replace(KEY_FIELD, quoted), part, timeout_s)
        except (OSError, http.client.HTTPException):
            raise
        except Exception as error:  # noqa: BLE001 - the message might hold the key
            raise RequestFailed(f"request failed with {type(error).__name__}") from None

    return fetcher


def _present(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def run(
    root: Path,
    cfg: dict[str, Any],
    items: list[download.Download],
    key: str,
    fetch: download.Fetcher | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, list[str]]:
    """Fetch every missing file of `items`. Returns the paths by outcome: fetched, present, failed.

    `fetch` (default: `download.fetch`) receives the URL with the key filled in.
    """
    sources = cfg["sources"]
    log = root / sources["download_log"]
    fetcher = keyed_fetcher(key, fetch)
    validate = csv_header_check(sources["firms_fields"])
    outcome: dict[str, list[str]] = {"fetched": [], "present": [], "failed": []}
    for item in items:
        row = download.download_one(item, root, sources["downloads"], fetcher, sleep, validate)
        if row is None:
            outcome["present"].append(item.path)
            print(f"present  {item.path}")
            continue
        download.append_log(log, row)
        failed = row["sha256"] == "-"
        outcome["failed" if failed else "fetched"].append(item.path)
        word = "FAILED " if failed else "fetched"
        print(f"{word}  {item.path}  {row['status']}  {int(row['bytes']) / 1024:.1f} KiB")
    return outcome


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="First Point FIRMS area-API files.")
    parser.add_argument("--root", default=None, help="data root; default: BURNMAP_DATA")
    parser.add_argument("--config", default="configs/data_v1.yaml")
    parser.add_argument("--dry-run", action="store_true", help="list the files; fetch nothing")
    args = parser.parse_args(argv)
    root = data_root(args.root)
    cfg = load_config(args.config).values
    try:
        box = query_box(aoi_5070(root, cfg), cfg)
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(str(error)) from None
    items = downloads(cfg, box)
    missing = {item.path for item in items if not _present(root / item.path)}
    print(f"query box, EPSG:4326 degrees (a query only): {bbox_text(box)}")

    if args.dry_run:
        for item in items:
            state = "missing" if item.path in missing else "present"
            print(f"{state}  {item.path}  {item.url}")
        print(f"firms_api: {len(items)} planned, {len(missing)} missing")
        return 0

    key = os.environ.get(KEY_ENV, "").strip()
    if missing and not key:
        print(
            f"{KEY_ENV} is not set: {len(missing)} files need the FIRMS area API. "
            f"Set {KEY_ENV} in the environment (never in a file) and run again.",
            file=sys.stderr,
        )
        return 1
    outcome = run(root, cfg, items, key)
    counts = ", ".join(f"{len(paths)} {name}" for name, paths in outcome.items())
    print(f"firms_api: {counts}")
    if outcome["fetched"]:
        print("raw/SHA256SUMS is now out of date: run burnmap.data.register --init")
    return 1 if outcome["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
