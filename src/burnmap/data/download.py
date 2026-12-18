"""Static-source downloads: the first step of the data pipeline.

    uv run python -m burnmap.data.download --root "$DATA" --config configs/data_v1.yaml --dry-run
    uv run python -m burnmap.data.download --root "$DATA" --config configs/data_v1.yaml
    uv run python -m burnmap.data.register --root "$DATA" --config configs/data_v1.yaml --init

The command downloads the public static sources that the register, the pool and the event
dates read: the MTBS archives, the EPA Level III ecoregions, the GACC layer and the FIRMS VIIRS
375 m yearly country files (S-NPP and NOAA-20). Every URL and path comes from
`sources.downloads` and `sources.firms_files` in configs/data_v1.yaml. No source needs a key.
`--only mtbs,eco,gacc,firms` limits the run to some folders under raw/.

A file that exists with a size above 0 bytes is skipped, so a file with data under raw/ is
never overwritten and a second run fetches only what is missing (an empty file is replaced).
A download goes to `<file>.part` and is renamed when it is complete. A body shorter than its
Content-Length is retried. Do not start two runs on the same data root at the same time.
Each fetched file adds one row to `raw/download_log.tsv`
(`utc, status, bytes, sha256, path, url`; `path` is relative to raw/), the table that
`register --init` reads. A failed file adds a row with sha256 `-`, which `register --init`
skips, and the command exits 1. A JSON or GeoJSON reply that holds an ArcGIS `error` object or
`exceededTransferLimit: true` is a failed download, although its HTTP status is 200.

After a download, run `register --init`: `raw/SHA256SUMS` also lists the download log, so it is
out of date. The Planetary Computer imagery is not downloaded here; the stager reads it per
fire (burnmap.imagery.stac). The First Point FIRMS area-API files need the personal key
FIRMS_MAP_KEY; burnmap.data.firms_api fetches them with `download_one` and `append_log`.
"""

import argparse
import csv
import datetime as dt
import http.client
import json
import os
import ssl
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from burnmap.config import data_root, load_config
from burnmap.data.register import sha256_file

LOG_FIELDS = ("utc", "status", "bytes", "sha256", "path", "url")
# Environment variables that hold keys. Their values must never reach a URL in the log.
KEY_ENVS = ("FIRMS_MAP_KEY", "PC_SDK_SUBSCRIPTION_KEY")
USER_AGENT = "burnmap-download"
_CHUNK = 8 * 1024 * 1024
_JSON_SUFFIXES = {".json", ".geojson"}

Fetcher = Callable[[str, Path, float], int]
# (reply, target) -> a short problem text, or None when the reply is good. The text never
# quotes the reply body: a service error page may echo the request, key included.
Validator = Callable[[Path, Path], str | None]


@dataclass(frozen=True)
class Download:
    """One file to fetch. `path` is relative to the data root and starts with `raw/`."""

    path: str
    url: str

    @property
    def group(self) -> str:
        """The folder under raw/ (`mtbs`, `eco`, `gacc`, `firms`)."""
        return PurePosixPath(self.path).parts[1]

    @property
    def log_path(self) -> str:
        """The path as the download log records it: relative to raw/."""
        return PurePosixPath(self.path).relative_to("raw").as_posix()


def check_url(url: str) -> None:
    """Refuse a URL that is not HTTPS, is signed, or contains the value of a key variable."""
    if not url.startswith("https://"):
        raise ValueError(f"download URL must use https: {url!r}")
    if "sig=" in url:
        raise ValueError("a signed URL must never be stored in the download log")
    for name in KEY_ENVS:
        value = os.environ.get(name)
        if value and value in url:
            raise ValueError(f"a download URL contains the value of {name}; it would be logged")


def check_path(path: str) -> None:
    """Refuse a download path that is not a file in a folder under raw/ of the data root."""
    parts = PurePosixPath(path).parts
    if len(parts) < 3 or parts[0] != "raw" or ".." in parts:
        raise ValueError(f"download path {path!r} must be a file in a folder under raw/")


def planned(cfg: dict[str, Any]) -> list[Download]:
    """All downloads from the config, in config order: `sources.downloads.files`, then FIRMS."""
    sources = cfg["sources"]
    pairs = [(entry["path"], entry["url"]) for entry in sources["downloads"]["files"]]
    for spec in sources["firms_files"].values():
        first, last = spec["years"]
        for year in range(first, last + 1):
            path = f"{sources['firms_dir']}/{spec['pattern'].format(year=year)}"
            pairs.append((path, spec["url"].format(year=year)))

    items, seen = [], set()
    for path, url in pairs:
        check_path(path)
        if path in seen:
            raise ValueError(f"download path {path!r} is listed twice")
        check_url(url)
        seen.add(path)
        items.append(Download(path=path, url=url))
    return items


def fetch(url: str, part: Path, timeout_s: float) -> int:
    """Stream `url` to `part` and return the HTTP status. Redirects are followed.

    `HTTPResponse.read` returns b"" when the server closes the connection early, without an
    error. So the byte count is compared with Content-Length (when the body is not encoded),
    and a short body raises `http.client.IncompleteRead`, which is retried.
    """
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout_s) as response, part.open("wb") as out:
        written = 0
        while chunk := response.read(_CHUNK):
            out.write(chunk)
            written += len(chunk)
        declared = response.headers.get("Content-Length")
        encoded = response.headers.get("Content-Encoding", "identity").lower() != "identity"
        if declared is not None and not encoded and written != int(declared):
            raise http.client.IncompleteRead(b"", int(declared) - written)
        return int(response.status)


def is_transient(error: BaseException) -> bool:
    """True for errors worth another attempt: HTTP 429 and 5xx, and network or TLS failures."""
    if isinstance(error, urllib.error.HTTPError):
        return error.code == 429 or error.code >= 500
    return isinstance(
        error,
        urllib.error.URLError
        | TimeoutError
        | ConnectionError
        | ssl.SSLError
        | http.client.HTTPException,
    )


def describe(error: BaseException) -> str:
    """A short error text for the log. It never contains the URL."""
    if isinstance(error, urllib.error.HTTPError):
        return f"HTTP {error.code}"
    if isinstance(error, urllib.error.URLError) and isinstance(error.reason, BaseException):
        return type(error.reason).__name__
    return type(error).__name__


def service_error(reply: Path, target: Path) -> str | None:
    """For a JSON or GeoJSON `target`: the ArcGIS error that the `reply` file holds, else None."""
    if target.suffix.lower() not in _JSON_SUFFIXES:
        return None
    try:
        body = json.loads(reply.read_bytes())
    except ValueError:
        return "reply is not valid JSON"
    if not isinstance(body, dict):
        return None
    if "error" in body:
        return "service error in the reply"
    # f=json puts the flag at the top level; f=geojson puts it under `properties`.
    properties = body.get("properties")
    nested = isinstance(properties, dict) and properties.get("exceededTransferLimit")
    if body.get("exceededTransferLimit") or nested:
        return "reply is incomplete (exceededTransferLimit)"
    return None


def utc_now() -> str:
    return dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def log_row(status: str, size: int, digest: str, item: Download) -> dict[str, str]:
    return {
        "utc": utc_now(),
        "status": status,
        "bytes": str(size),
        "sha256": digest,
        "path": item.log_path,
        "url": item.url,
    }


def download_one(
    item: Download,
    root: Path,
    settings: dict[str, Any],
    fetcher: Fetcher = fetch,
    sleep: Callable[[float], None] = time.sleep,
    validate: Validator = service_error,
) -> dict[str, str] | None:
    """Fetch one file under the data root. Returns its log row, or None when it already exists.

    `settings` is `sources.downloads`: `retries` extra attempts after a transient error, with
    `retry_delay_s` seconds between attempts and a socket timeout of `timeout_s` seconds.
    `validate` checks a non-empty reply before it replaces the target; a problem is a failed
    download and the reply is deleted. The default is the ArcGIS check of the static sources.
    """
    target = root / item.path
    if target.is_file() and target.stat().st_size > 0:
        return None
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    problem = "no attempt"
    for attempt in range(int(settings["retries"]) + 1):
        if attempt:
            sleep(float(settings["retry_delay_s"]))
        try:
            status = fetcher(item.url, part, float(settings["timeout_s"]))
        except (OSError, http.client.HTTPException) as error:
            part.unlink(missing_ok=True)
            problem = describe(error)
            if is_transient(error):
                continue
            break
        size = part.stat().st_size if part.is_file() else 0
        problem = "empty reply" if size == 0 else validate(part, target)
        if not problem and target.is_file() and target.stat().st_size > 0:
            problem = "the file appeared during the download; kept as it is"
        if problem:
            part.unlink(missing_ok=True)
            break
        part.replace(target)
        return log_row(str(status), size, sha256_file(target), item)
    return log_row(f"FAILED({problem})", 0, "-", item)


def append_log(log: Path, row: dict[str, str]) -> None:
    """Append one row to the tab-separated download log; write the header for a new log."""
    new = not log.is_file() or log.stat().st_size == 0
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=LOG_FIELDS, delimiter="\t", lineterminator="\n")
        if new:
            writer.writeheader()
        writer.writerow(row)


def run(
    root: Path,
    cfg: dict[str, Any],
    only: set[str] | None = None,
    fetcher: Fetcher = fetch,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, list[str]]:
    """Download every missing file. Returns the paths by outcome: fetched, present, failed."""
    sources = cfg["sources"]
    log = root / sources["download_log"]
    outcome: dict[str, list[str]] = {"fetched": [], "present": [], "failed": []}
    for item in planned(cfg):
        if only and item.group not in only:
            continue
        row = download_one(item, root, sources["downloads"], fetcher, sleep)
        if row is None:
            outcome["present"].append(item.path)
            print(f"present  {item.path}")
            continue
        append_log(log, row)
        failed = row["sha256"] == "-"
        outcome["failed" if failed else "fetched"].append(item.path)
        size_mib = int(row["bytes"]) / 2**20
        word = "FAILED " if failed else "fetched"
        print(f"{word}  {item.path}  {row['status']}  {size_mib:.1f} MiB")
    return outcome


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download the static sources.")
    parser.add_argument("--root", default=None, help="data root; default: BURNMAP_DATA")
    parser.add_argument("--config", default="configs/data_v1.yaml")
    parser.add_argument("--only", default="", help="raw/ folders, comma list: mtbs,eco,gacc,firms")
    parser.add_argument("--dry-run", action="store_true", help="list the files; fetch nothing")
    args = parser.parse_args(argv)
    root = data_root(args.root)
    cfg = load_config(args.config).values
    only = {name.strip() for name in args.only.split(",") if name.strip()} or None
    items = planned(cfg)
    unknown = (only or set()) - {item.group for item in items}
    if unknown:
        raise SystemExit(f"--only: no download in {sorted(unknown)}")

    if args.dry_run:
        for item in items:
            if only and item.group not in only:
                continue
            target = root / item.path
            state = "present" if target.is_file() and target.stat().st_size > 0 else "missing"
            print(f"{state}  {item.path}  {item.url}")
        return 0

    outcome = run(root, cfg, only)
    counts = ", ".join(f"{len(paths)} {name}" for name, paths in outcome.items())
    print(f"download: {counts}")
    if outcome["fetched"]:
        print("raw/SHA256SUMS is now out of date: run burnmap.data.register --init")
    return 1 if outcome["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
