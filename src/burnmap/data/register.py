"""Source register and checks.

    uv run python -m burnmap.data.register --root "$DATA" --config configs/data_v1.yaml --convert
    uv run python -m burnmap.data.register --root "$DATA" --config configs/data_v1.yaml --init
    uv run python -m burnmap.data.register --root "$DATA" --verify

`--convert` makes `raw/mtbs/mtbs_5070.gpkg` (all MTBS perimeters, portal field names,
EPSG:5070, valid geometries) and `pool/mtbs_all_5070.gpkg` (perimeters 2017 to 2026, used only
for the other-burn mask). It uses pyogrio; there are no GDAL command-line programs.

`--init` writes `raw/SHA256SUMS` and brings `register/data_register_v1.csv` up to date with
`raw/download_log.tsv`. Per file, the newest successful log row wins (the log is in time
order; a failed row, sha256 `-`, is ignored). A file new to the register gets a new row. A file
that was downloaded again gets the new hash, URL and access time; its other columns are kept and
its notes record the old hash and access time. A second `--init` changes nothing.

`--verify` runs the checks and exits non-zero on any failure. Among them: every register row
for a file under raw/ has the hash that `raw/SHA256SUMS` lists, and no file under the data root
contains `sig=` or, when FIRMS_MAP_KEY is set, the value of the key. A failure names files only,
never the key. The `sig=` check skips the reference documents directly in the data root
(`sources.reference_docs`: `*.md` and `*.docx`), which mention `sig=` as text; the key check
covers every file.
"""

import argparse
import csv
import datetime as dt
import fnmatch
import hashlib
import os
import re
import sys
import zipfile
from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd
import pyogrio

from burnmap.config import data_root, load_config
from burnmap.data.pool import to_portal_names

REGISTER_FIELDS = [
    "source_id",
    "role",
    "url",
    "version",
    "access_utc",
    "file_or_collection",
    "sha256_or_item_list",
    "crs_as_read",
    "license",
    "citation",
    "attribution",
    "pulled_by",
    "notes",
]
# The environment variable whose value `--verify` looks for in every file.
KEY_ENV = "FIRMS_MAP_KEY"
_SKIP_SCAN = {".tif", ".tiff", ".zip", ".png", ".jpg"}  # binary types the text scans skip
_CHUNK = 8 * 1024 * 1024
_SHA256_HEX = re.compile(r"[0-9a-fA-F]{64}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def data_files(folder: Path) -> list[Path]:
    """Regular files under `folder`, without macOS `._*` and `.DS_Store` files."""
    return sorted(
        p
        for p in folder.rglob("*")
        if p.is_file() and not p.name.startswith("._") and p.name != ".DS_Store"
    )


def write_sha256sums(raw: Path, out: Path) -> int:
    """Write `SHA256SUMS` for every file under `raw/`, except itself and partial downloads."""
    lines = []
    for path in data_files(raw):
        if path == out or path.suffix == ".part":
            continue
        lines.append(f"{sha256_file(path)}  {path.relative_to(raw).as_posix()}\n")
    out.write_text("".join(lines))
    if len(read_sha256sums(out)) != len(lines):
        raise ValueError(f"{out}: read-back does not list {len(lines)} files")
    return len(lines)


def read_sha256sums(sums: Path) -> dict[str, str]:
    """`SHA256SUMS` as {path relative to raw/: SHA-256 hex}, in file order."""
    listed = {}
    for line in sums.read_text().splitlines():
        if line.strip():
            digest, _, name = line.partition("  ")
            listed[name] = digest
    return listed


def check_sha256sums(raw: Path, sums: Path) -> list[str]:
    """Return the problems found: a listed file that is missing or has another hash."""
    problems = []
    for name, digest in read_sha256sums(sums).items():
        path = raw / name
        if not path.is_file():
            problems.append(f"SHA256SUMS: {name} is missing")
        elif sha256_file(path) != digest:
            problems.append(f"SHA256SUMS: {name} has another hash")
    return problems


def check_register_hashes(root: Path, rows: list[dict[str, str]], sums: Path) -> list[str]:
    """Register rows that name a file under raw/ and do not hold the SHA-256 that `sums` lists.

    A row names a file when its `file_or_collection` starts with `raw/` and that path is listed
    in `sums` (`raw/SHA256SUMS`, paths relative to raw/), is a file under the data root `root`,
    or has a 64-character hex hash in `sha256_or_item_list`. Its value must then be the listed
    hash; a file that `sums` does not list is a problem too. Other rows under raw/ (a folder or a
    collection with an item-list path) are not compared.
    """
    listed = read_sha256sums(sums)
    problems = []
    for row in rows:
        name = row.get("file_or_collection") or ""
        if not name.startswith("raw/"):
            continue
        digest = (row.get("sha256_or_item_list") or "").strip()
        is_hash = _SHA256_HEX.fullmatch(digest) is not None
        want = listed.get(name.removeprefix("raw/"))
        if want is None and not is_hash and not (root / name).is_file():
            continue  # a folder or a collection, not a file
        if want is None:
            problems.append(f"register: {name} is not listed in raw/SHA256SUMS")
        elif not is_hash:
            problems.append(
                f"register: {name} has no SHA-256, raw/SHA256SUMS lists {want[:12]}... "
                "(run register --init)"
            )
        elif want.lower() != digest.lower():
            problems.append(
                f"register: {name} has SHA-256 {digest[:12]}..., "
                f"raw/SHA256SUMS lists {want[:12]}... (run register --init)"
            )
    return problems


def scan_files(root: Path, needles: list[bytes]) -> list[list[str]]:
    """For each needle, the files under `root` that contain it (paths relative to `root`).

    One pass over every data file except the binary types in `_SKIP_SCAN`. A needle that lies
    across two or more read chunks is found. Needles must not be empty.
    """
    if any(not needle for needle in needles):
        raise ValueError("an empty needle matches every file")
    hits: list[list[str]] = [[] for _ in needles]
    keep = max((len(needle) for needle in needles), default=1) - 1
    for path in data_files(root):
        if path.suffix.lower() in _SKIP_SCAN:
            continue
        todo = list(range(len(needles)))
        tail = b""
        with path.open("rb") as handle:
            while todo and (chunk := handle.read(_CHUNK)):
                window = tail + chunk
                for index in [i for i in todo if needles[i] in window]:
                    hits[index].append(path.relative_to(root).as_posix())
                    todo.remove(index)
                tail = window[-keep:] if keep else b""
    return hits


def find_signature(root: Path) -> list[str]:
    """Files under the data root that contain `sig=` (a signed URL must never be stored)."""
    return scan_files(root, [b"sig="])[0]


def reference_docs(root: Path, patterns: list[str]) -> list[str]:
    """Files directly in `root` whose name matches one of `patterns` (case-sensitive).

    These are notes, plans and reports kept next to the data. Files in subfolders never match.
    """
    return sorted(
        path.name
        for path in data_files(root)
        if path.parent == root and any(fnmatch.fnmatchcase(path.name, p) for p in patterns)
    )


def read_register(register: Path) -> list[dict[str, str]]:
    with register.open(newline="") as handle:
        return list(csv.DictReader(handle))


def current_downloads(log: Path) -> dict[str, dict[str, str]]:
    """The newest successful row of the download log per file, keyed by `raw/<path>`.

    The log is in time order, so the last successful row of a path wins. A failed row (sha256
    `-` or empty) is ignored. The keys keep the order in which each path first succeeded.
    """
    current: dict[str, dict[str, str]] = {}
    if not log.is_file():
        return current
    with log.open(newline="") as handle:
        for entry in csv.DictReader(handle, delimiter="\t"):
            if (entry.get("sha256") or "").strip() in ("", "-"):
                continue
            current[f"raw/{entry['path']}"] = entry
    return current


def mtbs_layer_path(root: Path, cfg: dict[str, Any]) -> str:
    archive = root / cfg["sources"]["mtbs_archive"]
    return f"/vsizip/{archive}" if archive.suffix == ".zip" else str(archive)


def mtbs_has_geometry(archive: Path) -> bool:
    """True when the MTBS archive holds a `.shp` file or a file geodatabase."""
    with zipfile.ZipFile(archive) as bundle:
        names = [name.lower() for name in bundle.namelist()]
    return any(n.endswith(".shp") for n in names) or any(".gdb/" in n for n in names)


def convert(root: Path, cfg: dict[str, Any]) -> None:
    """Make `mtbs_5070.gpkg` and `mtbs_all_5070.gpkg` from the MTBS archive."""
    sources, crs = cfg["sources"], cfg["conventions"]["vector_crs"]
    raw = pyogrio.read_dataframe(mtbs_layer_path(root, cfg))
    if raw.crs is None or raw.crs.to_epsg() != int(cfg["conventions"]["mtbs_crs"].split(":")[1]):
        raise SystemExit(f"MTBS reads as {raw.crs}, not {cfg['conventions']['mtbs_crs']}; stop")
    mtbs = to_portal_names(raw, cfg, sources["mtbs_schema"])
    mtbs = gpd.GeoDataFrame(mtbs, geometry="geometry", crs=raw.crs).to_crs(crs)
    mtbs["geometry"] = mtbs.geometry.make_valid()
    mtbs = mtbs.sort_values("Event_ID").reset_index(drop=True)

    out = root / sources["mtbs_5070"]
    out.parent.mkdir(parents=True, exist_ok=True)
    mtbs.to_file(out, driver="GPKG", layer="mtbs", engine="pyogrio")

    out_all, n_aux = write_aux(root, cfg, mtbs)
    print(f"wrote {out} ({len(mtbs)} perimeters) and {out_all} ({n_aux} perimeters)")


def write_aux(root: Path, cfg: dict[str, Any], mtbs: gpd.GeoDataFrame | None = None) -> tuple:
    """Write `pool/mtbs_all_5070.gpkg`: every MTBS perimeter with ignition in `pool.aux_ignition`.

    Without `mtbs`, the perimeters come from `raw/mtbs/mtbs_5070.gpkg` (EPSG:5070), so the
    auxiliary layer can be built again without touching `raw/`. Returns (path, row count).
    """
    sources = cfg["sources"]
    if mtbs is None:
        mtbs = gpd.read_file(root / sources["mtbs_5070"], engine="pyogrio")
        if mtbs["Ig_Date"].dtype != object:
            mtbs["Ig_Date"] = pd.to_datetime(mtbs["Ig_Date"]).dt.date
    start, end = (dt.date.fromisoformat(d) for d in cfg["pool"]["aux_ignition"])
    in_window = mtbs["Ig_Date"].apply(lambda d: pd.notna(d) and start <= d <= end)
    aux = mtbs.loc[in_window, ["Event_ID", "Ig_Date", "Incid_Type", "geometry"]]
    out_all = root / sources["mtbs_all_5070"]
    out_all.parent.mkdir(parents=True, exist_ok=True)
    aux.to_file(out_all, driver="GPKG", layer="mtbs_all", engine="pyogrio")
    back = gpd.read_file(out_all, engine="pyogrio")
    if len(back) != len(aux) or str(back.crs) != str(mtbs.crs):
        raise ValueError(f"{out_all}: read-back gives {len(back)} rows in {back.crs}")
    return out_all, len(aux)


def init(root: Path, cfg: dict[str, Any]) -> None:
    """Write `raw/SHA256SUMS` and bring the register up to date with the download log.

    Per file, the newest successful log row is the current download. A file without a register
    row gets one. A register row whose hash is not the current one gets the current hash, URL
    and access time, keeps its other columns, and its notes get
    `replaced <old hash, 12 characters> (<old access_utc>) on <new utc>`. Failed log rows never
    change the register, and a second run changes nothing.
    """
    sources = cfg["sources"]
    raw = root / "raw"
    count = write_sha256sums(raw, root / sources["sha256sums"])
    register = root / sources["register"]
    register.parent.mkdir(parents=True, exist_ok=True)
    rows = read_register(register) if register.is_file() else []
    by_name: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        by_name.setdefault(row["file_or_collection"], []).append(row)

    added = replaced = 0
    for name, entry in current_downloads(root / sources["download_log"]).items():
        if name not in by_name:
            row = dict.fromkeys(REGISTER_FIELDS, "") | {
                "source_id": Path(entry["path"]).stem,
                "role": Path(entry["path"]).parts[0],
                "url": entry["url"],
                "access_utc": entry["utc"],
                "file_or_collection": name,
                "sha256_or_item_list": entry["sha256"],
            }
            rows.append(row)
            by_name[name] = [row]
            added += 1
            continue
        for row in by_name[name]:
            old = row.get("sha256_or_item_list") or ""
            if old == entry["sha256"]:
                continue
            note = f"replaced {old[:12]} ({row.get('access_utc') or ''}) on {entry['utc']}"
            row["notes"] = f"{row['notes']}; {note}" if row.get("notes") else note
            row["sha256_or_item_list"] = entry["sha256"]
            row["url"] = entry["url"]
            row["access_utc"] = entry["utc"]
            replaced += 1

    with register.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=REGISTER_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    keys = ("file_or_collection", "sha256_or_item_list")
    back = read_register(register)
    if [tuple(r[k] for k in keys) for r in back] != [tuple(r[k] for k in keys) for r in rows]:
        raise ValueError(f"{register}: read-back differs from the rows written")
    print(
        f"SHA256SUMS: {count} files; register: {len(rows)} rows "
        f"({added} added, {replaced} with a new hash)"
    )


def verify(root: Path, cfg: dict[str, Any]) -> list[str]:
    """Run the source checks. Returns the list of failed checks (empty when all pass)."""
    sources = cfg["sources"]
    failed: list[str] = []

    register = root / sources["register"]
    rows: list[dict[str, str]] = []
    if not register.is_file():
        failed.append(f"{sources['register']} is missing")
    else:
        rows = read_register(register)
        if not rows:
            failed.append("the register has no rows")
        failed += [
            f"register row {row.get('source_id')!r} has no SHA-256 and no item-list path"
            for row in rows
            if not row.get("sha256_or_item_list", "").strip()
        ]

    sums = root / sources["sha256sums"]
    if sums.is_file():
        failed += check_sha256sums(root / "raw", sums)
        failed += check_register_hashes(root, rows, sums)
    else:
        failed.append("raw/SHA256SUMS is missing")

    archive = root / sources["mtbs_archive"]
    if not archive.is_file():
        failed.append(f"{sources['mtbs_archive']} is missing")
    else:
        if not mtbs_has_geometry(archive):
            failed.append("the MTBS archive has no geometry file (.shp or .gdb)")
        else:
            info = pyogrio.read_info(mtbs_layer_path(root, cfg))
            want = int(cfg["conventions"]["mtbs_crs"].split(":")[1])
            crs = gpd.GeoSeries([], crs=info["crs"]).crs if info["crs"] else None
            if crs is None or crs.to_epsg() != want:
                failed.append(f"MTBS reads as {info['crs']}, not EPSG:{want}")
            missing = [
                f for f in cfg["schema"][sources["mtbs_schema"]].values() if f not in info["fields"]
            ]
            if missing:
                failed.append(f"MTBS lacks fields of schema {sources['mtbs_schema']}: {missing}")

    eco_path = sources["eco_l3_vsi"].format(root=root)
    if not (root / sources["eco_l3_archive"]).is_file():
        failed.append(f"{sources['eco_l3_archive']} is missing")
    else:
        info = pyogrio.read_info(eco_path)
        missing = [f for f in sources["eco_l3_fields"] if f not in info["fields"]]
        if missing:
            failed.append(f"us_eco_l3 lacks fields {missing}")
        try:
            pyogrio.read_dataframe(eco_path, max_features=5).to_crs(
                cfg["conventions"]["vector_crs"]
            )
        except Exception as error:  # noqa: BLE001 - any failure of the transform is a failed check
            failed.append(f"us_eco_l3 does not transform to EPSG:5070: {error}")

    firms_dir = root / sources["firms_dir"]
    for spec in sources["firms_files"].values():
        first, last = spec["years"]
        for year in range(first, last + 1):
            path = firms_dir / spec["pattern"].format(year=year)
            if not path.is_file():
                failed.append(f"{path.relative_to(root)} is missing")
                continue
            columns = pd.read_csv(path, nrows=0).columns
            missing = [f for f in sources["firms_fields"] if f not in columns]
            if missing:
                failed.append(f"{path.name} lacks columns {missing}")

    for key in ("mtbs_5070", "mtbs_all_5070"):
        path = root / sources[key]
        if not path.is_file():
            failed.append(f"{sources[key]} is missing")
            continue
        layer = gpd.read_file(path, engine="pyogrio")
        bad = int(
            (layer.geometry.is_empty | ~layer.geometry.is_valid | layer.geometry.isna()).sum()
        )
        if bad:
            failed.append(f"{sources[key]}: {bad} geometries are empty or not valid")
        if layer.crs is None or layer.crs.to_epsg() != 5070:
            failed.append(f"{sources[key]}: CRS is {layer.crs}")

    # One pass for both needles. The reference documents in the data root mention `sig=` as text:
    # they are left out of the sig= result only, never out of the key result.
    key = os.environ.get(KEY_ENV, "")
    signed, *keyed = scan_files(root, [b"sig="] + ([key.encode()] if key else []))
    skipped = set(reference_docs(root, sources["reference_docs"]))
    signed = [path for path in signed if path not in skipped]
    if signed:
        failed.append(f"{len(signed)} files contain 'sig=': {hide_key(signed[:5], key)}")
    if keyed and keyed[0]:
        failed.append(
            f"{len(keyed[0])} files contain the value of {KEY_ENV}: {hide_key(keyed[0][:5], key)}"
        )

    stac_checks = root / "register" / "stac_checks_v1.json"
    if not stac_checks.is_file():
        failed.append("register/stac_checks_v1.json is missing (written by --network-checks)")
    # The key value never enters a message: a path that holds it (unlikely) shows `{key}`.
    return hide_key(failed, key)


def hide_key(texts: list[str], key: str) -> list[str]:
    """`texts` with every occurrence of `key` replaced by `{key}`; unchanged when `key` is empty."""
    return [text.replace(key, "{key}") for text in texts] if key else list(texts)


def network_checks(root: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    """Record two catalog facts for Pine Gulch (needs the network).

    1. The first year with items for `sentinel-2-l2a`, `hls2-l30` and `hls2-s30`.
    2. Whether duplicate Sentinel-2 items (same tile and sensing datetime) exist for
       2020-06-01 to 2020-11-30.
    Writes `register/stac_checks_v1.json` with item IDs only.
    """
    import json

    import pystac_client

    mtbs = gpd.read_file(root / cfg["sources"]["mtbs_5070"], engine="pyogrio")
    pine = mtbs[mtbs["Event_ID"] == cfg["dev_fires"]["pine_gulch"]["event_id"]].to_crs("EPSG:4326")
    bbox = [round(float(v), 4) for v in pine.total_bounds]
    client = pystac_client.Client.open(cfg["stac_api"])
    this_year = dt.datetime.now(dt.UTC).year

    first_year: dict[str, int | None] = {}
    collections = [cfg["s2l2a"]["collection"], *cfg["hls"]["collections"]]
    for collection in collections:
        first_year[collection] = None
        for year in range(2013, this_year + 1):
            search = client.search(
                collections=[collection],
                bbox=bbox,
                datetime=f"{year}-01-01/{year}-12-31",
                max_items=1,
            )
            if next(iter(search.items()), None) is not None:
                first_year[collection] = year
                break

    s2 = cfg["s2l2a"]["collection"]
    items = list(
        client.search(collections=[s2], bbox=bbox, datetime="2020-06-01/2020-11-30").items()
    )
    groups: dict[tuple[str, str], list[str]] = {}
    for item in items:
        key = (str(item.properties.get("s2:mgrs_tile")), str(item.properties.get("datetime")))
        groups.setdefault(key, []).append(item.id)
    duplicates = [sorted(ids) for ids in groups.values() if len(ids) > 1]
    result = {
        "checked_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "pine_gulch_bbox_deg": bbox,
        "first_year_with_items": first_year,
        "s2_items_2020_06_to_11": len(items),
        "s2_duplicate_groups": len(duplicates),
        "s2_duplicate_examples": duplicates[:5],
    }
    out = root / "register" / "stac_checks_v1.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Source register and checks.")
    parser.add_argument("--network-checks", action="store_true")
    parser.add_argument("--root", default=None, help="data root; default: BURNMAP_DATA")
    parser.add_argument("--config", default="configs/data_v1.yaml")
    parser.add_argument("--convert", action="store_true")
    parser.add_argument(
        "--aux", action="store_true", help="only rebuild pool/mtbs_all_5070.gpkg from raw/mtbs"
    )
    parser.add_argument("--init", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    root = data_root(args.root)
    cfg = load_config(args.config).values
    if args.convert:
        convert(root, cfg)
    elif args.aux:
        path, n = write_aux(root, cfg)
        print(f"wrote {path} ({n} perimeters)")
    if args.init:
        init(root, cfg)
    if args.network_checks:
        network_checks(root, cfg)
    if args.verify:
        failed = verify(root, cfg)
        if not os.environ.get(KEY_ENV):
            print(f"note: {KEY_ENV} is not set; the scan for its value was skipped")
        docs = reference_docs(root, cfg["sources"]["reference_docs"])
        if docs:
            print(f"note: 'sig=' is not checked in {len(docs)} reference documents: {docs}")
        for message in failed:
            print(f"FAILED: {message}")
        if failed:
            return 1
        print("register: all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
