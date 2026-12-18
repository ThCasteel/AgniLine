"""Field-test scenes: full Sentinel-2 L2A tiles.

    uv run python -m burnmap.data.field_test --root "$DATA" --config configs/field_test_v1.yaml \
        --out "$OUT" --fires-only
    uv run python -m burnmap.data.field_test --root "$DATA" --config configs/field_test_v1.yaml \
        --out "$OUT"

A field test runs the ENVI application on real scenes. This command picks the fires, selects
one pre-fire and one post-fire Sentinel-2 L2A overpass per fire with the scene selection rules
of `burnmap.imagery.select`, and downloads the full tiles of each overpass as Planetary
Computer serves them: the bands and the product metadata of `imagery.assets`, with no clip, no
warp and no change of values (DN as in the product). The training data is not changed: every
file goes under --out, which must be outside the data root.

Fires (configs/field_test_v1.yaml):
- conus: human-caused fires of the hold-out split (ignition year 2022, never read by training).
  The cause is `FireCause` of the WFIGS incident whose IRWIN ID is the MTBS IRWINID.
  `conus.per_region` fires per stratum (`strata.level2`, NA_L2CODE), drawn with the seed. A
  stratum with fewer fires gives all of them; the report lists the shortfall.
- alaska: MTBS wildfires in Alaska of `alaska.years` and `alaska.acres`, `alaska.count` drawn
  with the seed. The pool is CONUS only, so no Alaska fire was trained on.
- europe: the `europe.per_country` largest EFFIS burnt areas (AREA_HA) per country.

Event dates: conus from `dates/event_dates_v1.parquet` of the data root (EPSG:5070).
alaska: the same rule from the FIRMS yearly files, with the 750 m buffer in the fire UTM CRS,
because EPSG:5070 is not valid in Alaska. europe: t0 = EFFIS FIREDATE, t1 = EFFIS FINALDATE
(`date_src` effis).

Scene selection: the roles `imagery.roles` (pre_near and post_early) in the s2l2a tier only,
on the fire grid (perimeter envelope + 8 km, 30 m, fire UTM zone), with the QA layer
only. Tiles to download for the chosen overpass: one tile when the footprint of one tile covers
the whole perimeter (a tile in the fire UTM zone first), else every tile whose footprint
intersects the perimeter.

Output (--out):
  README.md                     copy of the file that the config key `readme` names, if it exists
  fires_v1.gpkg, fires_v1.csv   one row per fire; GeoPackage in EPSG:4326 with column `epsg`
  scenes_v1.parquet, .csv       one row per fire, role and tile: product, boa_offset, folder
  download_log.tsv              one row per fetched file; the URL never has a signature
  report.txt                    last line: result: PASSED or result: FAILED
  sources/                      WFIGS cause replies and EFFIS perimeters
  fires/<group>/<fire_id>/perimeter.gpkg        reference perimeter, fire UTM CRS
  fires/<group>/<fire_id>/scenes.json           the selection
  fires/<group>/<fire_id>/<pre|post>/<product>/ the files as served
  fires/<group>/<fire_id>/.complete             every file present and checked

Dev mode (`--dev`): the two check fires of `dev_fires` in configs/data_v1.yaml (Pine
Gulch and First Point), as full tiles for a test of the ENVI tool on standard Sentinel-2 scenes
instead of the clipped stacks. No fire is picked and no scene is searched: the overpasses are
the item IDs of the roles in the fire's staged `meta.json` (stacks/<split>/<fire>/meta.json),
and the tiles to download follow the same rule. Pine Gulch: MTBS perimeter, event dates and
grid of the staging. First Point: the AOI as perimeter, its `clear_pair` dates and its staging
grid. Group `dev`.

    uv run python -m burnmap.data.field_test --root "$DATA" --out "$OUT" --dev

A second run fetches only the missing files. A fire with scenes.json is not selected again, and
a fire with `.complete` is skipped. Planetary Computer URLs are signed at download time; no
signed URL is written to a file. No key is needed.
"""

import argparse
import datetime as dt
import hashlib
import json
import re
import shutil
import sys
import time
import urllib.parse
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import shapely
from shapely.geometry import shape
from shapely.geometry.base import BaseGeometry

from burnmap.config import data_root, load_config
from burnmap.data import download, event_dates
from burnmap.data.grids import WGS84, Grid, geometry_mask, grid_for_geometry, reproject_geometry
from burnmap.data.pool import _polygon_parts, stable_int, to_portal_names
from burnmap.data.register import mtbs_layer_path
from burnmap.imagery.radiometry import s2_offset_dn

GROUPS = ("conus", "alaska", "europe", "dev")
COMPLETE = ".complete"
SCENES_JSON = "scenes.json"
PERIMETER = "perimeter.gpkg"
CONFLICT = "conflict"  # cause of an IRWIN ID with two different causes in WFIGS
FIRE_COLUMNS = [
    "fire_id",
    "group",
    "region",
    "source",
    "name",
    "cause",
    "ignition",
    "t0",
    "t1",
    "date_src",
    "date_flags",
    "area_ac_src",
    "epsg",
]
SCENE_COLUMNS = [
    "fire_id",
    "group",
    "region",
    "role",
    "stac_role",
    "day",
    "valid_core",
    "flags",
    "item_id",
    "tile",
    "epsg",
    "baseline",
    "boa_offset",
    "cloud_cover",
    "product",
    "folder",
    "stack",
]
_IRWIN = re.compile(r"[0-9A-F]{8}-[0-9A-F]{4}-[0-9A-F]{4}-[0-9A-F]{4}-[0-9A-F]{12}")
_SIG = re.compile(r"sig=[^&\s'\"]*")


def redact(text: str) -> str:
    """Remove the value of every `sig=` (a SAS token) from a text."""
    return _SIG.sub("sig=REDACTED", text)


# --- sources -------------------------------------------------------------------------------


class OutDownload(download.Download):
    """A file to fetch whose `path` is relative to the output folder (not raw/ of the data root).

    The download log records the path as it is, relative to the output folder.
    """

    @property
    def group(self) -> str:
        return PurePosixPath(self.path).parts[0]

    @property
    def log_path(self) -> str:
        return self.path


def irwin_key(value: object) -> str | None:
    """An IRWIN ID as WFIGS writes it (upper case, in braces), or None for no valid ID.

    MTBS writes the ID without braces ("1E643C3B-3BE4-4669-892B-CF82B46FA820"), WFIGS with
    braces ("{1E643C3B-...}"); checked 2026-12-04.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    text = str(value).strip().strip("{}").upper()
    return f"{{{text}}}" if _IRWIN.fullmatch(text) else None


def wfigs_url(ids: Sequence[str], spec: dict[str, Any]) -> str:
    """The WFIGS query URL for the incidents with these IRWIN IDs (no geometry, JSON)."""
    where = "IrwinID IN (" + ",".join(f"'{key}'" for key in ids) + ")"
    query = urllib.parse.urlencode(
        {
            "where": where,
            "outFields": ",".join(spec["fields"]),
            "returnGeometry": "false",
            "f": "json",
        }
    )
    return f"{spec['url']}?{query}"


def wfigs_batches(ids: Iterable[str], spec: dict[str, Any]) -> list[list[str]]:
    """The sorted unique IDs in consecutive batches whose query URL has at most `max_url_chars`.

    The service refuses a longer GET URL with HTTP 404 (`sources.wfigs.max_url_chars`).
    """
    limit = int(spec["max_url_chars"])
    batches: list[list[str]] = []
    current: list[str] = []
    for key in sorted(set(ids)):
        if current and len(wfigs_url([*current, key], spec)) > limit:
            batches.append(current)
            current = []
        current.append(key)
        if len(wfigs_url(current, spec)) > limit:
            raise ValueError(f"the WFIGS URL of one IRWIN ID is longer than {limit} characters")
    if current:
        batches.append(current)
    return batches


def wfigs_downloads(ids: Iterable[str], field: dict[str, Any]) -> list[OutDownload]:
    """One download per batch. The file name holds a hash of the batch, so a second run with
    the same fires reuses the files and a changed batch never reuses a wrong file."""
    spec = field["sources"]["wfigs"]
    out = []
    for batch in wfigs_batches(ids, spec):
        digest = hashlib.sha256(",".join(batch).encode()).hexdigest()[:16]
        path = f"{field['sources']['dir']}/wfigs/irwin_{digest}.json"
        out.append(OutDownload(path=path, url=wfigs_url(batch, spec)))
    return out


def effis_url(field: dict[str, Any]) -> str:
    """The EFFIS WFS GetFeature URL for the burnt areas of `europe.countries` (GeoJSON)."""
    spec = field["sources"]["effis"]
    terms = [
        f"<PropertyIsEqualTo><PropertyName>{spec['country_field']}</PropertyName>"
        f"<Literal>{code}</Literal></PropertyIsEqualTo>"
        for code in field["europe"]["countries"]
    ]
    body = terms[0] if len(terms) == 1 else "<Or>" + "".join(terms) + "</Or>"
    params = dict(spec["params"]) | {"filter": f"<Filter>{body}</Filter>"}
    return f"{spec['url']}?{urllib.parse.urlencode(params)}"


def effis_download(field: dict[str, Any]) -> OutDownload:
    codes = "_".join(field["europe"]["countries"])
    return OutDownload(
        path=f"{field['sources']['dir']}/effis/effis_{codes}.geojson", url=effis_url(field)
    )


def read_json_bytes(path: Path) -> Any:
    """JSON from a file in UTF-8, else in Latin-1. EFFIS replies are not always UTF-8."""
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    return json.loads(text)


def json_reply_problem(reply: Path, target: Path) -> str | None:
    """Validator of the source replies: valid JSON (UTF-8 or Latin-1), no ArcGIS `error`, a
    `features` list and no `exceededTransferLimit`. The text never quotes the reply."""
    try:
        body = read_json_bytes(reply)
    except ValueError:
        return "reply is not valid JSON"
    if not isinstance(body, dict) or "error" in body:
        return "service error in the reply"
    if not isinstance(body.get("features"), list):
        return "reply has no features list"
    if body.get("exceededTransferLimit"):
        return "reply is incomplete (exceededTransferLimit)"
    return None


def fetch_sources(
    out: Path,
    items: list[OutDownload],
    settings: dict[str, Any],
    log: Path,
    fetcher: download.Fetcher = download.fetch,
    sleep: Callable[[float], None] = time.sleep,
) -> list[str]:
    """Fetch the missing source files. Returns the paths that failed."""
    failed = []
    for item in items:
        download.check_url(item.url)
        row = download.download_one(item, out, settings, fetcher, sleep, json_reply_problem)
        if row is None:
            continue
        download.append_log(log, row)
        if row["sha256"] == "-":
            failed.append(f"{item.path}: {row['status']}")
        print(f"source  {item.path}  {row['status']}")
    return failed


def read_causes(paths: Iterable[Path], field: dict[str, Any]) -> dict[str, str]:
    """IRWIN ID (WFIGS form) -> cause, from the WFIGS replies.

    An ID with two different causes gets the cause `conflict`, so it never matches
    `conus.cause`; the report counts it. An empty cause is `none`.
    """
    cause_field = field["conus"]["cause_field"]
    causes: dict[str, str] = {}
    for path in paths:
        for feature in read_json_bytes(path)["features"]:
            attrs = feature.get("attributes", {})
            key = irwin_key(attrs.get("IrwinID"))
            if key is None:
                continue
            cause = str(attrs.get(cause_field) or "none")
            causes[key] = cause if causes.get(key, cause) == cause else CONFLICT
    return causes


def read_effis(path: Path) -> gpd.GeoDataFrame:
    """EFFIS burnt areas (EPSG:4326) with `id`, `start`, `end` (dates), `area_ha`, names."""
    body = read_json_bytes(path)
    frame = gpd.GeoDataFrame.from_features(body["features"], crs=WGS84)
    out = gpd.GeoDataFrame(
        {
            "id": frame["id"].astype(str),
            "country": frame["COUNTRY"].astype(str),
            "name": frame["COMMUNE"].astype(str) + ", " + frame["PROVINCE"].astype(str),
            "start": pd.to_datetime(frame["FIREDATE"].str[:10]).dt.date,
            "end": pd.to_datetime(frame["FINALDATE"].str[:10], errors="coerce").dt.date,
            "area_ha": frame["AREA_HA"].astype(float),
        },
        # make_valid, then only the polygon parts: GEOS can give wrong results on an invalid
        # ring without an error (buffer, covers, intersects).
        geometry=[_polygon_parts(g) for g in frame.geometry.make_valid()],
        crs=WGS84,
    )
    return out


# --- fire lists ----------------------------------------------------------------------------


def draw(ids: Iterable[str], count: int, seed: int, label: str) -> list[str]:
    """`count` IDs drawn without replacement (all of them when there are fewer), sorted.

    The IDs are sorted before the draw; the generator is `default_rng([seed, stable_int(label)])`.
    """
    ordered = sorted(set(ids))
    if len(ordered) <= count:
        return ordered
    rng = np.random.default_rng([seed, stable_int(label)])
    picked = rng.choice(len(ordered), size=count, replace=False)
    return sorted(ordered[int(i)] for i in picked)


def pick_conus(
    holdout: pd.DataFrame,
    irwin: dict[str, str | None],
    causes: dict[str, str],
    level2: str,
    field: dict[str, Any],
    seed: int,
) -> tuple[list[str], dict[str, int]]:
    """Human-caused hold-out fires, `per_region` per stratum. Returns (Event_IDs, cause counts).

    `holdout` has `Event_ID` and the stratum column `level2`; `irwin` maps Event_ID to the IRWIN
    ID (WFIGS form) or None; `causes` maps the IRWIN ID to its cause.
    """
    conus = field["conus"]
    wanted = str(conus["cause"])
    cause_of = {
        event: causes.get(key, "no WFIGS record") if key else "no IRWIN ID"
        for event, key in ((e, irwin.get(e)) for e in holdout["Event_ID"])
    }
    counts: dict[str, int] = {}
    for cause in cause_of.values():
        counts[cause] = counts.get(cause, 0) + 1
    human = holdout[holdout["Event_ID"].map(cause_of) == wanted]
    picked: list[str] = []
    for region, group in human.groupby(level2, sort=True):
        label = f"field_test:conus:{region}"
        picked += draw(group["Event_ID"], int(conus["per_region"]), seed, label)
    return sorted(picked), counts


def pick_alaska(mtbs: pd.DataFrame, field: dict[str, Any], seed: int) -> list[str]:
    """MTBS fires in Alaska (Event_ID prefix) of the type, years and acres of `alaska`, drawn."""
    spec = field["alaska"]
    first, last = (int(y) for y in spec["years"])
    lo, hi = (float(a) for a in spec["acres"])
    years = pd.to_datetime(mtbs["Ig_Date"]).dt.year
    keep = (
        mtbs["Event_ID"].str.startswith(str(spec["event_id_prefix"]))
        & mtbs["Incid_Type"].isin(spec["incid_type"])
        & years.between(first, last)
        & mtbs["BurnBndAc"].astype(float).between(lo, hi)
    )
    return draw(mtbs.loc[keep, "Event_ID"], int(spec["count"]), seed, "field_test:alaska")


def pick_europe(effis: gpd.GeoDataFrame, field: dict[str, Any]) -> gpd.GeoDataFrame:
    """The `per_country` largest burnt areas (AREA_HA) per country in `years`; ties: smaller id.

    Raises when a picked fire's centroid is outside the lon/lat box of its country: the WFS
    reply then has its axes swapped (lat, lon), which some WFS versions do.
    """
    spec = field["europe"]
    first, last = (int(y) for y in spec["years"])
    years = pd.Series([d.year for d in effis["start"]], index=effis.index)
    ok = effis["country"].isin(spec["countries"]) & years.between(first, last)
    ok &= ~effis.geometry.is_empty & effis.geometry.notna()
    frame = effis[ok].copy()
    frame["id_num"] = pd.to_numeric(frame["id"], errors="coerce")
    frame = frame.sort_values(
        ["country", "area_ha", "id_num", "id"], ascending=[True, False, True, True]
    )
    picked = frame.groupby("country", sort=True).head(int(spec["per_country"]))
    for row in picked.itertuples():
        west, south, east, north = spec["country_bbox_deg"][row.country]
        point = row.geometry.representative_point()
        if not (west <= point.x <= east and south <= point.y <= north):
            raise ValueError(
                f"EFFIS {row.id}: point ({point.x:.3f}, {point.y:.3f}) is outside the lon/lat box "
                f"of {row.country}; the WFS reply may have its axes swapped"
            )
    return picked.drop(columns="id_num")


def read_firms_utm(
    root: Path, cfg: dict[str, Any], ignition: dt.date, epsg: int, cache: dict
) -> list[pd.DataFrame]:
    """The FIRMS yearly files of the search window of a fire, with x and y in EPSG:`epsg`."""
    lo, hi = event_dates.search_window(ignition, cfg["dates"])
    frames = []
    for year, path in event_dates.firms_files(root, cfg):
        if not lo.year <= year <= hi.year:
            continue
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing; run burnmap.data.download --only firms")
        key = (str(path), epsg)
        if key not in cache:
            cache[key] = event_dates.read_firms(path, cfg, crs=f"EPSG:{epsg}")
        frames.append(cache[key])
    return frames


def utm_event_dates(
    fire_id: str,
    ignition: dt.date,
    perimeter_utm: BaseGeometry,
    epsg: int,
    firms: list[pd.DataFrame],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Event dates of one fire from detections in its UTM CRS (metres; buffer 750 m)."""
    fires = gpd.GeoDataFrame(
        {"Event_ID": [fire_id], "Ig_Date": [ignition]}, geometry=[perimeter_utm], crs=f"EPSG:{epsg}"
    )
    parts = [event_dates.match_detections(fires, frame, cfg) for frame in firms]
    hits = pd.concat(parts) if parts else pd.DataFrame({"day": [], "low": []})
    return event_dates.dates_for_fire(
        ignition, list(hits["day"]), [bool(v) for v in hits["low"]], cfg["dates"]
    )


@dataclass
class Fire:
    """One field-test fire. `perimeter_src` is in `src_crs`; `grid` is the fire grid."""

    fire_id: str
    group: str
    region: str
    source: str
    name: str
    cause: str
    ignition: dt.date
    t0: dt.date
    t1: dt.date
    date_src: str
    date_flags: str
    area_ac_src: float
    perimeter_src: BaseGeometry
    src_crs: str
    grid: Grid

    @property
    def perimeter_utm(self) -> BaseGeometry:
        return reproject_geometry(self.perimeter_src, self.src_crs, self.grid.crs)

    @property
    def perimeter_wgs84(self) -> BaseGeometry:
        return reproject_geometry(self.perimeter_src, self.src_crs, WGS84)

    def folder(self, out: Path) -> Path:
        return out / "fires" / self.group / self.fire_id

    def row(self) -> dict[str, Any]:
        return {
            "fire_id": self.fire_id,
            "group": self.group,
            "region": self.region,
            "source": self.source,
            "name": self.name,
            "cause": self.cause,
            "ignition": self.ignition.isoformat(),
            "t0": self.t0.isoformat(),
            "t1": self.t1.isoformat(),
            "date_src": self.date_src,
            "date_flags": self.date_flags,
            "area_ac_src": self.area_ac_src,
            "epsg": self.grid.epsg,
        }


def fire_grid(geom: BaseGeometry, crs: str, cfg: dict[str, Any], epsg: int | None = None) -> Grid:
    """The grid of a fire: perimeter envelope in the fire UTM CRS + `grid.aoi_buffer_m`."""
    return grid_for_geometry(
        geom,
        crs,
        float(cfg["grid"]["res_m"]),
        float(cfg["grid"]["aoi_buffer_m"]),
        int(cfg["conventions"]["utm_epsg_base"]),
        epsg,
    )


def grid_of(row: pd.Series) -> Grid:
    """A Grid from a row of `grids/grids_v1.parquet` (as `stage.fire_record` reads it)."""
    return Grid(
        int(row["epsg"]),
        float(row["x0"]),
        float(row["y1"]),
        int(row["width"]),
        int(row["height"]),
        float(row["res_m"]),
    )


def effis_dates(start: dt.date, end: Any, cfg: dict[str, Any]) -> dict[str, Any]:
    """Event dates of an EFFIS fire: t0 = FIREDATE, t1 = FINALDATE (never before t0).

    Without FINALDATE: t1 = t0 + `dates.fallback_span_d`, `date_src` effis_fallback and flag F08
    (the end of the fire is not confirmed), as for an MTBS fire without a late detection.
    """
    if isinstance(end, dt.date) and not pd.isna(end):
        return {"t0": start, "t1": max(end, start), "date_src": "effis", "flags": ""}
    span = dt.timedelta(days=int(cfg["dates"]["fallback_span_d"]))
    flags = event_dates.FLAG_OPEN_END
    return {"t0": start, "t1": start + span, "date_src": "effis_fallback", "flags": flags}


def read_mtbs_raw(
    root: Path, cfg: dict[str, Any], where: str | None, geometry: bool
) -> pd.DataFrame:
    """MTBS from the archive of the data root (EDW names), as read (EPSG:4269 checked)."""
    frame = pyogrio.read_dataframe(mtbs_layer_path(root, cfg), where=where, read_geometry=geometry)
    if geometry:
        expected = int(cfg["conventions"]["mtbs_crs"].split(":")[1])
        if frame.crs is None or frame.crs.to_epsg() != expected:
            raise SystemExit(f"MTBS reads as {frame.crs}, not {cfg['conventions']['mtbs_crs']}")
    return frame


def build_fires(
    root: Path, out: Path, cfg: dict[str, Any], field: dict[str, Any], settings: dict[str, Any]
) -> tuple[list[Fire], dict[str, Any], list[str]]:
    """Fetch the sources and pick every fire. Returns (fires, notes for the report, failures)."""
    seed = int(field["seed"])
    log = out / field["outputs"]["log"]
    level2 = cfg["strata"]["level2"]
    schema = cfg["schema"][cfg["sources"]["mtbs_schema"]]
    notes: dict[str, Any] = {}

    # CONUS: the hold-out split, the MTBS IRWIN IDs and the WFIGS causes.
    splits = gpd.read_parquet(root / "splits" / "splits_v1.parquet")
    holdout = splits[splits["split"] == cfg["splits"]["holdout_split"]].sort_values("Event_ID")
    ids = read_mtbs_raw(root, cfg, None, geometry=False)
    irwin_of = dict(zip(ids[schema["Event_ID"]], ids[field["conus"]["irwin_field"]], strict=True))
    irwin = {event: irwin_key(irwin_of.get(event)) for event in holdout["Event_ID"]}
    wfigs = wfigs_downloads([key for key in irwin.values() if key], field)
    items = [*wfigs, effis_download(field)]
    failed = fetch_sources(out, items, settings, log)
    if failed:
        return [], notes, failed
    causes = read_causes([out / item.path for item in wfigs], field)
    conus_ids, notes["conus_causes"] = pick_conus(holdout, irwin, causes, level2, field, seed)
    per_region = int(field["conus"]["per_region"])
    picked = holdout[holdout["Event_ID"].isin(conus_ids)]
    found = picked[level2].value_counts()
    notes["conus_short"] = {
        str(region): int(found.get(region, 0))
        for region in sorted(splits[level2].dropna().unique())
        if found.get(region, 0) < per_region
    }
    dates = pd.read_parquet(root / "dates" / "event_dates_v1.parquet").set_index("Event_ID")
    # The grids of the staging (stage.fire_record), so a hold-out fire has the same grid, zone
    # and selection here as in its staged stack.
    grids = pd.read_parquet(root / "grids" / "grids_v1.parquet").set_index("Event_ID")
    missing = sorted(set(conus_ids) - (set(dates.index) & set(grids.index)))
    if missing:
        raise SystemExit(f"no event dates or no grid for {missing}; run event_dates and grids")

    fires: list[Fire] = []
    for row in picked.itertuples():
        d = dates.loc[row.Event_ID]
        geom = row.geometry
        fires.append(
            Fire(
                fire_id=row.Event_ID,
                group="conus",
                region=str(getattr(row, level2)),
                source="MTBS",
                name=str(row.Incid_Name),
                cause=causes[irwin[row.Event_ID]],
                ignition=pd.Timestamp(row.Ig_Date).date(),
                t0=pd.Timestamp(d["t0"]).date(),
                t1=pd.Timestamp(d["t1"]).date(),
                date_src=str(d["date_src"]),
                date_flags=str(d["flags"] if pd.notna(d["flags"]) else ""),
                area_ac_src=float(row.BurnBndAc),
                perimeter_src=geom,
                src_crs=str(splits.crs),
                grid=grid_of(grids.loc[row.Event_ID]),
            )
        )

    # Alaska: MTBS as read (EPSG:4269); dates in the fire UTM CRS.
    prefix = str(field["alaska"]["event_id_prefix"])
    raw = read_mtbs_raw(root, cfg, f"{schema['Event_ID']} LIKE '{prefix}%'", geometry=True)
    mtbs_crs = str(cfg["conventions"]["mtbs_crs"])
    alaska = gpd.GeoDataFrame(to_portal_names(raw, cfg, cfg["sources"]["mtbs_schema"]), crs=raw.crs)
    alaska["geometry"] = alaska.geometry.make_valid()
    firms_cache: dict = {}
    for event in pick_alaska(alaska, field, seed):
        row = alaska[alaska["Event_ID"] == event].iloc[0]
        grid = fire_grid(row.geometry, mtbs_crs, cfg)
        utm = reproject_geometry(row.geometry, mtbs_crs, grid.crs)
        firms = read_firms_utm(root, cfg, row["Ig_Date"], grid.epsg, firms_cache)
        d = utm_event_dates(event, row["Ig_Date"], utm, grid.epsg, firms, cfg)
        fires.append(
            Fire(
                fire_id=event,
                group="alaska",
                region=prefix,
                source="MTBS",
                name=str(row["Incid_Name"]),
                cause=causes.get(irwin_key(irwin_of.get(event)) or "", ""),
                ignition=row["Ig_Date"],
                t0=d["t0"],
                t1=d["t1"],
                date_src=d["date_src"],
                date_flags=d["flags"],
                area_ac_src=float(row["BurnBndAc"]),
                perimeter_src=row.geometry,
                src_crs=mtbs_crs,
                grid=grid,
            )
        )

    # Europe: EFFIS (EPSG:4326); dates from EFFIS.
    effis = read_effis(out / effis_download(field).path)
    acre_m2 = float(cfg["conventions"]["acre_m2"])
    for row in pick_europe(effis, field).itertuples():
        d = effis_dates(row.start, row.end, cfg)
        fires.append(
            Fire(
                fire_id=f"EFFIS_{row.id}",
                group="europe",
                region=row.country,
                source="EFFIS",
                name=row.name,
                cause="",
                ignition=row.start,
                t0=d["t0"],
                t1=d["t1"],
                date_src=d["date_src"],
                date_flags=d["flags"],
                area_ac_src=float(row.area_ha) * 1.0e4 / acre_m2,
                perimeter_src=row.geometry,
                src_crs=WGS84,
                grid=fire_grid(row.geometry, WGS84, cfg),
            )
        )
    return fires, notes, []


def fires_frame(fires: list[Fire]) -> gpd.GeoDataFrame:
    """The fire table: one row per fire, perimeter in EPSG:4326, fire UTM EPSG in `epsg`."""
    frame = gpd.GeoDataFrame(
        [fire.row() for fire in fires],
        columns=FIRE_COLUMNS,
        geometry=[fire.perimeter_wgs84 for fire in fires],
        crs=WGS84,
    )
    return frame.sort_values(["group", "region", "fire_id"]).reset_index(drop=True)


def write_fire_tables(out: Path, fires: list[Fire], field: dict[str, Any]) -> None:
    """Write fires_v1.gpkg and fires_v1.csv. An existing table with other fires stops the run:
    the output of another fire list must not be mixed with this one."""
    names = field["outputs"]
    gpkg, csv = out / names["fires"], out / names["fires_csv"]
    frame = fires_frame(fires)
    if gpkg.is_file():
        old = set(pyogrio.read_dataframe(gpkg, read_geometry=False)["fire_id"])
        if old != set(frame["fire_id"]):
            raise SystemExit(
                f"{gpkg} holds another fire list ({len(old)} fires; now {len(frame)}). "
                "Move the output folder away or give another --out."
            )
    frame.to_file(gpkg, driver="GPKG", layer="fires", engine="pyogrio")
    back = pyogrio.read_dataframe(gpkg)
    if len(back) != len(frame) or back.crs is None or back.crs.to_epsg() != 4326:
        raise OSError(f"{gpkg} did not read back as written")
    frame.drop(columns="geometry").to_csv(csv, index=False)


def write_perimeter(fire: Fire, out: Path) -> Path:
    """The reference perimeter in the fire UTM CRS, read back and checked."""
    path = fire.folder(out) / PERIMETER
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = gpd.GeoDataFrame(
        {"fire_id": [fire.fire_id], "source": [fire.source]},
        geometry=[fire.perimeter_utm],
        crs=fire.grid.crs,
    )
    frame.to_file(path, driver="GPKG", layer="perimeter", engine="pyogrio")
    back = pyogrio.read_dataframe(path)
    if len(back) != 1 or back.crs is None or back.crs.to_epsg() != fire.grid.epsg:
        raise OSError(f"{path} did not read back as written")
    return path


# --- scene selection -----------------------------------------------------------------------


def download_tiles(
    tiles: Sequence[tuple[str, int | None, BaseGeometry]], perimeter: BaseGeometry, fire_epsg: int
) -> list[str]:
    """The tiles of one overpass to download, from (item ID, EPSG, footprint) in EPSG:4326.

    `perimeter` is the zone that must be in the delivered tiles (the caller gives the core zone:
    perimeter + `core_zone.buffer_m`, which also absorbs the error of a footprint edge drawn as
    a straight line in lon/lat). In this order:
    1. one tile whose footprint covers the zone: a tile in the fire UTM zone first, then the
       smaller item ID;
    2. the fire-zone tiles that touch the zone, when together they cover it (no mosaic across
       UTM zones);
    3. every tile that touches the zone; 4. if none does, every tile of the overpass.
    """
    ordered = sorted(tiles, key=lambda t: (t[1] != fire_epsg, t[0]))
    for item_id, _, footprint in ordered:
        if footprint.covers(perimeter):
            return [item_id]
    touching = [(i, epsg, fp) for i, epsg, fp in ordered if fp.intersects(perimeter)]
    native = [(i, fp) for i, epsg, fp in touching if epsg == fire_epsg]
    if native and shapely.union_all([fp for _, fp in native]).covers(perimeter):
        return [i for i, _ in native]
    return [i for i, _, _ in touching] or [i for i, _, _ in ordered]


def product_name(item: Any) -> str:
    """The product folder name: `s2:product_uri` without ".SAFE", else the item ID."""
    uri = str(item.properties.get("s2:product_uri") or "")
    return uri.removesuffix(".SAFE") or item.id


def select_fire(fire: Fire, cfg: dict[str, Any], field: dict[str, Any]) -> tuple[dict, dict]:
    """Select the roles of one fire from the QA layer only. Returns (record, items by ID).

    The record goes to scenes.json. A role that fails has `code` R04 or R05 and no tiles.
    """
    from burnmap.imagery import masks, select, stac

    spec = field["imagery"]
    tier = spec["tier"]
    grid = fire.grid
    zone_utm = fire.perimeter_utm.buffer(float(cfg["core_zone"]["buffer_m"]))
    core = geometry_mask(zone_utm, grid)
    # The core zone in lon/lat for the tile choice: a vertex every 100 pixels, so the edges
    # follow the change of projection.
    zone_wgs84 = reproject_geometry(zone_utm.segmentize(grid.res_m * 100.0), grid.crs, WGS84)
    lon = stac.grid_centre_lon(grid)
    client = stac.open_catalog(cfg)
    collections = select.tier_collections(tier, cfg)
    found: dict[str, Any] = {}

    def search(start: dt.date, end: dt.date) -> list:
        items = stac.search_items(client, collections, grid, start, end)
        found.update({item.id: item for item in items})
        return [stac.item_info(item, cfg) for item in items]

    def valid_core(infos: list) -> float:
        qa = stac.load_qa(tier, [found[info.id] for info in infos], grid, cfg)
        return masks.valid_fraction(~stac.qa_invalid(tier, qa, cfg), core)

    record: dict[str, Any] = {"fire_id": fire.fire_id, "tier": tier, "roles": {}}
    chosen: dict[str, dt.date] = {}
    for name, role in spec["roles"].items():
        outcome = select.select_role(
            role, tier, cfg, fire.t0, fire.t1, chosen, lon, search, valid_core
        )
        entry: dict[str, Any] = {"stac_role": role, "skipped": list(outcome.skipped)}
        picked = outcome.selection
        if picked is None:
            entry |= {"code": outcome.code, "tiles": []}
            record["roles"][name] = entry
            print(f"{fire.fire_id}: {role}: {outcome.code}")
            continue
        chosen[role] = picked.day
        infos = {info.id: info for info in picked.items}
        keep = download_tiles(tile_footprints(infos, found), zone_wgs84, grid.epsg)
        entry |= {
            "code": None,
            "day": picked.day.isoformat(),
            "valid_core": round(float(picked.valid_core), 6),
            "flags": list(picked.flags),
            "overpass": sorted(infos),
            "tiles": tile_entries(keep, infos, found, name, cfg),
        }
        record["roles"][name] = entry
        print(
            f"{fire.fire_id}: {name} {picked.day} valid_core {picked.valid_core:.3f}, tiles {keep}"
        )
    return record, found


def tile_footprints(
    infos: dict[str, Any], items: dict[str, Any]
) -> list[tuple[str, int | None, BaseGeometry]]:
    """(item ID, EPSG, footprint in EPSG:4326) of each item of one overpass, for download_tiles."""
    return [(i, infos[i].epsg, shape(items[i].geometry)) for i in sorted(infos)]


def tile_entries(
    keep: Sequence[str], infos: dict[str, Any], items: dict[str, Any], name: str, cfg: dict
) -> list[dict[str, Any]]:
    """The `tiles` of one role in scenes.json: the kept items, with the BOA offset in DN."""
    return [
        {
            "item_id": i,
            "tile": infos[i].tile,
            "epsg": infos[i].epsg,
            "baseline": infos[i].baseline,
            "boa_offset": s2_offset_dn(infos[i].baseline, cfg["s2l2a"])
            if infos[i].baseline
            else None,
            "cloud_cover": infos[i].cloud_cover,
            "product": product_name(items[i]),
            "folder": f"{name}/{product_name(items[i])}",
        }
        for i in keep
    ]


def stack_meta(root: Path, fire_id: str) -> dict[str, Any]:
    """The `meta.json` of the staged stack of a fire (stacks/<split>/<fire_id>/meta.json)."""
    paths = sorted((root / "stacks").glob(f"*/{fire_id}/meta.json"))
    if len(paths) != 1:
        raise SystemExit(f"{fire_id}: expected one staged meta.json under stacks/, found {paths}")
    return json.loads(paths[0].read_text())


def dev_record(fire: Fire, root: Path, cfg: dict[str, Any], field: dict[str, Any]) -> dict:
    """The selection of a dev fire (scenes.json record) from its staged meta.json: the item IDs
    of each role, no search. The tiles to download follow `download_tiles` on the core zone."""
    from burnmap.imagery import stac

    spec = field["imagery"]
    tier = spec["tier"]
    meta = stack_meta(root, fire.fire_id)
    grid = fire.grid
    zone_utm = fire.perimeter_utm.buffer(float(cfg["core_zone"]["buffer_m"]))
    zone_wgs84 = reproject_geometry(zone_utm.segmentize(grid.res_m * 100.0), grid.crs, WGS84)
    client = stac.open_catalog(cfg)
    collection = cfg[tier]["collection"]
    record: dict[str, Any] = {
        "fire_id": fire.fire_id,
        "tier": tier,
        "roles": {},
        "selection": "staged meta.json (dev mode)",
    }
    for name, role in spec["roles"].items():
        staged = (meta.get("roles") or {}).get(role) or {}
        ids = sorted(staged.get("item_ids") or [])
        if not ids:
            raise SystemExit(f"{fire.fire_id}: the staged meta.json has no item IDs for {role}")
        items = {item.id: item for item in stac.items_by_id(client, collection, ids)}
        infos = {i: stac.item_info(items[i], cfg) for i in ids}
        keep = download_tiles(tile_footprints(infos, items), zone_wgs84, grid.epsg)
        valid = staged.get("valid_core")
        record["roles"][name] = {
            "stac_role": role,
            "skipped": [],
            "code": None,
            "day": str(staged["day"]),
            "valid_core": None if valid is None else round(float(valid), 6),
            "flags": list(staged.get("flags") or []),
            "overpass": ids,
            "tiles": tile_entries(keep, infos, items, name, cfg),
        }
        print(f"{fire.fire_id}: {name} {staged['day']} (staged), tiles {keep}")
    return record


def build_dev_fires(root: Path, cfg: dict[str, Any]) -> list[Fire]:
    """The check fires of `dev_fires` (Pine Gulch, First Point), group `dev`."""
    dev = cfg["dev_fires"]
    schema = cfg["schema"][cfg["sources"]["mtbs_schema"]]
    mtbs_crs = str(cfg["conventions"]["mtbs_crs"])
    grids = pd.read_parquet(root / "grids" / "grids_v1.parquet").set_index("Event_ID")
    dates = pd.read_parquet(root / "dates" / "event_dates_v1.parquet").set_index("Event_ID")
    acre_m2 = float(cfg["conventions"]["acre_m2"])
    fires: list[Fire] = []

    # Pine Gulch: the MTBS perimeter as read (EPSG:4269); event dates and grid of the staging.
    event = str(dev["pine_gulch"]["event_id"])
    raw = read_mtbs_raw(root, cfg, f"{schema['Event_ID']} = '{event}'", geometry=True)
    frame = gpd.GeoDataFrame(to_portal_names(raw, cfg, cfg["sources"]["mtbs_schema"]), crs=raw.crs)
    if len(frame) != 1 or event not in grids.index or event not in dates.index:
        raise SystemExit(f"{event}: need one MTBS row, a grid and event dates in the data root")
    row, d = frame.iloc[0], dates.loc[event]
    fires.append(
        Fire(
            fire_id=event,
            group="dev",
            region="pine_gulch",
            source="MTBS",
            name=str(row["Incid_Name"]),
            cause="",
            ignition=pd.Timestamp(row["Ig_Date"]).date(),
            t0=pd.Timestamp(d["t0"]).date(),
            t1=pd.Timestamp(d["t1"]).date(),
            date_src=str(d["date_src"]),
            date_flags=str(d["flags"] if pd.notna(d["flags"]) else ""),
            area_ac_src=float(row["BurnBndAc"]),
            perimeter_src=shapely.make_valid(row.geometry),
            src_crs=mtbs_crs,
            grid=grid_of(grids.loc[event]),
        )
    )

    # First Point: no MTBS perimeter; the AOI (EPSG:4326) is the perimeter; the clear-pair dates.
    fp = dev["first_point"]
    event = str(fp["event_id"])
    aoi = pyogrio.read_dataframe(root / fp["aoi"])
    if aoi.crs is None or event not in grids.index:
        raise SystemExit(f"{event}: need an AOI with a CRS and a grid in the data root")
    geom = shapely.union_all(aoi.geometry.make_valid().to_numpy())
    grid = grid_of(grids.loc[event])
    area_m2 = reproject_geometry(geom, str(aoi.crs), grid.crs).area
    fires.append(
        Fire(
            fire_id=event,
            group="dev",
            region="first_point",
            source="AOI",
            name="First Point",
            cause="",
            ignition=dt.date.fromisoformat(str(fp["ignition"])),
            t0=dt.date.fromisoformat(str(fp["clear_pair"]["pre"])),
            t1=dt.date.fromisoformat(str(fp["clear_pair"]["post"])),
            date_src="clear_pair",
            date_flags="",
            area_ac_src=area_m2 / acre_m2,
            perimeter_src=geom,
            src_crs=str(aoi.crs),
            grid=grid,
        )
    )
    return fires


def write_json(path: Path, record: dict[str, Any]) -> None:
    """Write a JSON record through a temporary file and check that it reads back as written."""
    text = json.dumps(record, indent=2, sort_keys=True, default=str)
    part = path.with_name(path.name + ".part")
    part.write_text(text + "\n")
    if json.loads(part.read_text()) != json.loads(text):
        raise OSError(f"{path}: the record did not read back as written")
    part.replace(path)


def roles_ok(record: dict[str, Any]) -> bool:
    return all(entry.get("code") is None and entry["tiles"] for entry in record["roles"].values())


# --- downloads -----------------------------------------------------------------------------


@dataclass(frozen=True)
class AssetFile:
    """One file of a tile. `path` is relative to the output folder; `url` is not signed."""

    path: str
    url: str
    item_id: str
    epsg: int | None

    @property
    def is_raster(self) -> bool:
        return PurePosixPath(self.path).suffix.lower() in {".tif", ".tiff"}


def asset_files(
    item: Any, keys: Sequence[str], folder: str, epsg: int | None
) -> tuple[list[AssetFile], list[str]]:
    """The files of the assets `keys` of one item in `folder` (relative to the output folder).

    Each file keeps the name it has in the store. Returns (files, keys the item does not have).
    Raises when two assets have the same file name.
    """
    files, missing, names = [], [], {}
    for key in keys:
        asset = item.assets.get(key)
        if asset is None:
            missing.append(key)
            continue
        url = asset.href.split("?", 1)[0]
        name = PurePosixPath(urllib.parse.urlparse(url).path).name
        if not name or name in names:
            raise ValueError(
                f"{item.id}: assets {names.get(name)} and {key} give file name {name!r}"
            )
        names[name] = key
        files.append(AssetFile(path=f"{folder}/{name}", url=url, item_id=item.id, epsg=epsg))
    return files, missing


def signed(fetcher: download.Fetcher, sign: Callable[[str], str]) -> download.Fetcher:
    """A fetcher that signs each URL just before the request. The log keeps the unsigned URL."""

    def fetch(url: str, part: Path, timeout_s: float) -> int:
        return fetcher(sign(url), part, timeout_s)

    return fetch


def download_files(
    out: Path,
    files: list[AssetFile],
    settings: dict[str, Any],
    fetcher: download.Fetcher,
    threads: int,
    sleep: Callable[[float], None] = time.sleep,
) -> list[dict[str, str] | None]:
    """Download the files with `threads` parallel requests. Returns one log row (or None for a
    file that is already there) per file, in the order of `files`."""
    for file in files:
        download.check_url(file.url)

    def one(file: AssetFile) -> dict[str, str] | None:
        item = OutDownload(path=file.path, url=file.url)
        return download.download_one(item, out, settings, fetcher, sleep)

    with ThreadPoolExecutor(max_workers=max(1, threads)) as pool:
        return list(pool.map(one, files))


def check_file(path: Path, file: AssetFile) -> str | None:
    """A problem with a downloaded file, or None: missing, empty, or a raster that does not open
    or whose CRS is not the EPSG of its tile."""
    if not path.is_file() or path.stat().st_size == 0:
        return "missing or empty"
    if not file.is_raster:
        return None
    import rasterio

    try:
        with rasterio.open(path) as src:
            epsg = src.crs.to_epsg() if src.crs else None
    except rasterio.errors.RasterioIOError as error:
        return f"does not open ({type(error).__name__})"
    if file.epsg is not None and epsg != file.epsg:
        return f"CRS EPSG:{epsg} is not the tile EPSG:{file.epsg}"
    return None


# --- one fire ------------------------------------------------------------------------------


@dataclass
class FireResult:
    fire: Fire
    record: dict[str, Any] | None = None
    fetched: int = 0
    present: int = 0
    failed: list[str] | None = None
    missing_assets: list[str] | None = None
    bytes_on_disk: int = 0
    error: str = ""
    stacks_built: int = 0
    stacks_present: int = 0

    @property
    def files_ok(self) -> bool:
        """True when the image pair exists and every downloaded file passed its check."""
        return (
            not self.error and self.record is not None and roles_ok(self.record) and not self.failed
        )

    @property
    def status(self) -> str:
        if self.error:
            return "ERROR"
        if self.record is None:
            return "not run"
        if not roles_ok(self.record):
            codes = sorted({e["code"] for e in self.record["roles"].values() if e.get("code")})
            return "no image pair (" + ", ".join(codes or ["no tile"]) + ")"
        return "FAILED files" if self.failed else "ok"


def with_fire_fields(record: dict[str, Any], fire: Fire) -> dict[str, Any]:
    """The scenes.json record with the fire fields: group, region, dates and the fire grid."""
    return record | {
        "group": fire.group,
        "region": fire.region,
        "t0": fire.t0.isoformat(),
        "t1": fire.t1.isoformat(),
        "date_src": fire.date_src,
        "grid": {
            "epsg": fire.grid.epsg,
            "x0": fire.grid.x0,
            "y1": fire.grid.y1,
            "width": fire.grid.width,
            "height": fire.grid.height,
            "res_m": fire.grid.res_m,
        },
    }


def process_fire(
    fire: Fire,
    out: Path,
    cfg: dict[str, Any],
    field: dict[str, Any],
    settings: dict[str, Any],
    fetcher: download.Fetcher,
) -> FireResult:
    """Select (or read scenes.json), download and check one fire; write `.complete` at the end."""
    from burnmap.imagery import stac

    result = FireResult(fire=fire, failed=[], missing_assets=[])
    folder = fire.folder(out)
    folder.mkdir(parents=True, exist_ok=True)
    write_perimeter(fire, out)
    scenes = folder / SCENES_JSON
    items: dict[str, Any] = {}
    if scenes.is_file():
        result.record = json.loads(scenes.read_text())
    else:
        record, items = select_fire(fire, cfg, field)
        record = with_fire_fields(record, fire)
        write_json(scenes, record)
        result.record = record
    if not roles_ok(result.record):
        return result

    tiles = [t for entry in result.record["roles"].values() for t in entry["tiles"]]
    need = sorted({t["item_id"] for t in tiles} - set(items))
    if need:
        client = stac.open_catalog(cfg)
        collection = cfg[field["imagery"]["tier"]]["collection"]
        items |= {item.id: item for item in stac.items_by_id(client, collection, need)}
    files: list[AssetFile] = []
    for tile in tiles:
        prefix = f"fires/{fire.group}/{fire.fire_id}/{tile['folder']}"
        found, missing = asset_files(
            items[tile["item_id"]], field["imagery"]["assets"], prefix, tile["epsg"]
        )
        files += found
        result.missing_assets += [f"{tile['item_id']} {key}" for key in missing]

    log = out / field["outputs"]["log"]
    rows = download_files(out, files, settings, fetcher, int(field["imagery"]["threads"]))
    for file, row in zip(files, rows, strict=True):
        if row is None:
            result.present += 1
            continue
        download.append_log(log, row)
        if row["sha256"] == "-":
            result.failed.append(f"{file.path}: {row['status']}")
        else:
            result.fetched += 1
    for file in files:
        path = out / file.path
        if any(line.startswith(f"{file.path}:") for line in result.failed):
            continue
        problem = check_file(path, file)
        if problem:
            result.failed.append(f"{file.path}: {problem}")
        else:
            result.bytes_on_disk += path.stat().st_size
    if not result.failed and not result.missing_assets:
        (folder / COMPLETE).write_text(f"{len(files)} files\n")
    return result


def complete_result(fire: Fire, out: Path, field: dict[str, Any]) -> FireResult:
    """The result of a fire with `.complete` from its files on disk, without network access."""
    folder = fire.folder(out)
    record = json.loads((folder / SCENES_JSON).read_text())
    files = [  # the files in the product folders; the stacks beside them are counted apart
        path
        for role in field["imagery"]["roles"]
        for path in (folder / role).rglob("*")
        if path.is_file() and path.parent != folder / role and not path.name.endswith(".part")
    ]
    result = FireResult(fire=fire, record=record, failed=[], missing_assets=[])
    result.present = len(files)
    result.bytes_on_disk = sum(path.stat().st_size for path in files)
    return result


# --- stacks --------------------------------------------------------------------------------


def stack_path(folder: str, field: dict[str, Any]) -> str:
    """The stack of a tile, beside its product folder: `<role>/<product><stack.suffix>`."""
    return f"{folder}{field['stack']['suffix']}"


def band_file(product_dir: Path, key: str) -> Path:
    """The file of asset `key` in a product folder, by its store name `..._<key>_<res>m.tif`."""
    found = sorted(product_dir.glob(f"*_{key}_*m.tif"))
    if len(found) != 1:
        raise FileNotFoundError(f"{product_dir.name}: {len(found)} files for {key}, expected 1")
    return found[0]


def block_mean(data: np.ndarray, factor: int, nodata: int) -> np.ndarray:
    """Mean of each `factor` x `factor` block of pixels; nodata never enters the mean.

    A block with no valid pixel is nodata. The mean is rounded half up and keeps the dtype of
    `data`. For a band whose grid starts at the corner of the coarser grid (the bands of one
    Sentinel-2 tile) this is the `average` resampling used for reflectance. Checked against GDAL
    `average` on a real 10 m band: equal except 3 of 30.1 million pixels, means of exactly x.5
    that GDAL's floating-point weights round down (1 DN).
    """
    height, width = data.shape
    if height % factor or width % factor:
        raise ValueError(f"shape {data.shape} is not a multiple of {factor}")
    blocks = data.reshape(height // factor, factor, width // factor, factor)
    valid = blocks != nodata
    total = np.where(valid, blocks, 0).sum(axis=(1, 3), dtype=np.float64)
    count = valid.sum(axis=(1, 3))
    mean = np.divide(total, count, out=np.zeros(total.shape), where=count > 0)
    return np.where(count > 0, np.floor(mean + 0.5), nodata).astype(data.dtype)


def tile_stack(
    product_dir: Path, cfg: dict[str, Any], field: dict[str, Any]
) -> tuple[np.ndarray, Grid]:
    """The `stack.bands` of one tile on its `stack.res_m` grid: (array (bands, H, W), grid).

    A band at `res_m` is copied. A finer band is averaged (`block_mean`, DN `s2l2a.dn_nodata`
    left out). The QA layer must be at `res_m`: a class layer is never averaged. Every band must
    give the same grid (EPSG, corner, shape, pixel size); else this raises.
    """
    spec = field["stack"]
    res = float(spec["res_m"])
    nodata = int(cfg["s2l2a"]["dn_nodata"])
    qa = cfg["s2l2a"]["qa_asset"]
    if cfg["resampling"]["s2_reflectance"] != "average":
        raise ValueError("the stack implements the reflectance resampling `average` only")
    import rasterio

    bands, grid = [], None
    for key in spec["bands"]:
        path = band_file(product_dir, key)
        with rasterio.open(path) as src:
            t = src.transform
            epsg = src.crs.to_epsg() if src.crs else None
            if epsg is None or t.b != 0 or t.d != 0 or t.a != -t.e:
                raise ValueError(f"{path.name}: no EPSG code, or not north up with square pixels")
            if src.nodata is not None and int(src.nodata) != nodata:
                raise ValueError(f"{path.name}: nodata {src.nodata}, expected {nodata}")
            ratio = res / t.a
            factor = int(round(ratio))
            if factor < 1 or abs(ratio - factor) > 1e-9:
                raise ValueError(f"{path.name}: {t.a} m pixels do not divide {res} m")
            if key == qa and factor != 1:
                raise ValueError(f"{path.name}: the QA layer is not at {res} m; it is not averaged")
            this = Grid(epsg, t.c, t.f, src.width // factor, src.height // factor, res)
            data = src.read(1)
        if grid is None:
            grid = this
        elif this != grid:
            raise ValueError(f"{path.name}: grid {this} differs from {grid}")
        bands.append(data if factor == 1 else block_mean(data, factor, nodata))
    dtype = np.dtype(spec["dtype"])
    return np.stack([band.astype(dtype) for band in bands]), grid


def resampling_tag(cfg: dict[str, Any], field: dict[str, Any]) -> str:
    """The RESAMPLING tag of a stack. A stack with another tag was made by another rule and is
    written again."""
    res = float(field["stack"]["res_m"])
    nodata = int(cfg["s2l2a"]["dn_nodata"])
    return (
        f"bands finer than {res:g} m: mean of the pixels of each {res:g} m pixel, DN {nodata} "
        f"left out, rounded half up; bands at {res:g} m: copied"
    )


def stack_ok(path: Path, cfg: dict[str, Any], field: dict[str, Any], epsg: int | None) -> bool:
    """True when the stack exists with the expected bands, band names, CRS and RESAMPLING tag
    (header only, no pixels)."""
    import rasterio

    if not path.is_file():
        return False
    bands = list(field["stack"]["bands"])
    try:
        with rasterio.open(path) as src:
            same_crs = epsg is None or (src.crs is not None and src.crs.to_epsg() == epsg)
            same_rule = src.tags().get("RESAMPLING") == resampling_tag(cfg, field)
            same_bands = src.count == len(bands) and list(src.descriptions) == bands
            return same_bands and same_crs and same_rule
    except rasterio.errors.RasterioIOError:
        return False


def write_stack(
    product_dir: Path, path: Path, tile: dict[str, Any], cfg: dict[str, Any], field: dict[str, Any]
) -> None:
    """Write the stack of one tile as a COG through a temporary file; `cog.write_cog` reads it
    back and checks CRS, transform, shape, dtype, nodata, band names and every pixel."""
    from burnmap.imagery import cog

    spec = field["stack"]
    array, grid = tile_stack(product_dir, cfg, field)
    if tile.get("epsg") is not None and grid.epsg != int(tile["epsg"]):
        raise ValueError(
            f"{product_dir.name}: EPSG:{grid.epsg} is not the tile EPSG:{tile['epsg']}"
        )
    nodata = int(cfg["s2l2a"]["dn_nodata"])
    tags = {
        "PRODUCT": str(tile["product"]),
        "ITEM_ID": str(tile["item_id"]),
        "TILE": str(tile["tile"]),
        "PROCESSING_BASELINE": str(tile["baseline"]),
        "BOA_OFFSET": str(tile["boa_offset"]),
        "VALUES": f"product DN; reflectance = (DN + BOA_OFFSET) / 10000; DN {nodata} is no data",
        "RESAMPLING": resampling_tag(cfg, field),
    }
    part = path.with_name(path.name + ".part.tif")
    bands = list(spec["bands"])
    cog.write_cog(part, array, grid, nodata, bands, spec["overview_kind"], cfg["cog"], tags)
    part.replace(path)


def build_stacks(result: FireResult, out: Path, cfg: dict[str, Any], field: dict[str, Any]) -> None:
    """Write the missing stacks of a fire whose files are complete. A stack that exists with the
    right header is kept. A failed stack goes into `result.failed`; the other tiles go on."""
    import rasterio

    caught = (OSError, ValueError, AssertionError, rasterio.errors.RasterioError)
    fire = result.fire
    base = fire.folder(out)
    for entry in result.record["roles"].values():
        for tile in entry["tiles"]:
            rel = stack_path(tile["folder"], field)
            path = base / rel
            if stack_ok(path, cfg, field, tile.get("epsg")):
                result.stacks_present += 1
            else:
                try:
                    write_stack(base / tile["folder"], path, tile, cfg, field)
                except caught as error:
                    name = f"fires/{fire.group}/{fire.fire_id}/{rel}"
                    result.failed.append(f"{name}: stack {type(error).__name__}: {error}")
                    continue
                result.stacks_built += 1
                print(f"{fire.fire_id}: wrote {rel}")
            result.bytes_on_disk += path.stat().st_size


def scene_rows(fire: Fire, record: dict[str, Any], field: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for name, entry in record["roles"].items():
        for tile in entry["tiles"]:
            rows.append(
                {
                    "fire_id": fire.fire_id,
                    "group": fire.group,
                    "region": fire.region,
                    "role": name,
                    "stac_role": entry["stac_role"],
                    "day": entry.get("day"),
                    "valid_core": entry.get("valid_core"),
                    "flags": ",".join(entry.get("flags", [])),
                    **{key: tile.get(key) for key in SCENE_COLUMNS[8:-1]},
                    "folder": f"fires/{fire.group}/{fire.fire_id}/{tile['folder']}",
                    "stack": f"fires/{fire.group}/{fire.fire_id}/"
                    + stack_path(tile["folder"], field),
                }
            )
    return rows


# --- report --------------------------------------------------------------------------------


def report_lines(
    results: list[FireResult], notes: dict[str, Any], field: dict[str, Any]
) -> list[str]:
    """The report text. The last line is `result: PASSED` or `result: FAILED`.

    FAILED: a fire ended with an error, a file failed its download or check, or a tile lacks an
    asset of `imagery.assets`. A fire with no usable image pair (R04 or R05) is listed but does
    not fail the run: a second run gives the same result.
    """
    per_region = int(field["conus"]["per_region"])
    lines = []
    counts = {group: sum(r.fire.group == group for r in results) for group in GROUPS}
    lines.append("fires: " + ", ".join(f"{group} {n}" for group, n in counts.items()))
    if notes.get("conus_causes"):
        causes = ", ".join(f"{k} {v}" for k, v in sorted(notes["conus_causes"].items()))
        lines.append(f"conus hold-out fires by cause: {causes}")
    short = notes.get("conus_short") or {}
    if short:
        text = ", ".join(f"{region} ({n})" for region, n in short.items())
        lines.append(
            f"conus strata with fewer than {per_region} human-caused hold-out fires: {text}"
        )
    lines.append("")
    for r in results:
        roles = []
        for name, entry in (r.record or {}).get("roles", {}).items():
            if entry.get("code"):
                roles.append(f"{name} {entry['code']}")
            else:
                roles.append(f"{name} {entry['day']} ({len(entry['tiles'])} tiles)")
        size = r.bytes_on_disk / 2**30
        lines.append(
            f"{r.fire.group:7s} {r.fire.region:6s} {r.fire.fire_id}: {r.status}; "
            + "; ".join(roles)
            + f"; {r.fetched} fetched, {r.present} present, {size:.2f} GiB"
            + f"; stacks {r.stacks_built} written, {r.stacks_present} present"
        )
        for text in (r.failed or [])[:5]:
            lines.append(f"    failed: {text}")
        for text in (r.missing_assets or [])[:5]:
            lines.append(f"    asset not in the item: {text}")
        if r.error:
            lines.append(f"    error: {redact(r.error)}")
    lines.append("")
    total = sum(r.bytes_on_disk for r in results) / 2**30
    fetched = sum(r.fetched for r in results)
    present = sum(r.present for r in results)
    failed = sum(len(r.failed or []) for r in results)
    lines.append(
        f"files: {fetched} fetched, {present} present, {failed} failed; {total:.1f} GiB checked"
    )
    built = sum(r.stacks_built for r in results)
    kept = sum(r.stacks_present for r in results)
    lines.append(f"stacks: {built} written, {kept} present (failed stacks are in the files count)")
    no_pair = [r.fire.fire_id for r in results if r.status.startswith("no image pair")]
    lines.append(
        f"fires without an image pair: {len(no_pair)}"
        + (f" ({', '.join(no_pair)})" if no_pair else "")
    )
    bad = [r for r in results if r.error or r.failed or r.missing_assets or r.record is None]
    lines.append(f"result: {'FAILED' if bad else 'PASSED'}")
    return lines


def write_scene_tables(out: Path, results: list[FireResult], field: dict[str, Any]) -> None:
    rows = [row for r in results if r.record for row in scene_rows(r.fire, r.record, field)]
    frame = pd.DataFrame(rows, columns=SCENE_COLUMNS)
    frame.to_parquet(out / field["outputs"]["scenes"], index=False)
    frame.to_csv(out / field["outputs"]["scenes_csv"], index=False)


# --- command -------------------------------------------------------------------------------


def inside(path: Path, folder: Path) -> bool:
    try:
        path.resolve().relative_to(folder.resolve())
    except ValueError:
        return False
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Field-test scenes: full Sentinel-2 L2A tiles.")
    parser.add_argument("--root", default=None, help="data root; default: BURNMAP_DATA")
    parser.add_argument("--config", default="configs/field_test_v1.yaml")
    parser.add_argument("--out", required=True, help="output folder, outside the data root")
    parser.add_argument("--fires-only", action="store_true", help="pick the fires; no imagery")
    parser.add_argument("--fire", action="append", default=[], help="only this fire ID (repeat)")
    parser.add_argument(
        "--dev", action="store_true", help="the dev fires (Pine Gulch, First Point) as full tiles"
    )
    args = parser.parse_args(argv)

    root = data_root(args.root)
    field = load_config(args.config).values
    cfg = load_config(field["data_config"]).values
    out = Path(args.out)
    if inside(out, root) or inside(root, out):
        raise SystemExit(f"--out {out} must be outside the data root {root} (and not hold it)")
    out.mkdir(parents=True, exist_ok=True)
    settings = cfg["sources"]["downloads"]

    if args.dev:
        fires, notes, failed = build_dev_fires(root, cfg), {}, []
    else:
        fires, notes, failed = build_fires(root, out, cfg, field, settings)
    if failed:
        print("source downloads failed: " + "; ".join(failed))
        (out / field["outputs"]["report"]).write_text(
            "\n".join(["source downloads failed:", *failed, "result: FAILED"]) + "\n"
        )
        return 1
    write_fire_tables(out, fires, field)
    for fire in fires:
        print(f"{fire.group:7s} {fire.region:6s} {fire.fire_id}  {fire.name}  {fire.t0}..{fire.t1}")
    print(f"{len(fires)} fires: {out / field['outputs']['fires']}")
    if args.fires_only:
        return 0

    if args.fire:
        unknown = sorted(set(args.fire) - {fire.fire_id for fire in fires})
        if unknown:
            raise SystemExit(f"--fire: not in the fire list: {unknown}")
        fires = [fire for fire in fires if fire.fire_id in args.fire]

    import planetary_computer

    from burnmap.data.stage import git_commit

    fetcher = signed(download.fetch, planetary_computer.sign)
    results = []
    for number, fire in enumerate(fires, start=1):
        print(f"[{number}/{len(fires)}] {fire.group} {fire.fire_id}")
        folder = fire.folder(out)
        try:
            if fire.group == "dev" and not (folder / SCENES_JSON).is_file():
                folder.mkdir(parents=True, exist_ok=True)
                record = with_fire_fields(dev_record(fire, root, cfg, field), fire)
                write_json(folder / SCENES_JSON, record)
            if (folder / COMPLETE).is_file() and (folder / SCENES_JSON).is_file():
                result = complete_result(fire, out, field)
            else:
                result = process_fire(fire, out, cfg, field, settings, fetcher)
            if result.files_ok:
                build_stacks(result, out, cfg, field)
        except Exception as error:  # noqa: BLE001 - one fire must not stop the others
            result = FireResult(fire=fire, error=redact(f"{type(error).__name__}: {error}"))
        print(redact(f"{fire.fire_id}: {result.status}"))
        results.append(result)

    write_scene_tables(out, results, field)
    readme = Path(field["readme"])
    if readme.is_file():
        shutil.copyfile(readme, out / "README.md")
    stamp = dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    head = [f"field test {field['version']}  {stamp}  commit {git_commit()}", f"out: {out}"]
    lines = head + report_lines(results, notes, field)
    (out / field["outputs"]["report"]).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0 if lines[-1] == "result: PASSED" else 1


if __name__ == "__main__":
    sys.exit(main())
