"""Example data of the release.

    uv run python -m burnmap.data.examples --root "$DATA" --fires pine_gulch,first_point --toy 10

Writes `examples/<name>/` for each development fire named in `--fires` (keys of `dev_fires` in
`configs/data_v1.yaml`) and `examples/toy<N>/<Event_ID>/` for the first N fires of the `toy10`
list (`stage_list.toy_fires`: one training fire from each of the largest Level II strata). Each
example folder holds:

- copies of the staged stack files (`stacks/<split>/<Event_ID>/`; hidden files such as
  `.complete` and the macOS `._*` files are not copied); each copy is checked by SHA-256;
- `aoi.geojson`: the AOI in EPSG:4326 (degrees). A fire: the footprint of its grid (the fire UTM
  box with a vertex every 100 pixels). First Point: the supplied AOI polygon;
- `perimeter.gpkg`: the MTBS perimeter in the fire UTM CRS (EPSG:326zz, metres), layer
  `perimeter`. First Point has no perimeter, so it has no `perimeter.gpkg`;
- `event.json`: IDs, ignition date, event dates, tier, grid (EPSG, affine in metres, shape);
- `stac_items.json`: per role the acquisition day and the STAC item IDs (never a URL of an
  asset and never a signature), with the STAC API root.

An example folder is written in a temporary folder beside it and then replaces the old one.
"""

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd
import pyogrio
from shapely.geometry.base import BaseGeometry

from burnmap.config import data_root, load_config
from burnmap.data.grids import WGS84, Grid, aoi_footprint, reproject_geometry
from burnmap.data.stage import COMPLETE
from burnmap.data.stage_list import build_list

EXAMPLES_DIR = "examples"
TOY_TOKEN = "toy10"  # stage_list order token
PERIMETER_LAYER = "perimeter"


def stack_dir(root: Path, event_id: str) -> Path:
    """The one complete stack folder of a fire. Raises ValueError for none or several."""
    found = sorted(p.parent for p in (root / "stacks").glob(f"*/{event_id}/{COMPLETE}"))
    if len(found) != 1:
        raise ValueError(f"{event_id}: {len(found)} complete stacks under {root / 'stacks'}")
    return found[0]


def grid_from_meta(meta: dict[str, Any]) -> Grid:
    """The fire grid from `meta.json` (EPSG, affine in metres, shape). North up, square pixels."""
    a, b, x0, d, e, y1 = (float(v) for v in meta["affine"])
    if b != 0.0 or d != 0.0 or e != -a:
        raise ValueError(f"{meta['Event_ID']}: not a north-up grid with square pixels")
    height, width = (int(v) for v in meta["shape"])
    return Grid(int(meta["epsg"]), x0, y1, width, height, a)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def copy_stack(source: Path, target: Path) -> list[str]:
    """Copy the visible files of a stack folder; check each copy by SHA-256. Returns the names."""
    names = []
    for path in sorted(source.iterdir()):
        if path.name.startswith(".") or not path.is_file():
            continue
        shutil.copy2(path, target / path.name)
        if _sha256(target / path.name) != _sha256(path):
            raise OSError(f"{target / path.name}: the copy differs from {path}")
        names.append(path.name)
    return names


def fire_record(root: Path, event_id: str, cfg: dict[str, Any]) -> dict[str, Any]:
    """Perimeter (EPSG:5070, metres) and attributes of a fire; First Point has no perimeter.

    A sampled fire comes from `splits/splits_v1.parquet`, Pine Gulch from `sources.mtbs_5070`.
    """
    dev = cfg["dev_fires"]
    if event_id == str(dev["first_point"]["event_id"]):
        return {"perimeter": None, "Ig_Date": str(dev["first_point"]["ignition"])}
    columns = ["Event_ID", "Incid_Name", "Ig_Date", "BurnBndAc", "geometry"]
    splits = gpd.read_parquet(
        root / "splits" / "splits_v1.parquet",
        columns=columns,
        filters=[("Event_ID", "==", event_id)],
    )
    if len(splits) == 1:
        frame = splits
    elif event_id == str(dev["pine_gulch"]["event_id"]):
        frame = pyogrio.read_dataframe(
            root / cfg["sources"]["mtbs_5070"], where=f"Event_ID = '{event_id}'"
        )
    else:
        raise ValueError(f"{event_id} is not a sampled fire and not a development fire")
    if len(frame) != 1:
        raise ValueError(f"{event_id}: {len(frame)} perimeter records")
    crs = cfg["conventions"]["vector_crs"]
    if frame.crs is None or frame.crs.to_epsg() != int(crs.split(":")[1]):
        raise ValueError(f"{event_id}: perimeter in {frame.crs}, not {crs}")
    row = frame.iloc[0]
    return {
        "perimeter": frame.geometry.iloc[0],
        "Incid_Name": None if pd.isna(row.get("Incid_Name")) else str(row.get("Incid_Name")),
        "Ig_Date": str(pd.Timestamp(row["Ig_Date"]).date()),
        "BurnBndAc": None if pd.isna(row.get("BurnBndAc")) else float(row.get("BurnBndAc")),
    }


def aoi_wgs84(root: Path, event_id: str, grid: Grid, cfg: dict[str, Any]) -> BaseGeometry:
    """AOI in EPSG:4326: First Point's supplied polygon, else the footprint of the fire grid."""
    first_point = cfg["dev_fires"]["first_point"]
    if event_id == str(first_point["event_id"]):
        aoi = pyogrio.read_dataframe(root / first_point["aoi"])
        return reproject_geometry(aoi.geometry.iloc[0], str(aoi.crs), WGS84)
    return aoi_footprint(grid, WGS84)


def _write_json(path: Path, content: dict[str, Any]) -> None:
    text = json.dumps(content, indent=2, sort_keys=True) + "\n"
    if "sig=" in text:
        raise ValueError(f"{path}: never write a signature")
    path.write_text(text, newline="\n")


def _write_vector(path: Path, geom: BaseGeometry, crs: str, event_id: str, **kwargs: Any) -> None:
    """Write one feature and read it back: CRS and feature count."""
    frame = gpd.GeoDataFrame({"Event_ID": [event_id]}, geometry=[geom], crs=crs)
    frame.to_file(path, engine="pyogrio", **kwargs)
    back = gpd.read_file(path, engine="pyogrio")
    if back.crs is None or back.crs.to_epsg() != frame.crs.to_epsg() or len(back) != 1:
        raise OSError(f"{path}: CRS {back.crs} or {len(back)} features after the write")


def write_example(root: Path, event_id: str, out_dir: Path, cfg: dict[str, Any]) -> list[str]:
    """Write one example folder (module docstring). Returns the file names written."""
    source = stack_dir(root, event_id)
    meta = json.loads((source / "meta.json").read_text())
    if meta["Event_ID"] != event_id:
        raise ValueError(f"{source}: meta.json is for {meta['Event_ID']}")
    grid = grid_from_meta(meta)
    fire = fire_record(root, event_id, cfg)

    partial = out_dir.with_name(out_dir.name + ".partial")
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir(parents=True)
    names = copy_stack(source, partial)

    _write_vector(partial / "aoi.geojson", aoi_wgs84(root, event_id, grid, cfg), WGS84, event_id)
    names.append("aoi.geojson")
    if fire["perimeter"] is not None:
        perimeter = reproject_geometry(
            fire["perimeter"], cfg["conventions"]["vector_crs"], grid.crs
        )
        _write_vector(
            partial / "perimeter.gpkg", perimeter, grid.crs, event_id, layer=PERIMETER_LAYER
        )
        names.append("perimeter.gpkg")

    roles = meta.get("roles") or {}
    event = {
        "Event_ID": event_id,
        "Incid_Name": fire.get("Incid_Name"),
        "split": meta.get("split"),
        "ignition": fire["Ig_Date"],
        "BurnBndAc": fire.get("BurnBndAc"),
        "t0": meta.get("t0"),
        "t1": meta.get("t1"),
        "date_src": meta.get("date_src"),
        "tier": meta.get("tier"),
        "flags": meta.get("flags"),
        "epsg": grid.epsg,
        "crs": grid.crs,
        "affine_m": list(meta["affine"]),
        "shape": [grid.height, grid.width],
        "res_m": grid.res_m,
        "role_days": {role: info.get("day") for role, info in sorted(roles.items())},
        "units": "reflectance x 10^4 as int16, nodata -32768; metres in the fire UTM CRS",
    }
    _write_json(partial / "event.json", event)
    tier = str(meta.get("tier"))
    stac_items = {
        "Event_ID": event_id,
        "tier": tier,
        "stac_api": cfg["stac_api"],
        "collections": cfg[tier]["collection"] if tier == "s2l2a" else cfg["hls"]["collections"],
        "roles": {
            role: {"day": info.get("day"), "item_ids": list(info.get("item_ids") or [])}
            for role, info in sorted(roles.items())
        },
    }
    _write_json(partial / "stac_items.json", stac_items)
    names += ["event.json", "stac_items.json"]

    if out_dir.exists():
        shutil.rmtree(out_dir)
    partial.replace(out_dir)
    return names


def toy_ids(root: Path, cfg: dict[str, Any], count: int) -> list[str]:
    """The first `count` fires of the `toy10` list (stage_list)."""
    ids = build_list(root, cfg, [TOY_TOKEN])
    if count > len(ids):
        raise ValueError(f"--toy {count}: the toy list has {len(ids)} fires")
    return ids[:count]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write the example folders of the release.")
    parser.add_argument("--root", default=None, help="data root; default: BURNMAP_DATA")
    parser.add_argument("--config", default="configs/data_v1.yaml")
    parser.add_argument("--fires", default="", help="dev_fires keys, for example pine_gulch")
    parser.add_argument("--toy", type=int, default=0, help="number of toy fires")
    args = parser.parse_args(argv)
    root = data_root(args.root)
    cfg = load_config(args.config).values
    out_root = root / EXAMPLES_DIR

    for name in [n.strip() for n in args.fires.split(",") if n.strip()]:
        if name not in cfg["dev_fires"]:
            parser.error(f"{name} is not a key of dev_fires")
        event_id = str(cfg["dev_fires"][name]["event_id"])
        files = write_example(root, event_id, out_root / name, cfg)
        print(f"{out_root / name}: {event_id}, {len(files)} files")
    if args.toy:
        toy_root = out_root / f"toy{args.toy}"
        for event_id in toy_ids(root, cfg, args.toy):
            files = write_example(root, event_id, toy_root / event_id, cfg)
            print(f"{toy_root / event_id}: {len(files)} files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
