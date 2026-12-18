"""Merge the staging records into the release tables.

    uv run python -m burnmap.data.merge_qa --root "$DATA" --config configs/data_v1.yaml

Reads every `stacks/<split>/<Event_ID>/meta.json` whose folder has `.complete` and every
`qa/rejections/<Event_ID>.json`, and writes two tables. It writes only under `qa/`.

- `qa/manifest_v1.parquet`: GeoParquet, one row per staged fire. Geometry = the fire perimeter
  in `conventions.vector_crs` (EPSG:5070, metres): the `splits/splits_v1.parquet` geometry for a
  sampled fire, the MTBS perimeter for Pine Gulch and the AOI polygon for First Point
  (`pool.dev_fire_geometries`).
- `qa/rejections_v1.csv`: no geometry, one row per rejected fire, the fields of the rejection
  JSON. The first columns are `Event_ID, split, stratum, code, step, tiers_tried, detail,
  git_commit`; the other fields follow in name order.

Columns of the manifest are the keys of `meta.json`, values as staged:

- `roles` becomes one group of columns per role, `<role>_<field>`, for example `pre_near_day`,
  `pre_near_item_ids`, `pre_near_valid_core`. The column `<role>_day` exists for every role of
  `roles` in the config; it is empty when the fire has no image for that role.
- `label` becomes `label_<field>`, for example `label_burned_px`; empty for First Point.
- A list becomes text joined by ';', for example `flags` = "F03;F05", `pre_near_item_ids` =
  "<item 1>;<item 2>", `affine` = "30.0;0.0;x0;0.0;-30.0;y1" (metres, fire UTM CRS).
- Any other mapping becomes JSON text with sorted keys, for example `tiers_tried` =
  '{"hls": "R05", "s2l2a": "R05"}'. The rejection table follows the same two rules.
- A key that an older `meta.json` does not hold (for example `tiers_tried` or `design` in a
  stack written by an earlier version of the stager) is empty in that row. No value is filled in
  from another table.

Rows are sorted by `Event_ID`. No cell may hold "http", "://" or "sig=".

Errors. Nothing is written and the command exits 1 when any of these is found:

- A conflict: a fire with a `.complete` stack and a rejection file, or with `.complete` in two
  split folders. A conflict is never resolved automatically, because the rejection file has no
  build time and file times change when data is copied. The stager removes the other record
  each time it writes one, so a conflict comes from an interrupted task or a copy. Fix: stage
  the fire again with `--force` (this removes the other record), or move the stale stack folder
  out of `stacks/`, then run merge_qa again.
- A record whose `Event_ID` or `split` disagrees with its folder, its file name or
  `splits_v1.parquet` (`dev` for the development fires), or whose fire is neither sampled nor
  a development fire.
- A `.complete` folder without `meta.json`, a file that is not valid JSON, or a forbidden cell.

A folder without `.complete` (a task that did not finish) is listed and left out. R06 rows are
merged and listed; `verify --stage stacks --all` fails on them.
"""

import argparse
import io
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd
import pyogrio

from burnmap.config import data_root, load_config
from burnmap.data import pool as pool_module
from burnmap.data.folds import same_epsg
from burnmap.data.stage import COMPLETE

QA_DIR = "qa"
MANIFEST_FILE = "manifest_v1.parquet"
REJECTIONS_FILE = "rejections_v1.csv"
REJECTIONS_DIR = "rejections"  # qa/rejections/<Event_ID>.json, written by stage.write_rejection
SPLITS_PATH = Path("splits") / "splits_v1.parquet"
DEV_SPLIT = "dev"  # stage.py stages both development fires under stacks/dev/
GRID_CODE = "R06"  # wrong affine or CRS: stops the whole array
FORBIDDEN = ("http", "://", "sig=")
REJECTION_COLUMNS = [
    "Event_ID",
    "split",
    "stratum",
    "code",
    "step",
    "tiers_tried",
    "detail",
    "git_commit",
]


@dataclass
class Merged:
    """The two release tables and what was found on the way. Nothing is written."""

    manifest: gpd.GeoDataFrame
    rejections: pd.DataFrame
    problems: list[str] = field(default_factory=list)  # each one stops the merge
    incomplete: list[str] = field(default_factory=list)  # stack folders without .complete


def _visible(path: Path) -> bool:
    """False for hidden names, among them the `._*` files macOS writes on external volumes."""
    return not path.name.startswith(".")


def cell(value: Any) -> Any:
    """One table cell: a list as ';'-joined text, a mapping as JSON text, else the value."""
    if isinstance(value, list | tuple):
        return ";".join(str(v) for v in value)
    if isinstance(value, dict):
        return json.dumps(value, sort_keys=True)
    return value


def flatten_meta(meta: dict[str, Any], roles: list[str]) -> dict[str, Any]:
    """One manifest row from `meta.json` (rules in the module docstring)."""
    row: dict[str, Any] = {k: cell(v) for k, v in meta.items() if k not in ("roles", "label")}
    nested: dict[str, Any] = {}
    for name, value in (meta.get("label") or {}).items():
        nested[f"label_{name}"] = cell(value)
    meta_roles = meta.get("roles") or {}
    for role in roles:
        nested[f"{role}_day"] = None
    for role in [*roles, *sorted(set(meta_roles) - set(roles))]:
        for name, value in (meta_roles.get(role) or {}).items():
            nested[f"{role}_{name}"] = cell(value)
    clash = sorted(set(row) & set(nested))
    if clash:
        raise ValueError(f"meta.json keys clash with flattened column names: {clash}")
    return row | nested


def _column(values: list[Any]) -> pd.Series:
    """A column with one dtype: nullable bool, int or float, text, or all empty."""
    kinds = {type(v) for v in values if v is not None and not _is_na(v)}
    clean = [None if v is None or _is_na(v) else v for v in values]
    if not kinds:
        return pd.Series(clean, dtype=object)
    if kinds == {bool}:
        return pd.Series(clean, dtype="boolean")
    if kinds == {int}:
        return pd.Series(clean, dtype="Int64")
    if kinds <= {int, float}:
        return pd.Series(clean, dtype="Float64")
    if kinds == {str}:
        return pd.Series(clean, dtype=object)
    return pd.Series([None if v is None else str(v) for v in clean], dtype=object)


def _is_na(value: Any) -> bool:
    return isinstance(value, float) and value != value


def _table(rows: list[dict[str, Any]], columns: list[str]) -> pd.DataFrame:
    return pd.DataFrame({c: _column([row.get(c) for row in rows]) for c in columns})


def _manifest_columns(rows: list[dict[str, Any]], roles: list[str], level2: str) -> list[str]:
    """Leading columns, other top-level keys, `label_*`, then the role columns in role order.

    `roles` holds the config roles first, then any other role found in a `meta.json`.
    """
    names = {name for row in rows for name in row} | {"Event_ID", "split"}
    lead = [c for c in ("Event_ID", "split", level2, "tier", "tiers_tried") if c in names]
    role_cols = [n for r in roles for n in sorted(names) if n.startswith(f"{r}_")]
    label_cols = sorted(n for n in names if n.startswith("label_"))
    rest = sorted(names - set(lead) - set(role_cols) - set(label_cols))
    return lead + rest + label_cols + role_cols


def _forbidden_cells(frame: pd.DataFrame, what: str) -> list[str]:
    found = []
    for column in frame.columns:
        if column == "geometry":
            continue
        for event_id, value in zip(frame["Event_ID"], frame[column], strict=True):
            if isinstance(value, str) and any(bad in value for bad in FORBIDDEN):
                found.append(f"{event_id}: {what} column {column} holds a URL or a signature")
    return found


def read_stacks(root: Path) -> tuple[dict[str, list[tuple[Path, dict]]], list[str], list[str]]:
    """meta.json of every `.complete` stack folder, by Event_ID.

    Returns (records, problems, incomplete folders). A fire with `.complete` in two split
    folders has two records.
    """
    records: dict[str, list[tuple[Path, dict]]] = {}
    problems: list[str] = []
    incomplete: list[str] = []
    stacks = root / "stacks"
    if not stacks.is_dir():
        return records, problems, incomplete
    for split_dir in sorted(p for p in stacks.iterdir() if p.is_dir() and _visible(p)):
        for fire_dir in sorted(p for p in split_dir.iterdir() if p.is_dir() and _visible(p)):
            where = f"stacks/{split_dir.name}/{fire_dir.name}"
            if not (fire_dir / COMPLETE).is_file():
                incomplete.append(where)
                continue
            try:
                meta = json.loads((fire_dir / "meta.json").read_text())
            except FileNotFoundError:
                problems.append(f"{where}: .complete without meta.json")
                continue
            except json.JSONDecodeError as error:
                problems.append(f"{where}/meta.json is not valid JSON: {error}")
                continue
            if meta.get("Event_ID") != fire_dir.name or meta.get("split") != split_dir.name:
                problems.append(
                    f"{where}: meta.json says Event_ID {meta.get('Event_ID')!r}, "
                    f"split {meta.get('split')!r}"
                )
                continue
            records.setdefault(fire_dir.name, []).append((fire_dir, meta))
    return records, problems, incomplete


def read_rejections(root: Path) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Every `qa/rejections/<Event_ID>.json`, by Event_ID."""
    rows: dict[str, dict[str, Any]] = {}
    problems: list[str] = []
    folder = root / QA_DIR / REJECTIONS_DIR
    if not folder.is_dir():
        return rows, problems
    for path in sorted(p for p in folder.glob("*.json") if _visible(p)):
        try:
            row = json.loads(path.read_text())
        except json.JSONDecodeError as error:
            problems.append(f"{path.name} is not valid JSON: {error}")
            continue
        if row.get("Event_ID") != path.stem:
            problems.append(f"{path.name}: Event_ID is {row.get('Event_ID')!r}")
            continue
        rows[path.stem] = row
    return rows, problems


def rejection_table(rejected: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """The rows of `qa/rejections_v1.csv` from the rejection records, sorted by Event_ID."""
    rows = [{k: cell(v) for k, v in rejected[e].items()} for e in sorted(rejected)]
    names = {name for row in rows for name in row}
    return _table(rows, REJECTION_COLUMNS + sorted(names - set(REJECTION_COLUMNS)))


def read_rejections_csv(path: Path | io.StringIO) -> pd.DataFrame:
    """`qa/rejections_v1.csv` as text cells; an empty cell is NA."""
    return pd.read_csv(path, dtype=str)


def as_written(rejections: pd.DataFrame) -> pd.DataFrame:
    """`rejections` as `read_rejections_csv` reads it back after `write_outputs`."""
    text = io.StringIO()
    rejections.to_csv(text, index=False)
    text.seek(0)
    return read_rejections_csv(text)


def dev_perimeters(root: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    """Event_ID -> geometry of the development fires in `conventions.vector_crs` (EPSG:5070)."""
    crs = cfg["conventions"]["vector_crs"]
    pine_id = cfg["dev_fires"]["pine_gulch"]["event_id"]
    mtbs = pyogrio.read_dataframe(
        root / cfg["sources"]["mtbs_5070"], where=f"Event_ID = '{pine_id}'"
    )
    if not same_epsg(mtbs.crs, crs):
        raise ValueError(f"{cfg['sources']['mtbs_5070']} is in {mtbs.crs}, not {crs}")
    geoms = pool_module.dev_fire_geometries(root, mtbs, cfg)
    return {cfg["dev_fires"][key]["event_id"]: geom for key, geom in geoms.items()}


def merge(root: Path, cfg: dict[str, Any]) -> Merged:
    """Build both tables in memory and list every problem. Writes nothing."""
    crs = cfg["conventions"]["vector_crs"]
    level2 = cfg["strata"]["level2"]
    roles = list(cfg["roles"])
    dev_ids = {fire["event_id"] for fire in cfg["dev_fires"].values()}

    splits = gpd.read_parquet(root / SPLITS_PATH, columns=["Event_ID", "split", "geometry"])
    if not same_epsg(splits.crs, crs):
        raise ValueError(f"{SPLITS_PATH} is in {splits.crs}, not {crs}")
    if not splits["Event_ID"].is_unique:
        raise ValueError(f"{SPLITS_PATH}: Event_ID is not unique")
    want_split = dict(zip(splits["Event_ID"], splits["split"], strict=True))
    want_split |= dict.fromkeys(dev_ids, DEV_SPLIT)

    stacks, problems, incomplete = read_stacks(root)
    rejected, more = read_rejections(root)
    problems += more

    for event_id in sorted(set(stacks) & set(rejected)):
        folders = ", ".join(f"stacks/{p.parent.name}/{event_id}" for p, _ in stacks[event_id])
        problems.append(
            f"{event_id}: conflict, {folders} has .complete and "
            f"{QA_DIR}/{REJECTIONS_DIR}/{event_id}.json exists"
        )
    for event_id, found in sorted(stacks.items()):
        if len(found) > 1:
            folders = ", ".join(f"stacks/{p.parent.name}/{event_id}" for p, _ in found)
            problems.append(f"{event_id}: conflict, .complete in {len(found)} folders: {folders}")

    records = {e: found[0][1] for e, found in stacks.items()} | rejected
    for event_id, record in sorted(records.items()):
        kind = "rejection" if event_id in rejected else "meta.json"
        if event_id not in want_split:
            problems.append(f"{event_id}: {kind} of a fire that is not sampled and not a dev fire")
        elif record.get("split") != want_split[event_id]:
            problems.append(
                f"{event_id}: {kind} split is {record.get('split')!r}, "
                f"{SPLITS_PATH} says {want_split[event_id]!r}"
            )

    accepted = sorted(set(stacks) - set(rejected))
    metas = [stacks[e][0][1] for e in accepted]
    rows = [flatten_meta(meta, roles) for meta in metas]
    found_roles = {role for meta in metas for role in meta.get("roles") or {}}
    all_roles = roles + sorted(found_roles - set(roles))
    table = _table(rows, _manifest_columns(rows, all_roles, level2))
    geom_of = dict(zip(splits["Event_ID"], splits.geometry, strict=True))
    if dev_ids & set(accepted):
        geom_of |= dev_perimeters(root, cfg)
    geometry = gpd.GeoSeries([geom_of.get(e) for e in accepted], crs=crs)
    manifest = gpd.GeoDataFrame(table, geometry=geometry, crs=crs)

    rejections = rejection_table(rejected)

    problems += _forbidden_cells(manifest, "manifest")
    problems += _forbidden_cells(rejections, "rejections")
    return Merged(manifest, rejections, problems, incomplete)


def write_outputs(root: Path, merged: Merged, cfg: dict[str, Any]) -> tuple[Path, Path]:
    """Write both tables under `qa/`, read them back and check CRS, row count and Event_ID."""
    crs = cfg["conventions"]["vector_crs"]
    qa = root / QA_DIR
    qa.mkdir(parents=True, exist_ok=True)
    manifest_path, rejections_path = qa / MANIFEST_FILE, qa / REJECTIONS_FILE

    partial = qa / f"{MANIFEST_FILE}.partial"
    merged.manifest.to_parquet(partial, index=False)
    os.replace(partial, manifest_path)
    partial = qa / f"{REJECTIONS_FILE}.partial"
    merged.rejections.to_csv(partial, index=False)
    os.replace(partial, rejections_path)

    back = gpd.read_parquet(manifest_path)
    assert same_epsg(back.crs, crs), f"{manifest_path} is in {back.crs}, not {crs}"
    assert len(back) == len(merged.manifest), f"{manifest_path}: wrong row count"
    assert back["Event_ID"].is_unique, f"{manifest_path}: Event_ID is not unique"
    assert list(back["Event_ID"]) == list(merged.manifest["Event_ID"]), manifest_path
    assert not (back.geometry.isna() | back.geometry.is_empty).any(), (
        f"{manifest_path}: a fire has no perimeter"
    )
    table = read_rejections_csv(rejections_path)
    assert len(table) == len(merged.rejections), f"{rejections_path}: wrong row count"
    assert table["Event_ID"].is_unique, f"{rejections_path}: Event_ID is not unique"
    assert list(table.columns) == list(merged.rejections.columns), rejections_path
    assert not set(back["Event_ID"]) & set(table["Event_ID"]), "a fire is in both tables"
    return manifest_path, rejections_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build qa/manifest_v1.parquet and rejections.")
    parser.add_argument("--root", default=None, help="data root; default: BURNMAP_DATA")
    parser.add_argument("--config", default="configs/data_v1.yaml")
    args = parser.parse_args(argv)
    root = data_root(args.root)
    cfg = load_config(args.config).values
    merged = merge(root, cfg)

    if merged.incomplete:
        shown = ", ".join(merged.incomplete[:5])
        print(f"left out {len(merged.incomplete)} stack folders without {COMPLETE}: {shown}")
    if merged.problems:
        for message in merged.problems:
            print(f"FAILED: {message}")
        print(f"merge_qa: {len(merged.problems)} problems; {QA_DIR}/ tables not written")
        return 1

    manifest_path, rejections_path = write_outputs(root, merged, cfg)
    codes = merged.rejections["code"].dropna().value_counts().sort_index().to_dict()
    by_code = ", ".join(f"{code} {count}" for code, count in codes.items()) or "none"
    print(f"{manifest_path}: {len(merged.manifest)} staged fires")
    print(f"{rejections_path}: {len(merged.rejections)} rejected fires ({by_code})")
    if GRID_CODE in codes:
        print(f"WARNING: {codes[GRID_CODE]} {GRID_CODE} rows; verify --stage stacks --all fails")
    return 0


if __name__ == "__main__":
    sys.exit(main())
