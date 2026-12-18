"""Sentinel-2 platform of the pre and post image of each development fire (gate G6). No torch.

    uv run python -m burnmap.train.platforms --root "$DATA" --runs "$RUNS" [--out <path>] \
        [--cache "$CACHE"]

Writes one table, default `$RUNS/platforms.parquet` (plain parquet, no geometry), with one row
for each development fire and pair and the columns `Event_ID`, `pair`, `platform_pre` and
`platform_post`. The pair names are the names of the OOF tables: "canonical" is
`evaluator.canonical_pair` and "delay" is `evaluator.delay_pair` of configs/train_v1.yaml.
`burnmap.train.gates` joins the table to the OOF tables on (Event_ID, pair) when it exists.
The OOF tables and `heldout.parquet` do not change.

Values. A platform comes from the STAC item IDs of the role in the stack `meta.json`
(`roles.<role>.item_ids`); no other field is used:

- Sentinel-2 L2A: an ID that starts with "S2A_MSIL2A_", "S2B_MSIL2A_" or "S2C_MSIL2A_" gives
  "2A", "2B" or "2C".
- HLS (tier `hls`): an ID that starts with "HLS.L30." or "HLS.S30." gives "HLS.L30" (Landsat
  8 or 9) or "HLS.S30" (Sentinel-2). An HLS item ID does not name the Sentinel-2 satellite, so
  an S30 image never gets "2A", "2B" or "2C".
- A role with items of more than one platform gets the values sorted and joined with "+", for
  example "2A+2B".
- No value (null): the fire has no finished stack (`.complete`), its `meta.json` cannot be
  read or is for another fire, the role is missing (for example a fire without `post_late`),
  the role has no item IDs, or an item ID has another form. Each such fire gives one line in
  the output. The command does not stop for one fire.

Cache check (`--cache <folder>`). The fires were scored from the training cache
(`burnmap.train.cache`), not from the stacks of today. A fire that was staged again after the
cache was built can have other image days or satellites. So, with `--cache`, the stack
`build_utc` of each fire is compared with the build time that the cache index recorded for it
(`sources.stack` of its entry in `index.json`; only the index is read, no array). When they
differ, or the entry has no build time, both platform values of the fire are null and one line
says why. A fire that the cache does not hold keeps its values; these fires are counted in one
summary line. A cache whose index cannot be read stops the command (exit 1). Without
`--cache` the stacks are not compared with a cache, and one line says so.

Fires. The pool fires of the folds table (default `$DATA/splits/folds_v1.parquet`, split in
`folds.pool` of configs/data_v1.yaml), read with a row filter on the split: a hold-out fire
(split `test`, ignition year in `splits.holdout_years`) is never loaded, and its stack is never
read. A pool row with a hold-out ignition year stops the command. No-fire scenes are not
in the folds table, so they are never in this table.

The table is written under a temporary name and then renamed. It is read back, and its columns,
row count, Event_IDs and pairs are checked.
"""

import argparse
import json
import os
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from burnmap.config import data_root, load_config
from burnmap.data.folds import FOLDS_FILE
from burnmap.data.stage import COMPLETE
from burnmap.train import oof
from burnmap.train.cache import Cache

PLATFORMS_FILE = "platforms.parquet"  # $RUNS/platforms.parquet
PRE_COLUMN = "platform_pre"
POST_COLUMN = "platform_post"
COLUMNS = ("Event_ID", "pair", PRE_COLUMN, POST_COLUMN)
PAIR_KEYS = {"canonical": "canonical_pair", "delay": "delay_pair"}  # oof.PAIRS -> evaluator key
META_FILE = "meta.json"
JOIN = "+"  # joins the platforms of a role with items of more than one platform
# Item ID forms. The STAC IDs of sentinel-2-l2a start with the satellite ("S2A_MSIL2A_..."); the
# HLS IDs start with the product ("HLS.S30.T13SBD.2020198T175543.v2.0", see imagery/stac.py).
_S2_ID = re.compile(r"^S2([A-Z])_MSIL2A_")
_HLS_ID = re.compile(r"^HLS\.([LS]30)\.")


def item_platform(item_id: str) -> str | None:
    """The platform of one STAC item ID: "2A", "2B", "2C" (Sentinel-2 L2A), "HLS.L30" or
    "HLS.S30" (HLS). None for any other form."""
    match = _S2_ID.match(str(item_id))
    if match is not None:
        return f"2{match.group(1)}"
    match = _HLS_ID.match(str(item_id))
    if match is not None:
        return f"HLS.{match.group(1)}"
    return None


def role_platform(meta: Mapping[str, Any], role: str) -> tuple[str | None, str | None]:
    """(platform, problem) of one image role of a stack `meta.json`.

    The platform is the sorted platforms of the role's item IDs joined with JOIN, or None; the
    problem says why it is None (no role, no item IDs, an item ID of another form)."""
    entry = (meta.get("roles") or {}).get(role)
    if not isinstance(entry, Mapping):
        return None, f"no role {role}"
    ids = entry.get("item_ids") or []
    if isinstance(ids, str) or not ids:
        return None, f"role {role} has no item IDs"
    found = {item_id: item_platform(item_id) for item_id in ids}
    unknown = sorted(str(i) for i, p in found.items() if p is None)
    if unknown:
        return None, f"role {role}: item IDs of an unknown form {unknown}"
    return JOIN.join(sorted(set(found.values()))), None


def read_meta(stack_dir: Path, event_id: str, split: str) -> tuple[dict | None, str | None]:
    """(meta.json, problem) of one fire stack. A stack without `.complete` is not read (it is
    not finished, or the fire was rejected)."""
    if not (stack_dir / COMPLETE).is_file():
        return None, f"no {COMPLETE} stack in {stack_dir}"
    try:
        meta = json.loads((stack_dir / META_FILE).read_text())
    except (OSError, ValueError) as error:
        return None, f"{META_FILE} cannot be read ({type(error).__name__}: {error})"
    if not isinstance(meta, dict):
        return None, f"{META_FILE} is not a JSON object"
    if str(meta.get("Event_ID")) != event_id or str(meta.get("split")) != split:
        return None, (
            f"{META_FILE} is for {meta.get('Event_ID')!r} in split {meta.get('split')!r}, "
            f"not {event_id!r} in {split!r}"
        )
    return meta, None


def fire_rows(
    meta: Mapping[str, Any] | None, event_id: str, pairs: Mapping[str, Sequence[str]]
) -> tuple[list[dict[str, Any]], list[str]]:
    """The rows of one fire, one for each pair, and the problems of its roles. Without a
    `meta.json` (`meta` None) every platform is None."""
    rows, problems = [], []
    for name, (pre, post) in pairs.items():
        row: dict[str, Any] = {"Event_ID": event_id, "pair": name}
        for column, role in ((PRE_COLUMN, pre), (POST_COLUMN, post)):
            value, problem = (None, None) if meta is None else role_platform(meta, role)
            row[column] = value
            if problem is not None and problem not in problems:
                problems.append(problem)
        rows.append(row)
    return rows, problems


def evaluator_pairs(ev_cfg: Mapping[str, Any]) -> dict[str, tuple[str, str]]:
    """Pair name of the OOF tables -> (pre role, post role), from train_cfg["evaluator"]."""
    out = {}
    for name in oof.PAIRS:
        pre, post = (str(r) for r in ev_cfg[PAIR_KEYS[name]])
        out[name] = (pre, post)
    return out


def cache_build_times(folder: Path) -> dict[str, str | None]:
    """Event_ID -> the stack `build_utc` that the training cache recorded when it cached the
    event (`sources.stack` of the entry in `index.json`, else `source_build_utc`; None when the
    entry has neither). Only the index is read (`cache.Cache`), never an array. Raises
    OSError, ValueError, KeyError, TypeError or AttributeError when the index cannot be read."""
    index = Cache(Path(folder))
    out: dict[str, str | None] = {}
    for event_id, entry in index.events.items():
        if not isinstance(entry, Mapping):
            raise TypeError(f"the cache index entry of {event_id} is not a mapping")
        sources = entry.get("sources") or {}
        if not isinstance(sources, Mapping):
            raise TypeError(f"the cache index entry of {event_id} has no `sources` mapping")
        value = sources.get("stack", entry.get("source_build_utc"))
        out[str(event_id)] = None if value is None else str(value)
    return out


def cache_problem(meta: Mapping[str, Any], recorded: str | None) -> str | None:
    """Why the stack of today is not the stack that the cache was built from, or None."""
    current = meta.get("build_utc")
    if recorded is None:
        return "the training cache records no stack build time for this fire"
    if current is None or str(current) != recorded:
        return (
            f"stack build_utc {current} differs from {recorded} in the training cache (staged "
            "again after the cache was built: the images may not be the scored ones)"
        )
    return None


def build_table(
    root: Path,
    folds: pd.DataFrame,
    pairs: Mapping[str, Sequence[str]],
    pool: Sequence[str],
    holdout_years: Sequence[int],
    cached: Mapping[str, str | None] | None = None,
) -> tuple[pd.DataFrame, list[str], dict[str, Any] | None]:
    """The platforms table of the pool fires of `folds`, one line for each fire with a null
    value, and the cache check.

    `cached` (`cache_build_times`) maps the fires of the training cache to the stack build time
    it recorded. A fire whose stack `build_utc` differs from it gets null platforms; a fire
    with a readable stack that the cache does not hold keeps its values and is listed in
    `not_in_cache`. Without `cached` the check is None. Raises ValueError when `folds` holds a
    fire outside `pool`, a pool fire with a hold-out ignition year, or an Event_ID twice."""
    pool = [str(s) for s in pool]
    outside = sorted(set(folds.loc[~folds["split"].isin(pool), "Event_ID"].astype(str)))
    if outside:
        raise ValueError(f"the folds table holds fires outside the pool {pool}: {outside[:5]}")
    years = {int(y) for y in holdout_years}
    leaked = sorted(set(folds.loc[folds["year"].isin(years), "Event_ID"].astype(str)))
    if leaked:
        raise ValueError(
            f"the folds table holds pool fires with a hold-out ignition year {sorted(years)}: "
            f"{leaked[:5]}"
        )
    if folds["Event_ID"].duplicated().any():
        raise ValueError("the folds table has duplicate Event_IDs")
    rows, lines = [], []
    check = None if cached is None else {"compared": 0, "differ": 0, "not_in_cache": []}
    for record in folds.sort_values("Event_ID", kind="stable").to_dict("records"):
        event_id, split = str(record["Event_ID"]), str(record["split"])
        meta, problem = read_meta(Path(root) / "stacks" / split / event_id, event_id, split)
        if meta is not None and cached is not None:
            if event_id not in cached:
                check["not_in_cache"].append(event_id)
            else:
                check["compared"] += 1
                problem = cache_problem(meta, cached[event_id])
                if problem is not None:
                    meta = None  # both platform values of the fire are null
                    check["differ"] += 1
        fire, problems = fire_rows(meta, event_id, pairs)
        rows += fire
        if problem is not None:
            problems.insert(0, problem)
        if problems:
            lines.append(f"{event_id}: null platform: " + "; ".join(problems))
    table = pd.DataFrame(rows, columns=list(COLUMNS))
    order = {name: i for i, name in enumerate(pairs)}
    table = table.sort_values(
        ["pair", "Event_ID"], key=lambda s: s.map(order) if s.name == "pair" else s, kind="stable"
    ).reset_index(drop=True)
    return table, lines, check


def write_table(table: pd.DataFrame, path: Path) -> Path:
    """Write the table (every column a string, null where there is no value) under a temporary
    name, rename it to `path`, read it back and check columns, row count, Event_IDs and pairs."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    schema = pa.schema([(name, pa.string()) for name in COLUMNS])
    arrays = [
        pa.array([None if pd.isna(v) else str(v) for v in table[name]], type=pa.string())
        for name in COLUMNS
    ]
    tmp = path.with_name(path.name + ".tmp")
    pq.write_table(pa.Table.from_arrays(arrays, schema=schema), tmp)
    os.replace(tmp, path)
    back = pd.read_parquet(path)
    if list(back.columns) != list(COLUMNS) or len(back) != len(table):
        raise RuntimeError(f"{path}: read-back columns or row count differ")
    for name in ("Event_ID", "pair"):
        if back[name].astype(str).tolist() != table[name].astype(str).tolist():
            raise RuntimeError(f"{path}: read-back {name} values differ")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Sentinel-2 platform of the pre and post image of each development fire."
    )
    parser.add_argument("--root", default=None, help="data root; default: BURNMAP_DATA")
    parser.add_argument("--runs", required=True, help="runs folder")
    parser.add_argument("--out", default=None, help=f"default: RUNS/{PLATFORMS_FILE}")
    parser.add_argument("--folds", default=None, help=f"default: ROOT/splits/{FOLDS_FILE}")
    parser.add_argument("--config", default="configs/data_v1.yaml")
    parser.add_argument("--train-config", default="configs/train_v1.yaml")
    parser.add_argument(
        "--cache",
        default=None,
        help="training cache folder: compare each stack build time with its index (no default)",
    )
    args = parser.parse_args(argv)

    data_cfg = load_config(args.config).values
    train_cfg = load_config(args.train_config).values
    fold_cfg, split_cfg = data_cfg["folds"], data_cfg["splits"]
    pool = [str(s) for s in fold_cfg["pool"]]
    if str(split_cfg["holdout_split"]) in pool:
        print(f"FAILED: the hold-out split {split_cfg['holdout_split']!r} is in folds.pool {pool}")
        return 1
    root = data_root(args.root)
    folds_path = Path(args.folds) if args.folds else root / "splits" / FOLDS_FILE
    if not folds_path.is_file():
        print(f"FAILED: no folds table {folds_path}")
        return 1
    cached = None
    if args.cache is not None:
        try:
            cached = cache_build_times(Path(args.cache))
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            print(f"FAILED: the training cache index in {args.cache} cannot be read: {error}")
            return 1
    try:
        folds = oof.read_folds(folds_path, pool)
        table, lines, check = build_table(
            root,
            folds,
            evaluator_pairs(train_cfg["evaluator"]),
            pool,
            split_cfg["holdout_years"],
            cached,
        )
    except ValueError as error:
        print(f"FAILED: {error}")
        return 1
    for line in lines:
        print(line)
    if check is None:
        print(
            "note: the stacks were not compared with a training cache (no --cache): a fire "
            "staged again after the cache was built may name images that were not scored"
        )
    else:
        print(
            f"cache {args.cache}: {check['compared']} fires compared, {check['differ']} with "
            f"another stack build time (null), {len(check['not_in_cache'])} fires not in the "
            "cache (values kept)"
        )
    out = Path(args.out) if args.out else Path(args.runs) / PLATFORMS_FILE
    write_table(table, out)
    fires = table["Event_ID"].nunique()
    for name in table["pair"].unique():
        rows = table[table["pair"] == name]
        for column in (PRE_COLUMN, POST_COLUMN):
            counts = rows[column].fillna("none").value_counts().sort_index()
            text = ", ".join(f"{key} {int(n)}" for key, n in counts.items())
            print(f"{name} {column}: {text}")
    print(f"{fires} fires, {len(lines)} with a null platform; wrote {out} ({len(table)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
