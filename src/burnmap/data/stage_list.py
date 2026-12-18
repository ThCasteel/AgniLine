"""Ordered list of fires to stage.

    uv run python -m burnmap.data.stage_list --root "$DATA" --order dev,toy10 > smoke_v1.txt

The command prints one `Event_ID` per line. Order tokens:

- `dev`: the two development fires (Pine Gulch, First Point);
- `toy10`: ten training fires, one from each of the ten largest Level II strata, the fire with
  the smallest AOI (fewest grid pixels) in the stratum;
- `train`, `test`: the fires of that split; `train:400` takes the first 400. `train` is every
  development fire and `test` is every fire of the hold-out year; `val` and `cal` are accepted
  and are empty;
- `rest`: every sampled fire that is not listed yet.

Within a token the fires are sorted by `Event_ID`. A fire is listed once.
"""

import argparse
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from burnmap.config import data_root, load_config


def toy_fires(splits: pd.DataFrame, pool_counts: pd.Series, grids: pd.DataFrame, cfg: dict) -> list:
    """One training fire per largest stratum: the smallest AOI, ties by `Event_ID`."""
    field = cfg["strata"]["level2"]
    pixels = (grids["height"] * grids["width"]).rename("pixels")
    train = splits[splits["split"] == "train"].join(pixels, on="Event_ID")
    largest = pool_counts.sort_values(ascending=False, kind="stable").index
    picked = []
    for stratum in largest:
        rows = train[train[field] == stratum].sort_values(["pixels", "Event_ID"])
        if len(rows):
            picked.append(rows["Event_ID"].iloc[0])
        if len(picked) == int(cfg["smoke_list"]["toy_strata"]):
            break
    return picked


def build_list(root: Path, cfg: dict[str, Any], order: list[str]) -> list[str]:
    field = cfg["strata"]["level2"]
    splits = pd.read_parquet(
        root / "splits" / "splits_v1.parquet",
        columns=["Event_ID", "split", "reserve", field, "N_h", "design"],
    )
    grids = pd.read_parquet(root / "grids" / "grids_v1.parquet").set_index("Event_ID")
    # N_h of the drawn sample; a census row carries the census count of its stratum.
    drawn = splits[splits["design"] == "sample"]
    pool_counts = drawn.drop_duplicates(field).set_index(field)["N_h"].sort_index()
    out: list[str] = []

    def add(ids: list[str]) -> None:
        out.extend(i for i in ids if i not in out)

    for token in order:
        name, _, limit = token.partition(":")
        if name == "dev":
            dev = cfg["dev_fires"]
            add([dev["pine_gulch"]["event_id"], dev["first_point"]["event_id"]])
        elif name == "toy10":
            add(toy_fires(splits, pool_counts, grids, cfg))
        elif name == "rest":
            add(sorted(splits["Event_ID"]))
        elif name in ("train", "val", "cal", "test"):
            ids = sorted(splits.loc[splits["split"] == name, "Event_ID"])
            add(ids[: int(limit)] if limit else ids)
        else:
            raise SystemExit(f"unknown order token {token!r}")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Print the ordered list of fires to stage.")
    parser.add_argument("--root", default=None, help="data root; default: BURNMAP_DATA")
    parser.add_argument("--config", default="configs/data_v1.yaml")
    parser.add_argument("--order", required=True, help="for example dev,toy10")
    args = parser.parse_args(argv)
    root = data_root(args.root)
    cfg = load_config(args.config).values
    for event_id in build_list(root, cfg, [t.strip() for t in args.order.split(",")]):
        print(event_id)
    return 0


if __name__ == "__main__":
    sys.exit(main())
