"""Label review list of the worst out-of-fold fires (report only in v1). No torch.

    uv run python -m burnmap.train.label_review --root "$DATA" --runs "$RUNS" \
        [--out "$DATA/qa/label_review_v1.csv"] [--no-quicklooks] [--overwrite]

Rule. The arm is the better arm of R1 and R2, chosen as `gates parent` chooses it
(`gates.strict_parent`): both arms must have all k folds finished and a complete OOF table
that is not older than its fold results; the arm with the higher OOF mean per-fire IoU wins and
a tie keeps R1. There is no win by default and no option to name the arm. Without a comparison
the command exits 1 and says why. Only the canonical pair (`evaluator.canonical_pair`) is
used. n is the number of fires with a finite OOF IoU in that arm's OOF table. The list holds
the ceil(f x n) fires with the lowest IoU, where f is `review.label_bottom_frac` of
configs/train_v1.yaml (computed exactly from the decimal text of f). A tie in IoU goes by
Event_ID in ascending order.

Output. A CSV file (default `$DATA/qa/label_review_v1.csv`) with exactly the columns
`Event_ID`, `fold`, `oof_iou`, `finding`, `proposed_action`, one row for each listed fire in
the order of the rule. `finding` and `proposed_action` are empty: a person fills them after the
fire is inspected against its post-fire image and its MTBS perimeter. No fire is excluded from
the v1 runs. The CSV is written under a temporary name and renamed, then read back and checked.

An existing CSV is kept: the command prints what it holds and exits 0, because a person may
have written findings. `--overwrite` replaces it only when every `finding` and
`proposed_action` cell is empty (or holds only spaces); a file with findings, or a file that
cannot be read, is never replaced (exit 1).

Quicklooks (unless `--no-quicklooks`): `<out without .csv>/<Event_ID>.png`, default
`$DATA/qa/label_review_v1/<Event_ID>.png`, drawn by `stage.write_quicklook`, the function that
draws the quicklook of every stack: the pre-fire and the post-fire image of the canonical pair
in the false colour of `quicklook.rgb` with one shared `quicklook.stretch_percent` stretch, and
the outline of the burned class of `label.tif` (the MTBS label) on both. The rasters are read
from the fire stack with rasterio in the pixel space of the fire grid (fire UTM CRS,
EPSG:326zz, metres): there is no resampling and no reprojection. Each raster must be on the
grid of the stack's `meta.json`. Nodata (-32768, `conventions.reflectance.nodata`) becomes NaN
and never enters the stretch. The PNG files are written in a temporary folder that then
replaces the old folder. A fire whose quicklook cannot be drawn gives one line; the others are
still drawn and the exit status stays 0.

Fires. Only development fires: the OOF table holds no hold-out fire (`gates.load_arms` stops on
a hold-out ignition year), every listed fire must be a pool fire of the folds table (default
`$DATA/splits/folds_v1.parquet`, read with a row filter on `folds.pool`) with the same fold,
and its stack is read from `stacks/<split>/<Event_ID>/` with the split of the folds table. A
fire of split `test` and a no-fire scene (`neg_dev`, `neg_test`) are never read. Calibration
and test fires are never reviewed this way.
"""

import argparse
import datetime as dt
import math
import os
import shutil
import sys
from collections.abc import Mapping, Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from burnmap.config import data_root, load_config
from burnmap.data.examples import grid_from_meta
from burnmap.data.folds import FOLDS_FILE
from burnmap.data.stage import write_quicklook
from burnmap.imagery import cog
from burnmap.imagery.radiometry import valid_mask
from burnmap.imagery.types import DayImage
from burnmap.train import gates, oof, platforms

REVIEW_CSV = Path("qa") / "label_review_v1.csv"  # under the data root
COLUMNS = ("Event_ID", "fold", "oof_iou", "finding", "proposed_action")
FILLED_COLUMNS = ("finding", "proposed_action")  # written by a person, empty here
PAIR = "canonical"


def review_count(n: int, frac: Any) -> int:
    """ceil(frac x n), exact for the decimal text of `frac` (0.05 x 900 is 45, not 46)."""
    share = Fraction(str(frac))
    if not 0 < share <= 1:
        raise ValueError(f"review.label_bottom_frac must be in (0, 1], got {frac!r}")
    return math.ceil(share * int(n))


def review_list(table: pd.DataFrame, frac: Any) -> tuple[pd.DataFrame, int]:
    """(listed fires, n): the ceil(frac x n) canonical rows of an OOF table with the lowest
    IoU, a tie by Event_ID; n counts the fires with a finite IoU. Columns of COLUMNS, with
    `finding` and `proposed_action` empty."""
    rows = table.loc[table["pair"] == PAIR, ["Event_ID", "fold", "iou"]]
    iou = rows["iou"].to_numpy(dtype=np.float64, na_value=np.nan)
    scored = rows[np.isfinite(iou)]
    if scored["Event_ID"].duplicated().any():
        raise ValueError("the OOF table has more than one canonical row for a fire")
    count = review_count(len(scored), frac)
    ordered = scored.sort_values(["iou", "Event_ID"], kind="stable").head(count)
    out = pd.DataFrame(
        {
            "Event_ID": ordered["Event_ID"].astype(str).to_numpy(),
            "fold": ordered["fold"].astype(int).to_numpy(),
            "oof_iou": ordered["iou"].astype(float).to_numpy(),
        }
    )
    for column in FILLED_COLUMNS:
        out[column] = ""
    return out[list(COLUMNS)], len(scored)


def check_listed(listed: pd.DataFrame, folds: pd.DataFrame, holdout_years: Sequence[int]) -> None:
    """Every listed fire is a pool fire of the folds table (`folds` is read with the pool
    filter), with the same fold and no hold-out ignition year. Raises ValueError."""
    lookup = folds.assign(Event_ID=folds["Event_ID"].astype(str)).set_index("Event_ID")
    absent = [e for e in listed["Event_ID"] if e not in lookup.index]
    if absent:
        raise ValueError(f"listed fires that are not pool fires of the folds table: {absent[:5]}")
    ref = lookup.loc[listed["Event_ID"]]
    wrong = sorted(listed.loc[ref["fold"].to_numpy() != listed["fold"].to_numpy(), "Event_ID"])
    if wrong:
        raise ValueError(f"listed fires with a fold other than in the folds table: {wrong[:5]}")
    years = {int(y) for y in holdout_years}
    leaked = sorted(ref.index[ref["year"].isin(years)])
    if leaked:
        raise ValueError(f"listed fires with a hold-out ignition year: {leaked[:5]}")


def read_review(path: Path) -> tuple[pd.DataFrame | None, str]:
    """(table, text) of an existing review CSV; every cell is read as text."""
    try:
        table = pd.read_csv(path, dtype=str, keep_default_na=False)
    except (OSError, ValueError) as error:
        return None, f"cannot be read ({type(error).__name__}: {error})"
    missing = [c for c in FILLED_COLUMNS if c not in table.columns]
    if missing:
        return table, f"{len(table)} rows; no column {missing}"
    filled = int(filled_rows(table).sum())
    return table, f"{len(table)} rows, {filled} with a finding or a proposed action"


def filled_rows(table: pd.DataFrame) -> pd.Series:
    """True for a row with text (not only spaces) in `finding` or `proposed_action`."""
    mask = pd.Series(False, index=table.index)
    for column in FILLED_COLUMNS:
        mask |= table[column].astype(str).str.strip() != ""
    return mask


def write_review(table: pd.DataFrame, path: Path) -> Path:
    """Write the CSV under a temporary name, rename it, read it back and check the columns,
    the row count, the Event_IDs, the folds and the IoU values."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    table[list(COLUMNS)].to_csv(tmp, index=False, lineterminator="\n")
    os.replace(tmp, path)
    back = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(back.columns) != list(COLUMNS) or len(back) != len(table):
        raise RuntimeError(f"{path}: read-back columns or row count differ")
    if back["Event_ID"].tolist() != table["Event_ID"].tolist():
        raise RuntimeError(f"{path}: read-back Event_IDs differ")
    if [int(v) for v in back["fold"]] != [int(v) for v in table["fold"]]:
        raise RuntimeError(f"{path}: read-back folds differ")
    if [float(v) for v in back["oof_iou"]] != [float(v) for v in table["oof_iou"]]:
        raise RuntimeError(f"{path}: read-back IoU values differ")
    if filled_rows(back).any():
        raise RuntimeError(f"{path}: read-back finding or proposed_action is not empty")
    return path


def draw_quicklook(
    stack_dir: Path,
    event_id: str,
    split: str,
    pair: Sequence[str],
    data_cfg: Mapping[str, Any],
    path: Path,
) -> None:
    """One label-review PNG: `stage.write_quicklook` of the two roles of `pair` with the
    outline of the burned class of `label.tif`. Every raster is read as stored, in the pixel
    space of the fire grid (fire UTM CRS from meta.json, metres), and must be on that grid; the
    reflectance rasters must have the stored type, nodata and band count of the config.
    Raises ValueError on a problem."""
    meta, problem = platforms.read_meta(Path(stack_dir), event_id, split)
    if problem is not None:
        raise ValueError(problem)
    grid = grid_from_meta(meta)
    refl = data_cfg["conventions"]["reflectance"]
    images = {}
    for role in pair:
        stored, role_grid, nodata, _ = cog.read_raster(Path(stack_dir) / f"{role}.tif")
        if role_grid != grid:
            raise ValueError(f"{role}.tif is not on the grid of meta.json")
        if stored.dtype != np.dtype(refl["dtype"]) or nodata != int(refl["nodata"]):
            raise ValueError(f"{role}.tif is {stored.dtype} with nodata {nodata}, not {refl}")
        if stored.shape[0] != len(data_cfg["bands"]):
            raise ValueError(
                f"{role}.tif has {stored.shape[0]} bands, not {len(data_cfg['bands'])}"
            )
        day = dt.date.fromisoformat(str(meta["roles"][role]["day"]))
        # write_quicklook reads only `stored` and `day`; the QA layer is not needed here.
        images[role] = DayImage(
            stored=stored,
            qa=np.zeros(grid.shape, dtype=np.uint8),
            valid=valid_mask(stored, refl),
            day=day,
            tier=str(meta.get("tier")),
        )
    label, label_grid, _, _ = cog.read_raster(Path(stack_dir) / "label.tif")
    if label_grid != grid or label.shape[0] != 1:
        raise ValueError("label.tif is not one band on the grid of meta.json")
    write_quicklook(Path(path), images, tuple(pair), label[0], data_cfg)


def draw_quicklooks(
    root: Path,
    listed: pd.DataFrame,
    folds: pd.DataFrame,
    pair: Sequence[str],
    data_cfg: Mapping[str, Any],
    folder: Path,
    holdout_split: str,
) -> tuple[list[str], list[str]]:
    """Draw the PNG of every listed fire in a temporary folder that then replaces `folder`.
    Returns (Event_IDs drawn, one line for each fire that could not be drawn)."""
    split_of = dict(zip(folds["Event_ID"].astype(str), folds["split"].astype(str), strict=True))
    folder = Path(folder)
    tmp = folder.with_name(folder.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    drawn, lines = [], []
    for event_id in listed["Event_ID"]:
        split = split_of[event_id]
        if split == holdout_split:  # check_listed already refuses this; never read a test fire
            raise ValueError(f"{event_id} is in the hold-out split {holdout_split!r}")
        stack_dir = Path(root) / "stacks" / split / event_id
        try:
            draw_quicklook(stack_dir, event_id, split, pair, data_cfg, tmp / f"{event_id}.png")
        except (OSError, ValueError, KeyError) as error:
            lines.append(f"{event_id}: no quicklook ({type(error).__name__}: {error})")
            continue
        drawn.append(event_id)
    if folder.exists():
        shutil.rmtree(folder)
    os.replace(tmp, folder)
    return drawn, lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Label review list: development fires with the lowest OOF IoU."
    )
    parser.add_argument("--root", default=None, help="data root; default: BURNMAP_DATA")
    parser.add_argument("--runs", required=True, help="runs folder, one subfolder per arm")
    parser.add_argument("--out", default=None, help=f"default: ROOT/{REVIEW_CSV.as_posix()}")
    parser.add_argument("--folds", default=None, help=f"default: ROOT/splits/{FOLDS_FILE}")
    parser.add_argument("--config", default="configs/data_v1.yaml")
    parser.add_argument("--train-config", default="configs/train_v1.yaml")
    parser.add_argument("--no-quicklooks", action="store_true", help="write the CSV only")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace an existing CSV, only when no finding or proposed action is written",
    )
    args = parser.parse_args(argv)

    data_cfg = load_config(args.config).values
    train_cfg = load_config(args.train_config).values
    fold_cfg, split_cfg = data_cfg["folds"], data_cfg["splits"]
    pool, k = [str(s) for s in fold_cfg["pool"]], int(fold_cfg["k"])
    holdout_split = str(split_cfg["holdout_split"])
    if holdout_split in pool:
        print(f"FAILED: the hold-out split {holdout_split!r} is in folds.pool {pool}")
        return 1
    root = data_root(args.root)
    out = Path(args.out) if args.out else root / REVIEW_CSV

    if out.exists():
        existing, text = read_review(out)
        print(f"{out} exists: {text}")
        if not args.overwrite:
            print(f"kept {out} (a person may have written findings; --overwrite replaces it)")
            return 0
        if existing is None or any(c not in existing.columns for c in FILLED_COLUMNS):
            print(f"FAILED: {out} not replaced: its finding cells cannot be checked")
            return 1
        filled = int(filled_rows(existing).sum())
        if filled:
            print(f"FAILED: {out} not replaced: {filled} rows have a finding or a proposed action")
            return 1

    try:
        arms = gates.load_arms(Path(args.runs), train_cfg, k, split_cfg["holdout_years"])
    except ValueError as error:
        print(f"FAILED: {error}")
        return 1
    choice = gates.strict_parent(arms, k)
    if choice["winner"] is None:
        print(f"FAILED: no comparison of R1 and R2: {choice['reason']}")
        return 1
    winner = choice["winner"]
    means = " ".join(f"{n}={v:.6f}" for n, v in choice["mean_iou"].items())
    print(f"better arm: {winner} ({choice['reason']}; OOF mean IoU {means})")

    folds_path = Path(args.folds) if args.folds else root / "splits" / FOLDS_FILE
    if not folds_path.is_file():
        print(f"FAILED: no folds table {folds_path}")
        return 1
    frac = train_cfg["review"]["label_bottom_frac"]
    try:
        listed, n = review_list(arms[winner].oof, frac)
        folds = oof.read_folds(folds_path, pool)
        check_listed(listed, folds, split_cfg["holdout_years"])
    except ValueError as error:
        print(f"FAILED: {error}")
        return 1
    write_review(listed, out)
    canonical = int((arms[winner].oof["pair"] == PAIR).sum())
    if canonical != n:
        print(f"note: {canonical - n} canonical rows of {winner} have no finite IoU; not ranked")
    print(f"{len(listed)} of {n} fires (ceil({frac} x {n})), canonical pair, arm {winner}")
    for row in listed.itertuples(index=False):
        print(f"  {row.Event_ID} fold {row.fold} OOF IoU {row.oof_iou:.4f}")
    print(f"wrote {out}")

    if args.no_quicklooks:
        print("quicklooks: not drawn (--no-quicklooks)")
        return 0
    folder = out.with_suffix("")
    pair = [str(r) for r in train_cfg["evaluator"]["canonical_pair"]]
    drawn, lines = draw_quicklooks(root, listed, folds, pair, data_cfg, folder, holdout_split)
    for line in lines:
        print(line)
    print(f"quicklooks: {len(drawn)} of {len(listed)} drawn in {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
