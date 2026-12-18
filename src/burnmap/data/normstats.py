"""Normalization statistics of the model input.

    uv run python -m burnmap.data.normstats --root "$DATA" \
        --folds "$DATA/splits/folds_v1.parquet" --out "$DATA/stats/norm_stats_v1.json"

One mean and one standard deviation (SD) per band, shared by both dates, in reflectance
(unitless), from the valid pixels of the roles `input.norm_roles` (`pre_near`, `post_early`) of
all development fires. The development fires are the rows of the folds table; every row must
have a split of `input.norm_pool` (`train`) and an ignition year outside `splits.holdout_years`.
A hold-out fire and a no-fire scene never enter: the stacks are read only from
`stacks/<split>/<Event_ID>/` of a row of the folds table, never from `negatives/`.

A pixel is valid when all 6 bands hold data (`radiometry.valid_mask`). Nodata never enters a
sum. For each fire the pixel count, the sum and the sum of squares per band are accumulated in
float64; the fires are then combined with exact summation (`math.fsum`). The statistics are
pooled over pixels (a large AOI weighs more) and the SD is the population SD (ddof 0).

Output keys (read by `burnmap.train.model.build_model(norm_stats=...)` and `train.vit`):
`mean` and `sd`, each a list with one value per band in the stack band order
(blue, green, red, nir, swir16, swir22), in reflectance. `source` describes the inputs.

A development fire with a rejection row has no stack and is left out. A development fire with
neither a complete stack nor a rejection row is an error, unless `--allow-missing` is given
(trial runs only: the output then names the missing fires and is not the release file).
"""

import argparse
import datetime as dt
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from burnmap.config import data_root, load_config
from burnmap.data.stage import COMPLETE, git_commit
from burnmap.imagery import cog
from burnmap.imagery.radiometry import stored_to_reflectance, valid_mask

FOLD_COLUMNS = ["Event_ID", "split", "year", "fold"]
REJECTIONS_DIR = "rejections"  # qa/rejections/<Event_ID>.json (stage.write_rejection)
REJECTIONS_FILE = "rejections_v1.csv"  # qa/rejections_v1.csv (merge_qa)
UNITS = "surface reflectance, unitless (stored int16 value x conventions.reflectance.scale)"


def image_sums(stored: np.ndarray, refl_cfg: dict[str, Any]) -> tuple[int, np.ndarray, np.ndarray]:
    """Pixel count, sum and sum of squares of reflectance over the valid pixels of one image.

    `stored` has shape (bands, H, W): stored reflectance (int16 = round(1e4 * rho), nodata
    -32768; `refl_cfg` is `conventions.reflectance`). A pixel is valid when every band holds
    data, so every band has the same pixel count. Returns (n, sum, sum of squares); the two
    arrays have shape (bands,), dtype float64, in reflectance (unitless) and reflectance squared.
    """
    valid = valid_mask(stored, refl_cfg)
    rho = stored_to_reflectance(stored, refl_cfg)
    total = np.zeros(stored.shape[0], dtype=np.float64)
    squares = np.zeros(stored.shape[0], dtype=np.float64)
    for band in range(stored.shape[0]):
        values = rho[band][valid].astype(np.float64)
        total[band] = values.sum()
        squares[band] = np.square(values).sum()
    return int(valid.sum()), total, squares


def read_image(path: Path, data_cfg: dict[str, Any]) -> np.ndarray:
    """Read one reflectance raster of a stack and check its band order, dtype and nodata.

    Returns the stored array (bands, H, W). The raster is in the fire UTM CRS (EPSG:326zz,
    30 m); the grid is not used here because the statistics have no position.
    """
    refl = data_cfg["conventions"]["reflectance"]
    stored, _, nodata, descriptions = cog.read_raster(path)
    if list(descriptions) != list(data_cfg["bands"]):
        raise ValueError(f"{path}: band descriptions {descriptions}, expected {data_cfg['bands']}")
    if stored.dtype != np.dtype(refl["dtype"]) or nodata != int(refl["nodata"]):
        raise ValueError(f"{path}: dtype {stored.dtype} or nodata {nodata} is not the stored form")
    return stored


def fire_sums(fire_dir: Path, roles: list[str], data_cfg: dict[str, Any]) -> dict[str, Any]:
    """Sums of one fire over the images of `roles`. A missing role file raises FileNotFoundError.

    Returns {"n": pixels (int), "sum": (bands,), "sumsq": (bands,), "images": count}; the sums
    are float64 in reflectance (unitless) and reflectance squared.
    """
    refl = data_cfg["conventions"]["reflectance"]
    bands = len(data_cfg["bands"])
    n, total, squares = 0, np.zeros(bands, dtype=np.float64), np.zeros(bands, dtype=np.float64)
    for role in roles:
        path = fire_dir / f"{role}.tif"
        if not path.is_file():
            raise FileNotFoundError(f"{path}: a required role of a complete stack is missing")
        count, image_total, image_squares = image_sums(read_image(path, data_cfg), refl)
        n += count
        total += image_total
        squares += image_squares
    return {"n": n, "sum": total, "sumsq": squares, "images": len(roles)}


def combine(fires: list[dict[str, Any]]) -> tuple[list[float], list[float], int]:
    """Pooled mean and population SD per band from the per-fire sums.

    Returns (mean, sd, n): two lists with one value per band in reflectance (unitless) and the
    total pixel count. The per-fire sums are added with exact summation. Raises ValueError when
    no fire has a valid pixel or when a variance is not positive.
    """
    n = sum(int(fire["n"]) for fire in fires)
    if n == 0:
        raise ValueError("no valid pixel in any fire")
    bands = len(fires[0]["sum"])
    mean, sd = [], []
    for band in range(bands):
        band_mean = math.fsum(float(fire["sum"][band]) for fire in fires) / n
        band_square = math.fsum(float(fire["sumsq"][band]) for fire in fires) / n
        variance = band_square - band_mean * band_mean
        if not variance > 0.0:
            raise ValueError(f"band {band}: the variance {variance} is not positive")
        mean.append(band_mean)
        sd.append(math.sqrt(variance))
    return mean, sd, n


def check_statistics(mean: list[float], sd: list[float], bands: int) -> None:
    """Raise ValueError unless the statistics are `bands` finite reflectance values.

    The same limits as `train.vit.BandRemap`: |mean| < 1 and 0 < SD < 1 (reflectance, not DN).
    """
    if len(mean) != bands or len(sd) != bands:
        raise ValueError(f"expected {bands} means and SDs, got {len(mean)} and {len(sd)}")
    values = np.asarray([mean, sd], dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError("a mean or an SD is not finite")
    if np.any(np.abs(values[0]) >= 1.0) or np.any(values[1] <= 0.0) or np.any(values[1] >= 1.0):
        raise ValueError("the statistics are not reflectance: need |mean| < 1 and 0 < SD < 1")


def read_development_fires(
    folds_path: Path, data_cfg: dict[str, Any], train_cfg: dict[str, Any]
) -> pd.DataFrame:
    """The rows of the folds table (`Event_ID`, `split`, `year`, `fold`), sorted by `Event_ID`.

    Only these four columns are read (no geometry). Raises ValueError when a row has a split
    outside `input.norm_pool`, an ignition year of `splits.holdout_years`, or a repeated ID: a
    hold-out fire must never reach the statistics.
    """
    pool = [str(s) for s in train_cfg["input"]["norm_pool"]]
    holdout_years = {int(y) for y in data_cfg["splits"]["holdout_years"]}
    table = pd.read_parquet(folds_path, columns=FOLD_COLUMNS)
    if len(table) == 0:
        raise ValueError(f"{folds_path}: no rows")
    if not table["Event_ID"].is_unique:
        raise ValueError(f"{folds_path}: Event_ID is not unique")
    outside = sorted({str(s) for s in table["split"][~table["split"].isin(pool)]})
    if outside:
        raise ValueError(f"{folds_path}: rows with split {outside} are outside the pool {pool}")
    held = table[table["year"].astype(int).isin(holdout_years)]
    if len(held):
        raise ValueError(
            f"{folds_path}: {len(held)} rows have an ignition year of {sorted(holdout_years)}"
        )
    return table.sort_values("Event_ID").reset_index(drop=True)


def rejected_ids(root: Path) -> set[str]:
    """`Event_ID`s with a rejection row under `root/qa` (the JSON rows and the merged CSV)."""
    qa = root / "qa"
    ids = {p.stem for p in (qa / REJECTIONS_DIR).glob("*.json") if not p.name.startswith("._")}
    merged = qa / REJECTIONS_FILE
    if merged.is_file():
        ids |= set(pd.read_csv(merged, dtype=str, usecols=["Event_ID"])["Event_ID"].dropna())
    return ids


def compute(
    root: Path,
    fires: pd.DataFrame,
    data_cfg: dict[str, Any],
    train_cfg: dict[str, Any],
    allow_missing: bool = False,
) -> dict[str, Any]:
    """Statistics over the complete stacks of `fires` (the rows of `read_development_fires`).

    Reads `root/stacks/<split>/<Event_ID>/<role>.tif` for the roles `input.norm_roles`. A fire
    with a rejection row is left out. A fire with neither a `.complete` marker nor a rejection
    row raises ValueError unless `allow_missing` is true. Returns the content of the output
    file without the file-level fields that `main` adds.
    """
    roles = [str(r) for r in train_cfg["input"]["norm_roles"]]
    pool = [str(s) for s in train_cfg["input"]["norm_pool"]]
    bands = int(train_cfg["input"]["bands_per_date"])
    if bands != len(data_cfg["bands"]):
        raise ValueError(f"input.bands_per_date={bands} differs from the data bands")
    rejected = rejected_ids(root)
    used: list[str] = []
    left_out: list[str] = []
    missing: list[str] = []
    sums: list[dict[str, Any]] = []
    for event_id, split in fires[["Event_ID", "split"]].astype(str).itertuples(index=False):
        fire_dir = root / "stacks" / split / event_id
        if not (fire_dir / COMPLETE).is_file():
            (left_out if event_id in rejected else missing).append(event_id)
            continue
        meta = json.loads((fire_dir / "meta.json").read_text())
        if meta["Event_ID"] != event_id or str(meta["split"]) not in pool:
            raise ValueError(f"{fire_dir}: meta.json is for {meta['Event_ID']}, {meta['split']}")
        sums.append(fire_sums(fire_dir, roles, data_cfg))
        used.append(event_id)
    if missing and not allow_missing:
        raise ValueError(
            f"{len(missing)} development fires have no complete stack and no rejection row "
            f"(first: {missing[:5]}); stage them, or give --allow-missing for a trial run"
        )
    if not sums:
        raise ValueError("no development fire has a complete stack")
    mean, sd, n = combine(sums)
    check_statistics(mean, sd, bands)
    return {
        "mean": mean,
        "sd": sd,
        "bands": list(data_cfg["bands"]),
        "units": UNITS,
        "ddof": 0,
        "source": {
            "pool": pool,
            "roles": roles,
            "fires_in_table": int(len(fires)),
            "fires_used": len(used),
            "fires_rejected": len(left_out),
            "fires_missing": sorted(missing),
            "images": int(sum(fire["images"] for fire in sums)),
            "pixels": n,
            "fires_used_sha256": hashlib.sha256("\n".join(used).encode()).hexdigest(),
            "holdout_years_excluded": [int(y) for y in data_cfg["splits"]["holdout_years"]],
            "negatives": False,
            "weighting": "pooled over valid pixels; valid = all bands hold data",
        },
    }


def write_json(path: Path, content: dict[str, Any]) -> None:
    """Write `content` as JSON with LF line ends and check that it reads back equal."""
    text = json.dumps(content, indent=2, sort_keys=True) + "\n"
    if "sig=" in text:
        raise ValueError("the output must never hold a signed URL")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, newline="\n")
    if json.loads(path.read_text()) != json.loads(text):
        raise OSError(f"{path}: the file did not read back as written")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Normalization statistics.")
    parser.add_argument("--root", default=None, help="data root; default: BURNMAP_DATA")
    parser.add_argument("--folds", required=True, help="splits/folds_v1.parquet")
    parser.add_argument("--out", required=True, help="stats/norm_stats_v1.json")
    parser.add_argument("--config", default="configs/data_v1.yaml")
    parser.add_argument("--train-config", default="configs/train_v1.yaml")
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="trial runs only: continue when a development fire has no stack and no rejection",
    )
    args = parser.parse_args(argv)

    root = data_root(args.root)
    data_config, train_config = load_config(args.config), load_config(args.train_config)
    folds_path = Path(args.folds)
    fires = read_development_fires(folds_path, data_config.values, train_config.values)
    content = compute(root, fires, data_config.values, train_config.values, args.allow_missing)
    content["source"]["table"] = folds_path.name
    content["source"]["table_sha256"] = hashlib.sha256(folds_path.read_bytes()).hexdigest()
    content |= {
        "version": str(data_config["version"]),
        "git_commit": git_commit(),
        "config_sha256": data_config.sha256,
        "train_config_sha256": train_config.sha256,
        "build_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    out = Path(args.out)
    write_json(out, content)

    source = content["source"]
    print(
        f"{source['fires_used']} of {source['fires_in_table']} development fires "
        f"({source['fires_rejected']} rejected, {len(source['fires_missing'])} missing); "
        f"{source['images']} images; {source['pixels']} valid pixels"
    )
    for name, mean, sd in zip(content["bands"], content["mean"], content["sd"], strict=True):
        print(f"{name:7s} mean {mean:.6f}  sd {sd:.6f}  (reflectance)")
    print(f"wrote {out}")
    if source["fires_missing"]:
        print("WARNING: fires are missing; this is a trial file, not the release file")
    return 0


if __name__ == "__main__":
    sys.exit(main())
