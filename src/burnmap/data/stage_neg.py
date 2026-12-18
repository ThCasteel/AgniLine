"""Stage one no-fire scene into `$DATA/negatives/stacks/<set>/<Event_ID>/`.

    uv run python -m burnmap.data.stage_neg --root "$DATA" --config configs/negatives_v1.yaml \
        --data-config configs/data_v1.yaml --event-id <Event_ID>

The scene comes from the table and the grids of `burnmap.data.negatives` (run that first). The
fire stager does the work, unchanged (`burnmap.data.stage`): `grid_problems`,
`select_and_load_tiers`, `build_meta`, `write_stack` and `write_rejection`. It gets a copy of
the data config in which `conventions.utm_epsg_range` and `tiers` are those of the no-fire
config (any UTM north zone; tier `s2l2a` only), and a `fire` record whose perimeter is the
pseudo-perimeter (a square of `core_side_m` metres in the scene UTM CRS). The pseudo event dates
t0 and t1 select the image roles as for a fire. The data config itself is never changed.

The label is all unburned (`labels.unburned`, uint8) on the scene grid, so the label checks R08
and R09 and the flag F03 never apply. Every scene ends in exactly one of a stack with `.complete`
or a rejection row `negatives/qa/rejections/<Event_ID>.json`, never under the fire `qa/`. A
scene whose stack has `.complete` is skipped unless `--force` is given.

Exit status: 0 when the scene is staged, skipped or rejected with a row (R04, R05, R07);
`GRID_FAILURE_STATUS` (1) after an R06 row (wrong affine, CRS or grid). This process never exits
with `stage.R06_EXIT_STATUS` (6): that status cancels the fire array, and the job array of the
no-fire scenes has no cancel step. No URL and no signature is written to any file.

All rasters are on the identical scene grid (30 m, EPSG:326zz). `write_stack` reads every
raster back (`cog.write_cog`: CRS, transform, shape, dtype, nodata and pixels); after it, every
raster header and the label pixels are checked once more.
"""

import argparse
import copy
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from burnmap.config import Config, data_root, load_config
from burnmap.data import negatives, stage
from burnmap.data.grids import Grid
from burnmap.data.labels import LabelResult
from burnmap.imagery.types import DayImage

INPUT_FORM = "negative"  # `input_form` and `date_src` of a no-fire meta.json
DATE_SRC = "negative"
GRID_FAILURE_STATUS = 1  # after an R06 row; never stage.R06_EXIT_STATUS
_URL = re.compile(r"\S*://\S*")
_SIG = re.compile(r"sig=[^&\s\"']*")


def scene_config(data: dict[str, Any], neg: dict[str, Any]) -> dict[str, Any]:
    """A deep copy of the data config with the no-fire `utm_epsg_range` and `tiers`."""
    cfg = copy.deepcopy(data)
    cfg["conventions"]["utm_epsg_range"] = list(negatives.cfg_value(neg, "utm_epsg_range"))
    cfg["tiers"] = list(negatives.cfg_value(neg, "tiers"))
    return cfg


def scene_record(root: Path, neg: dict[str, Any], data: dict[str, Any], event_id: str) -> dict:
    """The `fire` record of `stage.select_and_load_tiers` for one no-fire scene.

    Keys of the fire record (`event_id`, `split` = the set, `perimeter_utm` = the square in
    metres of the scene UTM CRS, `design` empty, `grid` from the no-fire grids table, `t0`,
    `t1`, `date_src`, `date_flags`) plus `row` (the table row), `scene_group` and
    `grid_problems`: the grid differs from the grid rule applied to the table row.
    """
    paths = negatives.output_paths(root, neg)
    table = pd.read_parquet(paths["table"], filters=[("Event_ID", "==", event_id)])
    if len(table) != 1:
        raise SystemExit(f"{event_id}: {len(table)} rows in {paths['table']}")
    grids = pd.read_parquet(paths["grids"], filters=[("Event_ID", "==", event_id)])
    if len(grids) != 1:
        raise SystemExit(f"{event_id}: {len(grids)} rows in {paths['grids']}")
    row = table.iloc[0]
    scene = negatives.scene_from_table_row(row, neg, data)
    grid = negatives.grid_of_row(grids.iloc[0])
    problems = [] if grid == scene.grid else [f"grid {grid} is not the grid rule {scene.grid}"]
    return {
        "event_id": event_id,
        "split": str(row["set"]),
        "perimeter_5070": None,
        "perimeter_utm": scene.square,
        "design": {},
        "grid": grid,
        "t0": scene.t0,
        "t1": scene.t1,
        "date_src": DATE_SRC,
        "date_flags": [],
        "row": row,
        "scene_group": scene.scene_group,
        "grid_problems": problems,
    }


def zero_label(grid: Grid, square: Any, data: dict[str, Any]) -> LabelResult:
    """An all-unburned uint8 label on `grid`. `square` (metres, scene UTM) gives the area."""
    unburned = int(negatives.cfg_value(data, "labels.unburned"))
    label = np.full(grid.shape, unburned, dtype=np.uint8)
    return LabelResult(
        label=label,
        area_err=0.0,
        polygon_area_m2=float(square.area),
        burned_px=0,
        unburned_px=int(label.size),
        ignore_px=0,
        other_burns=0,
        code=None,
    )


def clean_text(text: str) -> str:
    """`text` without URLs and signature values (for rejection rows and printed messages)."""
    return _SIG.sub("sig=REDACTED", _URL.sub("<url removed>", text))


def scene_flags(images: dict[str, DayImage], cfg: dict[str, Any]) -> list[str]:
    """F04 (share of warped valid pixels), F05 (an optional role missing) and the image flags,
    by the rules of `stage.stage_fire`. F03 is a label flag and never applies here."""
    flags: set[str] = set()
    warped_bit = int(cfg["qa_bits"]["warped"])
    for image in images.values():
        warped = ((image.qa >> warped_bit) & 1 == 1) & image.valid
        if (
            image.valid.any()
            and warped.sum() / image.valid.sum() > cfg["checks"]["f04_max_warped_frac"]
        ):
            flags.add("F04")
    if any(role not in images for role in cfg["roles"] if not cfg["roles"][role]["required"]):
        flags.add("F05")
    for image in images.values():
        flags.update(image.flags)
    return sorted(flags)


def check_written(out_dir: Path, grid: Grid, cfg: dict[str, Any]) -> None:
    """Read every raster of a written stack back: CRS, transform, shape, dtype and nodata, and
    a label that is all `labels.unburned`. Raises AssertionError on a difference."""
    import rasterio

    refl = cfg["conventions"]["reflectance"]
    for path in sorted(out_dir.glob("*.tif")):
        with rasterio.open(path) as dataset:
            if dataset.crs is None or dataset.crs.to_epsg() != grid.epsg:
                raise AssertionError(f"{path}: CRS {dataset.crs} is not EPSG:{grid.epsg}")
            if tuple(dataset.transform)[:6] != tuple(grid.transform)[:6]:
                raise AssertionError(f"{path}: transform {dataset.transform} is not the grid")
            if (dataset.height, dataset.width) != grid.shape:
                raise AssertionError(f"{path}: shape is not {grid.shape}")
            reflectance = not (path.name.endswith("_qa.tif") or path.name == "label.tif")
            want_dtype = refl["dtype"] if reflectance else "uint8"
            want_nodata = refl["nodata"] if reflectance else None
            if dataset.dtypes[0] != want_dtype or dataset.nodata != want_nodata:
                raise AssertionError(f"{path}: dtype {dataset.dtypes[0]}, nodata {dataset.nodata}")
            if path.name == "label.tif":
                if (dataset.read() != int(cfg["labels"]["unburned"])).any():
                    raise AssertionError(f"{path}: a label pixel is not unburned")
    if not (out_dir / "label.tif").is_file():
        raise AssertionError(f"{out_dir}: no label.tif")


def stage_scene(root: Path, neg_config: Config, data_config: Config, event_id: str) -> int:
    """Stage one no-fire scene. Returns 0 (staged), `stage.REJECTED` (a row R04, R05 or R07 is
    written) or `GRID_FAILURE_STATUS` (an R06 row is written before any load)."""
    neg, data = neg_config.values, data_config.values
    started = time.monotonic()
    base = negatives.neg_root(root, neg)
    cfg = scene_config(data, neg)
    fire = scene_record(root, neg, data, event_id)
    grid: Grid = fire["grid"]
    out_dir = base / "stacks" / fire["split"] / event_id
    rejection_file = base / "qa" / "rejections" / f"{event_id}.json"
    tiers_tried: dict[str, str] = {}
    try:
        problems = stage.grid_problems(grid, cfg) + fire["grid_problems"]
        if problems:
            raise stage.Rejection(stage.GRID_REJECTION, stage.STEP_IMAGERY, "; ".join(problems))
        tier, images, valid_core, tiers_tried = stage.select_and_load_tiers(fire, cfg)
    except stage.Rejection as rejection:
        rejection.fields.setdefault("tiers_tried", dict(tiers_tried))
        rejection.detail = clean_text(rejection.detail)
        (out_dir / stage.COMPLETE).unlink(missing_ok=True)
        stage.write_rejection(base, fire, rejection, cfg)
        print(
            f"rejected {event_id}: {rejection.code} {rejection.detail}; "
            f"tiers tried {rejection.fields['tiers_tried']}"
        )
        return GRID_FAILURE_STATUS if rejection.code == stage.GRID_REJECTION else stage.REJECTED

    label = zero_label(grid, fire["perimeter_utm"], cfg)
    row = fire["row"]
    fold = None if pd.isna(row["fold"]) else int(row["fold"])
    meta = stage.build_meta(
        event_id,
        fire["split"],
        grid,
        images,
        valid_core,
        label,
        data_config,
        {
            "t0": fire["t0"].isoformat(),
            "t1": fire["t1"].isoformat(),
            "date_src": DATE_SRC,
            "input_form": INPUT_FORM,
            "scene_group": fire["scene_group"],
            "fold": fold,
            "lon": float(row["lon"]),
            "lat": float(row["lat"]),
            "conus": bool(row["conus"]),
            "tiers_tried": tiers_tried,
            **stage.skipped_days(fire),
            "negatives_config_sha256": neg_config.sha256,
            "catalogue_sha256": negatives.file_sha256(
                negatives.repo_path(negatives.cfg_value(neg, "catalogue"))
            ),
            "wall_s": round(time.monotonic() - started, 1),
            "peak_rss_mb": stage.peak_rss_mb(),
        },
    )
    meta["flags"] = scene_flags(images, cfg)
    stage.write_stack(out_dir, grid, images, label, meta, cfg)
    try:
        check_written(out_dir, grid, cfg)
    except AssertionError:
        (out_dir / stage.COMPLETE).unlink(missing_ok=True)
        raise
    rejection_file.unlink(missing_ok=True)
    roles = ", ".join(f"{role} {image.day}" for role, image in images.items())
    print(f"staged {event_id} -> {out_dir}; tier {tier}; {roles}; flags {meta['flags']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage one no-fire scene.")
    parser.add_argument("--root", default=None, help="data root; default: BURNMAP_DATA")
    parser.add_argument("--config", required=True, help="configs/negatives_v1.yaml")
    parser.add_argument("--data-config", default=None, help="default: data_config of --config")
    parser.add_argument("--event-id", required=True)
    parser.add_argument("--force", action="store_true", help="stage again when .complete exists")
    args = parser.parse_args(argv)
    root = data_root(args.root)
    neg_config = load_config(negatives.repo_path(args.config))
    data_config = negatives.load_data_config(neg_config, args.data_config)
    base = negatives.neg_root(root, neg_config.values)
    done = list((base / "stacks").glob(f"*/{args.event_id}/{stage.COMPLETE}"))
    if done and not args.force:
        print(f"skip {args.event_id}: {done[0]} exists")
        return 0
    code = stage_scene(root, neg_config, data_config, args.event_id)
    return 0 if code == stage.REJECTED else code


if __name__ == "__main__":
    sys.exit(main())
