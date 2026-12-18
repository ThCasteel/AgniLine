"""envi-run: put the exported model into ENVI and check ENVI with ONNX Runtime.

    uv run python -m burnmap.envi.run --onnx models/AgniLine_CNN_v1.0.0.onnx \
        --root <data root> --out <data root>/runs/envi_run_<date>

Values come from configs/envi_v1.yaml, configs/train_v1.yaml and configs/data_v1.yaml. Steps:

1. Model. `--onnx` with the two ENVI scripts and `<stem>_export.json` that `burnmap.train.export`
   wrote next to it. The export report must say `passed`, and both scripts must have the SHA-256
   it records.
2. Configure. ENVI's ConfigureOnnxModel writes `<out>/<stem>.envi.onnx`: band count and tile size
   from `export.input_shape`, TILE_OVERLAP = `selection.margin_px` (the tile must equal
   stride + 2 x margin), metadata from envi_v1.yaml `model`. ENVI stores both scripts in the file;
   the stored text must equal the two files.
3. Input. For each fire of `parity.fires`, the canonical pair of the staged stack (stored int16
   reflectance, fire UTM EPSG:326zz, 30 m pixels) becomes one 14-band int16 COG: pre-fire bands,
   post-fire bands, then one QA band per date (0: the staged images are already cloud-masked).
   It has no nodata tag: with a tag, ENVI writes (0, 0) at nodata instead of the postprocessor's
   (1, 0). Without a tag its overviews use nearest, so the -32768 nodata value never enters a mean.
4. Classify. DeepLearningPixelClassification for each runtime of `classify.runtimes`, with
   INPUT_METADATA boa_offset_<date> = `parity.boa_offset` and cloud_mask_<date> =
   `parity.cloud_mask`, in a new folder per run (also ENVI's working folder for its log).
5. Compare on the fire grid. The reference is what ENVI should compute: the rendered preprocessor
   and postprocessor (the files ENVI runs), the model in ONNX Runtime on CPU and ENVI's tile rule
   (`burnmap.envi.tiles`). ENVI's Burned activation must equal it within `parity.cpu_max_abs_p` on
   CPU, and within `parity.cuda_max_abs_p` and `parity.cuda_max_flip_fraction` on CUDA. ENVI must
   keep the CRS, the transform and the shape of the input. The report also gives the difference
   to the training pipeline (`onnx_eval.pair_input` and `tiling.predict_whole_fire`), whose tile
   rule and nodata rule differ from ENVI's.
   The pipeline difference outside the last tile band (where both tile rules cut the same tiles)
   must stay within `parity.pipeline_max_abs_p`; the last band is reported only. When both
   runtimes ran, the CUDA result must differ from the CPU result: an equal result means ENVI
   fell back to CPU without an error.
6. Report. `<out>/envi_run.json` with hashes, ENVI's engine file versions, wall times and every
   number, and the ENVI Burned probability of each run as `<out>/<fire>/p_burned_<runtime>.tif`
   (COG, fire grid, -1 at nodata pixels with a nodata tag). A failed run (task error or bad
   output) is recorded and its ENVI files are removed; the other runs go on.

Exit 0 only when every check passes. Probabilities are unitless; pixel counts are 30 m pixels.
"""

import argparse
import base64
import importlib.util
import json
import re
import sys
import time
import zlib
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import rasterio
from rasterio.errors import RasterioError

from burnmap.config import data_root, load_config
from burnmap.data.grids import Grid
from burnmap.envi import taskengine, tiles
from burnmap.imagery import cog
from burnmap.train import export, onnx_eval, tiling

ENVI_CONFIG = "configs/envi_v1.yaml"
REPORT = "envi_run.json"
CPU_PROVIDER = "CPUExecutionProvider"
VERSION_IN_STEM = re.compile(r"_v(\d+\.\d+\.\d+)$")  # AgniLine_CNN_v1.0.0 -> 1.0.0
SCRIPT_KEYS = ("preprocessor", "postprocessor")  # metadata_props keys of a .envi.onnx
BURNED_BAND = 1  # class 1 of envi_v1.yaml model.class_names; checked against the config
ACTIVATION = "act.dat"
CLASSIFICATION = "class.dat"
PARITY_CLOUD_MASKS = ("none", "brightness")  # the rules that do not read the zero QA bands
CONFIGURE_TASK = "ConfigureOnnxModel"
CLASSIFY_TASK = "DeepLearningPixelClassification"


# Model and scripts ------------------------------------------------------------------------------


def load_script(path: Path, name: str):
    """Import an ENVI script from its file, as ENVI does (no package, no sys.path change)."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def model_inputs(onnx_path: Path) -> dict[str, Any]:
    """The export report and ENVI scripts of an exported model; checks hashes and `passed`."""
    onnx_path = Path(onnx_path)
    report_path = onnx_path.with_name(f"{onnx_path.stem}_export.json")
    if not onnx_path.is_file() or not report_path.is_file():
        raise ValueError(f"need {onnx_path} and {report_path} (burnmap.train.export writes both)")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if not report.get("passed"):
        raise ValueError(f"{report_path}: the export checks did not pass: {report.get('checks')}")
    if export.file_sha256(onnx_path) != report["model_sha256"]:
        raise ValueError(f"{onnx_path}: SHA-256 differs from {report_path}")
    scripts = export.envi_script_paths(onnx_path)
    for name, path in scripts.items():
        if export.file_sha256(path) != report["envi"][name]["sha256"]:
            raise ValueError(f"{path}: SHA-256 differs from {report_path}")
    match = VERSION_IN_STEM.search(onnx_path.stem)
    if match is None:
        raise ValueError(f"{onnx_path.name}: the name must end in _v<MAJOR.MINOR.PATCH>")
    return {"report": report, "report_path": report_path, "scripts": scripts, "version": match[1]}


def raster_bands(train_cfg: Mapping[str, Any]) -> int:
    """Bands of the ENVI input raster: 6 per date (pre first), then one QA band per date."""
    dates = len(train_cfg["input"]["order"])
    bands = int(train_cfg["input"]["bands_per_date"])
    model_bands = int(train_cfg["export"]["input_shape"][1])
    if model_bands != bands * dates:
        raise ValueError(f"export.input_shape has {model_bands} bands, not {bands} x {dates}")
    return model_bands + dates


def configure_parameters(
    onnx_path: Path,
    scripts: Mapping[str, Path],
    out_model: Path,
    version: str,
    model_date: str,
    export_report: Mapping[str, Any],
    envi_cfg: Mapping[str, Any],
    train_cfg: Mapping[str, Any],
) -> dict[str, Any]:
    """ConfigureOnnxModel parameters. Tile from export.input_shape, overlap = margin; the ENVI
    raster has the model bands and one QA band per date (`raster_bands`)."""
    shape = [int(v) for v in train_cfg["export"]["input_shape"]]
    sel = train_cfg["selection"]
    tile, margin, stride = int(sel["tile_px"]), int(sel["margin_px"]), int(sel["stride_px"])
    if shape[0] != 1 or shape[2] != tile or shape[3] != tile or tile != stride + 2 * margin:
        raise ValueError(
            f"export.input_shape {shape} must be [1, bands, tile, tile] with tile = "
            f"selection.tile_px = stride + 2 x margin ({tile}, {stride}, {margin})"
        )
    model = envi_cfg["model"]
    names = [str(n) for n in model["class_names"]]
    if len(names) != 2 or len(model["class_colors"]) != len(names):
        raise ValueError("model.class_names needs 2 names (postprocessor output) and 2 colors")
    params = {
        "INPUT_MODEL_URI": onnx_path.resolve().as_posix(),
        "INPUT_PREPROCESSOR_URI": Path(scripts["preprocessor"]).resolve().as_posix(),
        "INPUT_POSTPROCESSOR_URI": Path(scripts["postprocessor"]).resolve().as_posix(),
        "MODEL_TYPE": str(model["type"]),
        "MODEL_ARCHITECTURE": str(model["architecture"]).format(
            arch=export_report["arch"], members=len(export_report["folds"])
        ),
        "MODEL_NAME": str(model["name"]),
        "MODEL_AUTHOR": str(model["author"]),
        "MODEL_VERSION": version,
        "MODEL_DATE": model_date,
        "MODEL_DESCRIPTION": [str(line) for line in model["description"]],
        "NUMBER_OF_BANDS": raster_bands(train_cfg),
        "IMAGE_WIDTH": tile,
        "IMAGE_HEIGHT": tile,
        "TILE_OVERLAP": margin,
        "CLASS_NAMES": names,
        "CLASS_COLORS": [[int(c) for c in rgb] for rgb in model["class_colors"]],
        "OUTPUT_MODEL_URI": out_model.resolve().as_posix(),
    }
    if model.get("license") is not None:
        params["MODEL_LICENSE"] = str(model["license"])
    if model.get("wavelengths") is not None:
        raise ValueError("model.wavelengths: ENVI band selection by wavelength is not tested")
    return params


def decode_embedded(value: str) -> list[str]:
    """Source lines of a script stored in a .envi.onnx: (JSON string of) base64 of zlib of a
    JSON list of lines; ENVI 6.3 + DL 4.0.1 puts one empty line first."""
    text = value.strip()
    if text.startswith('"'):
        text = json.loads(text)
    lines = json.loads(zlib.decompress(base64.b64decode(text)).decode("utf-8"))
    if not isinstance(lines, list) or not all(isinstance(line, str) for line in lines):
        raise ValueError("the embedded script is not a list of lines")
    return lines


def embedded_scripts_equal(envi_model: Path, scripts: Mapping[str, Path]) -> dict[str, bool]:
    """For each ENVI script: does the text stored in the .envi.onnx equal the file?"""
    meta = ort.InferenceSession(str(envi_model), providers=[CPU_PROVIDER]).get_modelmeta()
    props = meta.custom_metadata_map
    result = {}
    for key in SCRIPT_KEYS:
        if key not in props:
            result[key] = False
            continue
        lines = decode_embedded(props[key])
        if lines and lines[0] == "":
            lines = lines[1:]
        result[key] = lines == Path(scripts[key]).read_text(encoding="utf-8").splitlines()
    return result


# Inputs ---------------------------------------------------------------------------------------


def stack_input(
    stack_dir: Path, out_path: Path, data_cfg: Mapping[str, Any], train_cfg: Mapping[str, Any]
) -> tuple[np.ndarray, onnx_eval.Pair]:
    """Write the ENVI input of one staged fire: pre bands, post bands, then one QA band per date
    (all 0: the staged images are already cloud-masked), int16, no nodata tag.

    Returns the (14, H, W) int16 stack and the staged pair (fire grid, EPSG:326zz, 30 m).
    """
    pair = tuple(data_cfg["canonical_pair"])
    staged = onnx_eval.load_pair(stack_dir, pair, data_cfg)
    dates = list(train_cfg["input"]["order"])
    qa = np.zeros((len(dates), *staged.grid.shape), dtype=staged.pre.dtype)
    stack = np.concatenate([staged.pre, staged.post, qa], axis=0)
    names = [f"{date}_{band}" for date in dates for band in data_cfg["bands"]]
    names += [f"{date}_qa" for date in dates]
    # kind "qa": nearest overviews; there is no nodata tag, so an average would mix -32768 in.
    cog.write_cog(out_path, stack, staged.grid, None, names, "qa", data_cfg["cog"])
    return stack, staged


def processor_metadata(dates: Sequence[str], offset: float, cloud_mask: str) -> dict[str, Any]:
    """INPUT_METADATA values for both dates: one DN offset and one cloud mask rule."""
    values: dict[str, Any] = {}
    for date in dates:
        values[f"boa_offset_{date}"] = offset
        values[f"cloud_mask_{date}"] = cloud_mask
    return values


def preprocess(
    pre_module, stack: np.ndarray, metadata: Mapping[str, Any], strip_rows: int
) -> tuple[np.ndarray, np.ndarray]:
    """The rendered preprocessor on the whole raster, in row strips.

    Each strip is read with a halo of `scl.dilate_px` rows, so the SCL dilation sees the same
    neighbours as on the whole raster. `stack` is the (14, H, W) ENVI raster; returns the model
    input (12, H, W) float32 and the nodata mask (H, W).
    """
    _, height, width = stack.shape
    halo = int(pre_module.CONSTANTS["scl"]["dilate_px"])
    metadata = {**metadata, "tile_info": []}  # as in a classification call
    x, nodata = None, np.empty((height, width), dtype=bool)
    for r0 in range(0, height, strip_rows):
        r1 = min(r0 + strip_rows, height)
        h0, h1 = max(r0 - halo, 0), min(r1 + halo, height)
        chip = np.ascontiguousarray(stack[:, h0:h1].transpose(1, 2, 0))[np.newaxis]
        shared: dict[str, Any] = {}
        (z,) = pre_module.preprocessor([chip], dict(metadata), shared)
        if x is None:
            x = np.empty((z.shape[1], height, width), dtype=np.float32)
        x[:, r0:r1] = z[0, :, r0 - h0 : r1 - h0]
        nodata[r0:r1] = shared["nodata_mask"][0, r0 - h0 : r1 - h0]
    return x, nodata


def tile_predictor(
    session: ort.InferenceSession, input_name: str, output_name: str
) -> Callable[[np.ndarray], np.ndarray]:
    """`predict_tiles` for the tile rules: one model call per tile (the graph has batch 1)."""

    def predict_tiles(batch: np.ndarray) -> np.ndarray:
        out = []
        for tile in batch:
            x = np.ascontiguousarray(tile[np.newaxis], dtype=np.float32)
            (y,) = session.run([output_name], {input_name: x})
            out.append(np.asarray(y, dtype=np.float32)[0, 0])
        return np.stack(out)

    return predict_tiles


def probability(post_module, logit: np.ndarray, nodata: np.ndarray) -> np.ndarray:
    """Burned probability (H, W) float32 through the rendered postprocessor (nodata -> 0)."""
    shared = {"nodata_mask": nodata[np.newaxis]}
    (p,) = post_module.postprocessor([logit[np.newaxis, np.newaxis]], {}, shared)
    return np.asarray(p[0, :, :, BURNED_BAND], dtype=np.float32)


# ENVI output ----------------------------------------------------------------------------------


def read_activation(path: Path, grid: Grid) -> tuple[np.ndarray, list[str]]:
    """ENVI's class activation raster (classes, H, W) and the grid problems found, if any."""
    problems = []
    with rasterio.open(path) as src:
        data = src.read().astype(np.float32)
        if src.crs is None or src.crs.to_epsg() != grid.epsg:
            problems.append(f"CRS {src.crs} is not EPSG:{grid.epsg}")
        if not np.allclose(tuple(src.transform)[:6], tuple(grid.transform)[:6], rtol=0, atol=1e-6):
            problems.append(
                f"transform {tuple(src.transform)[:6]} is not {tuple(grid.transform)[:6]}"
            )
        if (src.height, src.width) != grid.shape:
            problems.append(f"shape {(src.height, src.width)} is not {grid.shape}")
    bad = int((~np.isfinite(data)).sum())
    if bad:
        problems.append(f"{bad} values are not finite")
    return data, problems


def remove_outputs(folder: Path) -> list[str]:
    """Delete ENVI output files of a failed run (they hold zeros and block a rerun)."""
    removed = []
    for path in sorted(folder.glob("*")):
        if path.is_file() and path.suffix.lower() in {".dat", ".hdr", ".enp", ".aux", ".xml"}:
            path.unlink()
            removed.append(path.name)
    return removed


def compare(
    p_envi: np.ndarray,
    p_ref: np.ndarray,
    valid: np.ndarray,
    threshold: float,
    band: np.ndarray,
) -> dict[str, Any]:
    """Differences of two Burned probability maps (H, W) over `valid` pixels.

    A statistic over no pixel is None, never 0, so that `within` fails on it.
    """
    diff = np.abs(p_envi.astype(np.float64) - p_ref.astype(np.float64))
    flips = (p_envi >= threshold) != (p_ref >= threshold)
    n = int(valid.sum())
    inner, edge = valid & ~band, valid & band
    return {
        "pixels": n,
        "pixels_outside_last_band": int(inner.sum()),
        "max_abs_p": float(diff[valid].max()) if n else None,
        "mean_abs_p": float(diff[valid].mean()) if n else None,
        "max_abs_p_outside_last_band": float(diff[inner].max()) if inner.any() else None,
        "max_abs_p_in_last_band": float(diff[edge].max()) if edge.any() else None,
        "class_flips": int(flips[valid].sum()),
        "class_flips_in_last_band": int(flips[edge].sum()),
        "flip_fraction": float(flips[valid].sum() / n) if n else None,
        "burned_px_envi": int((p_envi[valid] >= threshold).sum()),
        "burned_px_ref": int((p_ref[valid] >= threshold).sum()),
    }


def within(value: float | None, limit: float) -> bool:
    """True when a statistic exists (some pixels were compared) and is at most `limit`."""
    return value is not None and value <= limit


def input_difference(
    x_envi: np.ndarray, x_pipe: np.ndarray, nodata_envi: np.ndarray, observable: np.ndarray
) -> dict[str, Any]:
    """Model inputs (12, H, W) of the ENVI preprocessor and of the pipeline, on every pixel that
    both call valid; also the pixels where only one of them calls nodata."""
    valid = ~nodata_envi & observable
    n = int(valid.sum())
    diff = np.abs(x_envi[:, valid].astype(np.float64) - x_pipe[:, valid].astype(np.float64))
    return {
        "pixels": n,
        "max_abs_z": float(diff.max()) if n else None,
        "nodata_only_envi_px": int((nodata_envi & observable).sum()),
        "nodata_only_pipeline_px": int((~nodata_envi & ~observable).sum()),
    }


# Command ----------------------------------------------------------------------------------------


def run(args: argparse.Namespace) -> dict[str, Any]:
    envi_cfg = load_config(args.config)
    train_cfg, data_cfg = load_config(args.train_config), load_config(args.data_config)
    tv, dv, ev = train_cfg.values, data_cfg.values, envi_cfg.values
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"{out} is not empty; give a new folder (ENVI refuses existing outputs)")
    out.mkdir(parents=True, exist_ok=True)
    if str(ev["model"]["class_names"][BURNED_BAND]).lower() != "burned":
        raise ValueError(f"model.class_names[{BURNED_BAND}] must be the burned class")

    exe = taskengine.find_taskengine(args.taskengine)
    onnx_path = Path(args.onnx)
    model = model_inputs(onnx_path)
    threshold = float(tv["threshold"])
    sel = tv["selection"]
    tile, margin, stride = int(sel["tile_px"]), int(sel["margin_px"]), int(sel["stride_px"])
    timeout = float(ev["classify"]["timeout_s"])
    cloud_mask = str(ev["parity"]["cloud_mask"])
    if cloud_mask not in PARITY_CLOUD_MASKS:
        raise ValueError(
            f"parity.cloud_mask {cloud_mask!r}: envi-run writes QA bands of 0, so only "
            f"{PARITY_CLOUD_MASKS} fit (scl or fmask would read 0 as a class or a bit pattern)"
        )
    p_nodata = float(ev["output"]["p_burned_nodata"])
    report: dict[str, Any] = {
        "command": [sys.executable, "-m", "burnmap.envi.run", *args.argv],
        "configs": {
            "envi": envi_cfg.sha256,
            "train": train_cfg.sha256,
            "data": data_cfg.sha256,
        },
        "taskengine": str(exe),
        "envi_runtime_versions": taskengine.runtime_versions(exe),  # ENVI's own engine files
        "onnxruntime_reference": ort.__version__,  # this project's ONNX Runtime (CPU)
        "model": {
            "onnx": str(onnx_path),
            "sha256": model["report"]["model_sha256"],
            "export_report": str(model["report_path"]),
            "arch": model["report"]["arch"],
            "members": len(model["report"]["folds"]),
            "scripts": {k: model["report"]["envi"][k]["sha256"] for k in SCRIPT_KEYS},
        },
        "checks": {},
        "fires": {},
    }
    checks = report["checks"]

    # Configure.
    envi_model = out / f"{onnx_path.stem}.envi.onnx"
    model_date = time.strftime("%Y-%m-%d", time.localtime(model["report_path"].stat().st_mtime))
    params = configure_parameters(
        onnx_path,
        model["scripts"],
        envi_model,
        model["version"],
        model_date,
        model["report"],
        ev,
        tv,
    )
    result = taskengine.run_task([exe], CONFIGURE_TASK, params, timeout, cwd=out)
    equal = embedded_scripts_equal(envi_model, model["scripts"])
    report["envi_model"] = {
        "path": str(envi_model),
        "sha256": export.file_sha256(envi_model),
        "bytes": envi_model.stat().st_size,
        "configure_s": round(result.wall_s, 1),
        "parameters": {k: v for k, v in params.items() if not k.endswith("_URI")},
        "embedded_scripts_equal": equal,
    }
    checks["embedded_scripts_equal"] = all(equal.values())

    # Reference model and scripts (the files ENVI runs).
    pre = load_script(model["scripts"]["preprocessor"], "envi_run_preprocessor")
    post = load_script(model["scripts"]["postprocessor"], "envi_run_postprocessor")
    session = ort.InferenceSession(str(onnx_path), providers=[CPU_PROVIDER])
    exp = tv["export"]
    predict = tile_predictor(session, str(exp["input_name"]), str(exp["output_name"]))
    constants = model["report"]["envi_constants"]
    norm = {"mean": constants["mean"], "sd": constants["sd"]}
    values = processor_metadata(tv["input"]["order"], int(ev["parity"]["boa_offset"]), cloud_mask)
    root = data_root(args.root)
    fires = args.fire or list(ev["parity"]["fires"])
    runtimes = args.runtime or list(ev["classify"]["runtimes"])
    metadata = taskengine.dehydrate_hash(values)

    for fire in fires:
        event_id = str(dv["dev_fires"][fire]["event_id"])
        fire_dir = out / fire
        fire_dir.mkdir()
        stack, staged = stack_input(
            root / "stacks" / str(ev["parity"]["split"]) / event_id,
            fire_dir / "input_stack.tif",
            dv,
            tv,
        )
        grid = staged.grid
        start = time.perf_counter()
        x, nodata = preprocess(pre, stack, values, tile)
        logit_ref = tiles.predict_envi_rule(x, predict, tile, margin, int(sel["tile_batch"]))
        p_ref = probability(post, logit_ref, nodata)
        ref_s = time.perf_counter() - start
        band = tiles.last_band_mask(*grid.shape, stride)
        entry: dict[str, Any] = {
            "event_id": event_id,
            "epsg": grid.epsg,
            "shape": list(grid.shape),
            "input": str(fire_dir / "input_stack.tif"),
            "nodata_px_envi_rule": int(nodata.sum()),
            "nodata_px_pipeline_rule": int((~staged.observable).sum()),
            "last_band_px": int(band.sum()),
            "reference_s": round(ref_s, 1),
            "runs": {},
        }
        if not args.no_pipeline:
            start = time.perf_counter()
            x_pipe = onnx_eval.pair_input(staged.pre, staged.post, norm, dv, tv)
            logit_pipe = tiling.predict_whole_fire(x_pipe, predict, sel)
            p_pipe = probability(post, logit_pipe, ~staged.observable)
            entry["pipeline_s"] = round(time.perf_counter() - start, 1)
            valid = ~nodata & staged.observable
            # The model inputs on every pixel: this covers the whole grid, also where the
            # tile rules differ (the last band covers most of a small fire such as First Point).
            entry["input_vs_pipeline"] = input_difference(x, x_pipe, nodata, staged.observable)
            entry["reference_vs_pipeline"] = compare(p_ref, p_pipe, valid, threshold, band)
            # Outside the last band both tile rules cut the same tiles, so only the
            # preprocessing can differ there. The last band is reported only.
            outside = entry["reference_vs_pipeline"]["max_abs_p_outside_last_band"]
            par = ev["parity"]
            checks[f"{fire}_pipeline_input"] = within(
                entry["input_vs_pipeline"]["max_abs_z"], float(par["pipeline_max_abs_z"])
            )
            checks[f"{fire}_pipeline"] = within(outside, float(par["pipeline_max_abs_p"]))
        p_runs: dict[str, np.ndarray] = {}
        for runtime in runtimes:
            run_dir = fire_dir / runtime.lower()
            run_dir.mkdir()
            params = {
                "INPUT_RASTER": taskengine.raster_ref(fire_dir / "input_stack.tif"),
                "INPUT_MODEL": taskengine.onnx_model_ref(envi_model),
                "INPUT_METADATA": metadata,
                "RUNTIME": runtime,
                "ENHANCE_DISPLAY": bool(ev["classify"]["enhance_display"]),
                "VISUAL_RGB": bool(ev["classify"]["visual_rgb"]),
                "OUTPUT_CLASSIFICATION_RASTER_URI": (run_dir / CLASSIFICATION).resolve().as_posix(),
                "OUTPUT_CLASS_ACTIVATION_RASTER_URI": (run_dir / ACTIVATION).resolve().as_posix(),
            }
            if runtime.upper() == "CUDA":
                params["CUDA_DEVICE_ID"] = int(ev["classify"]["cuda_device_id"])
            key = f"{fire}_{runtime.lower()}"
            try:
                # cwd: ENVI's engine writes runtime_engine.log into the working folder.
                done = taskengine.run_task([exe], CLASSIFY_TASK, params, timeout, cwd=run_dir)
                activation, problems = read_activation(run_dir / ACTIVATION, grid)
            except (taskengine.TaskError, RasterioError) as error:
                entry["runs"][runtime] = {"error": str(error), "removed": remove_outputs(run_dir)}
                checks[key] = False
                continue
            run_entry: dict[str, Any] = {
                "wall_s": round(done.wall_s, 1),
                "stderr": done.stderr,
                "grid_problems": problems,
            }
            if problems or activation.shape[0] != len(ev["model"]["class_names"]):
                run_entry["error"] = f"ENVI output: {problems}, {activation.shape[0]} bands"
                run_entry["removed"] = remove_outputs(run_dir)
                entry["runs"][runtime] = run_entry
                checks[key] = False
                continue
            p_envi = activation[BURNED_BAND]
            p_runs[runtime.upper()] = p_envi
            run_entry["vs_reference"] = compare(p_envi, p_ref, ~nodata, threshold, band)
            run_entry["nodata_pixels_unburned"] = bool(
                np.all(activation[0][nodata] == 1.0) and np.all(p_envi[nodata] == 0.0)
            )
            if not args.no_pipeline:
                valid = ~nodata & staged.observable
                run_entry["vs_pipeline"] = compare(p_envi, p_pipe, valid, threshold, band)
            # Nodata pixels get p_nodata with a nodata tag, so the average overviews skip them.
            cog.write_cog(
                fire_dir / f"p_burned_{runtime.lower()}.tif",
                np.where(nodata, np.float32(p_nodata), p_envi).astype(np.float32),
                grid,
                p_nodata,
                [f"p_burned_envi_{runtime.lower()}"],
                "reflectance",
                dv["cog"],
            )
            vs = run_entry["vs_reference"]
            par = ev["parity"]
            if runtime.upper() == "CPU":
                ok = within(vs["max_abs_p"], float(par["cpu_max_abs_p"]))
            else:
                ok = within(vs["max_abs_p"], float(par["cuda_max_abs_p"])) and within(
                    vs["flip_fraction"], float(par["cuda_max_flip_fraction"])
                )
            checks[key] = ok and run_entry["nodata_pixels_unburned"]
            entry["runs"][runtime] = run_entry
        if "CUDA" in p_runs:
            # ENVI's CUDA result is never bit-equal to CPU on a GPU (observed in ENVI 6.3); an equal
            # result means the engine fell back to CPU without an error. Without an ENVI CPU run
            # the reference stands in: ENVI CPU equals it exactly.
            if "CPU" in p_runs:
                gap = float(np.abs(p_runs["CUDA"] - p_runs["CPU"]).max())
            else:
                gap = float(np.abs(p_runs["CUDA"] - p_ref)[~nodata].max(initial=0.0))
            entry["cuda_vs_cpu_max_abs_p"] = gap
            checks[f"{fire}_cuda_ran_on_gpu"] = gap > 0.0
        report["fires"][fire] = entry
    report["passed"] = bool(checks) and all(checks.values())
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Configure the model in ENVI; check ENVI.")
    parser.add_argument(
        "--onnx", required=True, help="exported model, e.g. models/AgniLine_CNN_v1.0.0.onnx"
    )
    parser.add_argument("--out", required=True, help="new, empty output folder")
    parser.add_argument("--root", default=None, help="data root; default BURNMAP_DATA")
    parser.add_argument("--config", default=ENVI_CONFIG)
    parser.add_argument("--train-config", default="configs/train_v1.yaml")
    parser.add_argument("--data-config", default="configs/data_v1.yaml")
    parser.add_argument("--taskengine", default=None, help=f"default: ${taskengine.TASKENGINE_ENV}")
    parser.add_argument("--fire", action="append", default=[], help="only these parity.fires keys")
    parser.add_argument("--runtime", action="append", default=[], help="only these: CPU, CUDA")
    parser.add_argument("--no-pipeline", action="store_true", help="skip the pipeline comparison")
    args = parser.parse_args(argv)
    args.argv = list(sys.argv[1:] if argv is None else argv)  # for the report
    try:
        report = run(args)
    except (ValueError, taskengine.TaskError) as error:
        print(f"envi-run: {error}", file=sys.stderr)
        return 2
    out = Path(args.out) / REPORT
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    summary = {
        fire: {
            rt: {
                k: run_entry.get("vs_reference", {}).get(k, run_entry.get("error"))
                for k in ("max_abs_p", "class_flips")
            }
            for rt, run_entry in entry["runs"].items()
        }
        for fire, entry in report["fires"].items()
    }
    print(json.dumps({"passed": report["passed"], "checks": report["checks"], "fires": summary}))
    print(f"report: {out}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
