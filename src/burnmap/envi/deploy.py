"""Install the ENVI tool "AgniLine Burn Perimeter" (docs/ENVI_TOOL.md) for the current user.

    uv run python -m burnmap.envi.deploy [--model PATH.envi.onnx] [--custom-code DIR]
        [--extensions DIR] [--idl PATH] [--source] [--dry-run] [--uninstall]

No administrator rights are needed. The default folders are the ENVI user folders
`%USERPROFILE%/.idl/envi/custom_code<a>_<b>` and `extensions<a>_<b>`: the highest ENVI version
`<a>_<b>` that has both folders on disk. A missing folder is an error.

What the command writes:

- `<custom_code>/burnmap/`: the task `burnmap_perimeter.task` (the template filled from the
  configs, below); the IDL SAVE file `burnmap_perimeter.sav` with every routine of
  `envi_task/burnmap_perimeter.pro` (one SAVE file for each `.pro` file other than the Toolbox
  extension); every other `*.task` and `*.style` file as is; the Python helper `burnmap_envi.py`;
  `burnmap_envi.json` (below); with `--model`, a copy of the `.envi.onnx`; and the manifest
  `burnmap_deploy_manifest.json` (SHA-256 of every file written).
  The model: `--model` must name a file of envi_v1.yaml `tool.models` (the file name must be equal;
  the folder can be any folder). The MODEL drop-down of the task lists these models. A deploy
  without `--model` keeps each listed model file that an earlier deploy installed (its SHA-256
  must equal the manifest); the new manifest lists it again. The deploy prints each listed model
  that is not installed. The model of `--model` and each kept model must have, in the ENVI
  metadata that ConfigureOnnxModel wrote into the file (metadata_props `envi_metadata`, read with
  ONNX Runtime as `burnmap.envi.run` reads the embedded scripts), `image_width` = `image_height` =
  `tile_px` and `tile_overlap` = `tile_overlap_px` of `burnmap_envi.json` (`check_model_tiles`):
  the routine pads the model input for these values (tile pad, below), and with another tile or
  overlap ENVI would tile the padded raster with another rule and the run would still succeed.
- `<extensions>/burnmap_perimeter_ui.sav`: the Toolbox extension, filled in (display name,
  Toolbox path, task name, file names) and then saved. The extension finds the task folder when
  it runs; no install path is written into it. It also holds the field callback of the dialog
  (`CALLBACK_FUNCTION` in the style: it fills the QA field after a raster or product pick); the
  deploy checks that each callback of the style is a function of the extension.

IDL SAVE files: ENVI runs a SAVE file also with a runtime licence, and the source stays here. The
build runs IDL headless (`idl -quiet -e`) in a temporary folder, never in the repository. It
compiles each `.pro` file, checks that every routine that the file defines was compiled from that
file, saves exactly these routines, and reads the SAVE file back with IDL_Savefile. IDL gives no
exit code for an error under `-e`, so the build reads the IDL output: every IDL message other
than "% Compiled module" and "% Loaded DLM" is an error. The IDL executable comes from `--idl`,
else the environment variable BURNMAP_IDL, else the newest NV5 install (the folders of
`taskengine.INSTALL_PATTERNS`). `--source` installs the `.pro` files instead (for development:
ENVI then compiles them, which needs an ENVI + IDL licence).

`burnmap_envi.json` holds the values the helper reads (`check_config` in
`envi_task/burnmap_envi.py`; ENVI's Python has no YAML reader): `dates` and `roles`
(train_v1.yaml `input.order`, data_v1.yaml `bands`); `products` (the products of the tool
`hls_s30`, `s2l2a` and `hls_l30` in config order, the PRODUCT drop-down list, each with `label`,
`family`, `band_names`, `boa_offset` ("auto" or a DN offset of the preprocessor) and `qa` ("scl"
or "fmask"); the helper detects the input kind, the DN offset of "auto" and the QA raster),
`default_product`, `models` (in config order: `label`, `file`), `default_model`,
`perimeter_decimals`, `wavelength_um`, `dn_nodata_out`, `qa_fill`, `offset_rule`
(`no_offset_max_dn`, `offset_range_dn`, `date_check` as "yyyy-mm-dd"), `reflectance_p99_max`,
`reproject` (`subgrid_k`, `densify_points`) and `advanced` (`boa_offsets`, `cloud_masks`,
`tile_blends`, `save_model_input`) (envi_v1.yaml `tool`); `s2l2a_offset` (`offset_dn` and
`baseline`: data_v1.yaml `s2l2a.offset_dn` and `offset_baseline`); `reflectance_scale`
(data_v1.yaml `conventions.reflectance.scale`); `qa_rules` (data_v1.yaml `s2l2a.scl_invalid` and
the `hls` Fmask rules: `fmask_fill`, `fmask_bits`, `fmask_invalid_bits`,
`fmask_invalid_aerosol_level`);
`output` (envi_v1.yaml `output`: `class_nodata`, and `p_burned_nodata` as `probability_nodata`;
`band_names` of the classification and the probability; `probability_colormap` and, from it with
matplotlib, `probability_color_table`, the 256 [red, green, blue] entries (0 to 255) of the ENVI
colour table of the probability (`color_table`); `probability_stretch`, [low, high] of its ENVI
default stretch (p, unitless); `producer`, the producer item of the output metadata);
`res_m` (data_v1.yaml `grid.res_m`, metres); `utm` (the WGS 84 / UTM north codes from data_v1.yaml
`conventions.utm_epsg_base`, with the transverse Mercator parameters of each code, the EPSG code
of its map projection `conversion_code` and its OGC WKT 1 definition `wkt`, read from its EPSG
definition with pyproj); `wgs84_wkt` (the OGC WKT 1 of
EPSG:4326, pyproj; the GeoPackage needs a 4326 row); `gpkg` (the perimeter GeoPackage: layer
name, fid and geometry columns, geometry type and fields, see GPKG_LAYER); `ellipsoid` (WGS 84,
EPSG:4326, pyproj);
`cog` (data_v1.yaml `cog`: compression, block size, overview resampling `label` for the
classification and `reflectance` for the probability, a continuous value); `dn_nodata`,
`dn_offsets` and `cloud_masks` (the ENVI preprocessor constants, as
`burnmap.train.export.envi_constants` makes them); `cloud_mask_no_qa` (the rule of a date without a
QA raster); `threshold` and `evaluator` (train_v1.yaml, the clean-up keys of
`burnmap.train.evaluate.postprocess`, and `simplify_m`, the Douglas-Peucker tolerance of the
perimeter in metres); `classify` (envi_v1.yaml: CUDA device, ENHANCE_DISPLAY and
VISUAL_RGB); `class_names` and `class_colors` (envi_v1.yaml `model`); `revision`; `tile_px` and
`tile_overlap_px` (`tile_settings`: the model tile T, train_v1.yaml `export.input_shape[2]`, which
must equal `input_shape[3]` and `selection.tile_px`, and the tile overlap m,
`selection.margin_px`, in pixels; the IMAGE_WIDTH, IMAGE_HEIGHT and TILE_OVERLAP that
`burnmap.envi.run.configure_parameters` gives ConfigureOnnxModel); `tile_blend` (`method` and
`shift_px` of configs/inference_v1.yaml `tile_blend`, `--inference-config`, checked with
`burnmap.train.tiling.check_blend`; `tile_blend`): method c2e makes the routine run the model
twice and blend the passes, method none runs one pass.

Tile pad. The routine pads its 14-band stack at the bottom and the right before
DeepLearningPixelClassification (helper `tile_pad`) and crops the class activations back to the
grid before the clean-up, so that ENVI tiles the original pixels as `burnmap.train.tiling` does.
The tile pad needs the stride S = T - 2m to be at least m (T >= 3m), and T = S + 2m with
`selection.stride_px`; deploy refuses other values. With the tile blend c2e, S must also be even
(the second model pass is shifted by S / 2; `tile_blend`).

The interface of the IDL routine `burnmap_perimeter` (checked by loading the rendered task in
ENVI 6.3 headless): its keywords are the parameter names, except the three output objects, whose
keywords are OUTPUT_CLASSIFICATION_OBJ, OUTPUT_PROBABILITY_OBJ and OUTPUT_PERIMETER_OBJ (IDL
takes a keyword abbreviation, so no keyword may start another one). The base class
ENVIAbortableTaskFromProcedure (progress and Cancel, as ENVI's Deep Learning tasks) also needs the
keyword ABORTABLE. PRE_PRODUCT and POST_PRODUCT show the product labels, with the label of
`default_product` as the default; MODEL shows the model labels, with the label of `default_model`
as the default. ENVI passes the key (a key of `tool.products` or `tool.models`) to the routine. A
script that runs the task must set the label: ENVI refuses the key ("Value not found in
CHOICE_LIST", ENVI 6.3 headless). The task template fills `@...@` placeholders: a whole value
(`@PRODUCTS@` and `@MODELS@`, the choice lists) or text inside a string (the descriptions get the
grid size, the class names, the nodata values, the decimals, the simplification tolerance, the UTM
codes, the product notes and the GeoPackage layer from the configs).

Install rules. Every file goes to a temporary name in its target folder, is read back (the SHA-256
must equal; a JSON file must parse to the written value) and is then renamed over the target. A
file that is already there is kept when its SHA-256 equals the planned file, and replaced when its
SHA-256 equals the entry of the last manifest or of the journal of an interrupted deploy; any other
file stops the deploy before the first write. The journal `burnmap_deploy_pending.json` lists the
planned files before the first write; the manifest is written last, then the journal is removed.
Files of the last deploy that this deploy does not write are removed. `--uninstall` removes only
the files of the manifest and the journal whose SHA-256 is unchanged; when it keeps no changed
file, it also removes the helper's bytecode (`__pycache__/burnmap_envi.*.pyc`, which ENVI's Python
writes) and the folders that are then empty. `--dry-run` builds the SAVE files in a temporary
folder, prints the deploy plan and writes nothing into the ENVI folders. Exit code 1 on any error
(an OSError gives the path) or a missing source file.
"""

import argparse
import datetime
import functools
import glob
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import onnxruntime as ort
from pyproj import CRS
from pyproj.enums import WktVersion

from burnmap.config import load_config
from burnmap.envi import taskengine
from burnmap.train import export, tiling

REPO = Path(__file__).resolve().parents[3]
SOURCE_DIR = REPO / "envi_task"
ENVI_CONFIG = REPO / "configs" / "envi_v1.yaml"
DATA_CONFIG = REPO / "configs" / "data_v1.yaml"
TRAIN_CONFIG = REPO / "configs" / "train_v1.yaml"
INFERENCE_CONFIG = REPO / "configs" / "inference_v1.yaml"  # tile_blend

TASK_TEMPLATE = "burnmap_perimeter.task"
STYLE = "burnmap_perimeter.style"
TASK_PRO = "burnmap_perimeter.pro"
UI_TEMPLATE = "burnmap_perimeter_ui.pro"
HELPER = "burnmap_envi.py"
HELPER_CONFIG = "burnmap_envi.json"
MANIFEST = "burnmap_deploy_manifest.json"
PENDING = "burnmap_deploy_pending.json"  # the journal of a deploy that has not ended
REQUIRED = (TASK_TEMPLATE, STYLE, TASK_PRO, UI_TEMPLATE, HELPER)
INSTALL_SUBDIR = "burnmap"  # <custom_code>/burnmap/ (docs/ENVI_TOOL.md, Install)
PY_CACHE = "__pycache__"  # ENVI's Python writes the helper's bytecode here (removed by uninstall)
MODEL_SUFFIX = ".envi.onnx"
# The ENVI metadata of a .envi.onnx: the metadata_props key that ConfigureOnnxModel writes (a JSON
# object; ENVI 6.3 + Deep Learning Runtime 4.0.1), and its tile and overlap keys (pixels).
# ENVIDeepLearningOnnxModel gives the same values as IMAGE_WIDTH, IMAGE_HEIGHT and TILE_OVERLAP
# (ENVI 6.3 headless).
ENVI_METADATA_KEY = "envi_metadata"
ENVI_TILE_KEYS = ("image_width", "image_height")
ENVI_OVERLAP_KEY = "tile_overlap"
CPU_PROVIDER = "CPUExecutionProvider"
PRO_SUFFIX = ".pro"
SAV_SUFFIX = ".sav"
TMP_SUFFIX = ".tmp"  # temporary files during the write; ENVI reads only .pro and .sav files
JSON_SUFFIXES = (".json", ".task", ".style")
PRODUCT_PARAMS = ("PRE_PRODUCT", "POST_PRODUCT")  # the parameters with the product choice list
MODEL_PARAMS = ("MODEL",)  # the parameter with the model choice list (tool.models)
# The Advanced options with a choice list (envi_v1.yaml tool.advanced).
ADVANCED_CHOICE_PARAMS = {
    "PRE_BOA_OFFSET": ("@BOA_OFFSETS@", "@DEFAULT_BOA_OFFSET@"),
    "POST_BOA_OFFSET": ("@BOA_OFFSETS@", "@DEFAULT_BOA_OFFSET@"),
    "CLOUD_MASK": ("@CLOUD_MASKS@", "@DEFAULT_CLOUD_MASK@"),
    "TILE_BLEND": ("@TILE_BLENDS@", "@DEFAULT_TILE_BLEND@"),
}
# Task parameter -> (choice list placeholder, default placeholder). render_task checks each.
CHOICE_PARAMS = {
    **{name: ("@PRODUCTS@", "@DEFAULT_PRODUCT@") for name in PRODUCT_PARAMS},
    **{name: ("@MODELS@", "@DEFAULT_MODEL@") for name in MODEL_PARAMS},
    **ADVANCED_CHOICE_PARAMS,
}
# The style key of a field callback (ENVI's own styles use it on ENVIRaster_UI and IDLDropList_UI,
# for example SpectralIndex.style). Each callback must be a function of the Toolbox extension
# (UI_TEMPLATE): ENVI restores burnmap_perimeter_ui.sav when it starts, so the function is there
# when the dialog opens (style_callbacks, build_plan).
CALLBACK_KEY = "CALLBACK_FUNCTION"
# docs/ENVI_TOOL.md, Inputs: a date without a QA raster gets the brightness rule.
NO_QA_CLOUD_MASK = "brightness"
# The products of tool.products (the helper's _PRODUCT_KINDS) and what each takes, for the
# product notes of the task descriptions. Facts of the tool, not values of the processing; the DN
# offset and the QA type of each product come from the config (product_notes).
PRODUCT_NOTES = {
    "hls_s30": "the HLS v2.0 S30 files (HLS.S30.<tile>.<time>.v2.0.<band>.tif)",
    "s2l2a": (
        "a Sentinel-2 L2A product opened by MTD_MSIL2A.xml, its band files, a stack with the "
        "product items, the GeoChallenge GeoTIFFs, or Sentinel-2 L2A reflectance (for example "
        "from Radiometric Calibration); not Level-1C"
    ),
    "hls_l30": (
        "the HLS v2.0 L30 files only (Landsat 8 and 9); not Landsat Collection 2 Level-2, not "
        "Landsat 4 to 7"
    ),
}
PRODUCT_KEYS = ("label", "family", "band_names", "boa_offset", "qa")
OFFSET_AUTO = "auto"  # tool.products.<key>.boa_offset: the tool finds the offset
QA_TYPES = ("scl", "fmask")  # tool.products.<key>.qa: the QA layer type of the product
QA_NAMES = {"scl": "SCL", "fmask": "Fmask"}  # the names of the QA layer types in the texts
ADVANCED_KEYS = ("boa_offsets", "cloud_masks", "tile_blends", "save_model_input")
FMASK_RULE_KEYS = ("fmask_fill", "fmask_bits", "fmask_invalid_bits", "fmask_invalid_aerosol_level")
# The perimeter GeoPackage (OUTPUT_PERIMETER_URI, GeoPackage 1.4), written by the helper. These
# are names of a file format, not values of the processing. The layer name is the name of the
# perimeter layers of the pipeline (burnmap.data.examples.PERIMETER_LAYER, a code constant, and
# burnmap.data.field_test). The ONNX scoring (burnmap.train.onnx_eval --perimeters) gives no layer
# name, so GDAL takes the file stem there. The fid and geometry columns are the names that GDAL's
# GPKG driver writes (pyogrio). The fields are the GeoJSON properties of the helper
# (write_perimeter) with their SQLite types: one Polygon feature for each burned region, as in
# the GeoJSON file.
GPKG_LAYER = "perimeter"
GPKG_FID_COLUMN = "fid"
GPKG_GEOMETRY_COLUMN = "geom"
GPKG_GEOMETRY_TYPE = "POLYGON"
GPKG_FIELDS = (("class_name", "TEXT"), ("area_m2", "REAL"), ("pixels", "INTEGER"))
# The keys of the train_v1.yaml evaluator that evaluate.postprocess reads (majority filter,
# small components and holes), and the key of the Douglas-Peucker tolerance of the perimeter
# (evaluate.polygonize; metres, a float).
EVALUATOR_KEYS = ("majority_window_px", "majority_min", "min_component_px", "connectivity")
SIMPLIFY_KEY = "simplify_m"
CLASSIFY_KEYS = ("cuda_device_id", "enhance_display", "visual_rgb")
PLACEHOLDER = re.compile(r"@[A-Z_]+@")
# A placeholder that the templates must not use any more, with the reason.
REMOVED_PLACEHOLDERS = {
    "@TASK_DIR@": "the extension must find the task folder when it runs (no install path)",
}
USER_ENVI_DIR = Path(".idl") / "envi"
CUSTOM_CODE_DIR = re.compile(r"^custom_code(\d+)_(\d+)$")
EXTENSIONS_DIR = "extensions{0}_{1}"
FOLDERS = ("custom_code", "extensions")  # manifest keys of the two install folders

# WGS 84 / UTM north: zones 1 to 60, EPSG code = conventions.utm_epsg_base + zone. These are
# facts of the UTM system and of the EPSG registry, not parameters.
UTM_ZONES = 60
GEOGRAPHIC_EPSG = 4326  # WGS 84 longitude and latitude (RFC 7946)
TM_METHOD_CODE = "9807"  # EPSG method: Transverse Mercator
CONVERSION_AUTHORITY = "EPSG"  # the authority of the conversion code of each zone
# EPSG parameter codes of the transverse Mercator projection -> burnmap_envi.json keys.
TM_LATITUDE_OF_ORIGIN = 8801
TM_PARAMETERS = {
    8802: "central_meridian_deg",
    8805: "scale_factor",
    8806: "false_easting_m",
    8807: "false_northing_m",
}
# The unit category of each parameter (pyproj Param.unit_category).
TM_UNIT_CATEGORIES = {8801: "angular", 8802: "angular", 8805: "scale", 8806: "linear"}
TM_UNIT_CATEGORIES[8807] = "linear"
TIFF_TILE_MULTIPLE = 16  # TIFF 6.0: a tile width and height is a multiple of 16
# The two raster outputs of the tool (the keys of envi_v1.yaml output.band_names).
OUTPUT_RASTERS = ("classification", "probability")
# ENVI header (.hdr) facts (observed in ENVI 6.3): a colour table has 256 RGB entries
# (768 values); a list value {a, b} splits at each comma, and a brace ends or starts a value, so
# a band name (one list item) must hold no comma, no brace and no control character.
ENVI_COLOR_TABLE_ENTRIES = 256
HDR_LIST_FORBIDDEN = re.compile(r"[,{}\x00-\x1f\x7f]")
CONTROL_CHARACTER = re.compile(r"[\x00-\x1f\x7f]")
MAX_DECIMALS = 15  # a double holds about 15 significant decimal digits

# IDL SAVE build.
IDL_ENV = "BURNMAP_IDL"
IDL_PATTERNS = {
    platform: pattern.replace("taskengine", "idl")
    for platform, pattern in taskengine.INSTALL_PATTERNS.items()
}
# A guard against an IDL process that does not end (the build takes about 2 s). Not a value of
# the processing.
IDL_TIMEOUT_S = 600
SAV_DRIVER = "burnmap_sav_build"
SAV_DRIVER_ROUTINES = (SAV_DRIVER, "burnmap_sav_source", "burnmap_sav_contents")
SAV_MARK = "BURNMAP_SAV"
IDL_INFO_MESSAGES = ("% Compiled module:", "% Loaded DLM:")  # IDL messages that are not errors
ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
ROUTINE_DEF = re.compile(
    r"^[ \t]*(pro|function)[ \t]+([A-Za-z_][A-Za-z0-9_$]*(?:::[A-Za-z_][A-Za-z0-9_$]*)?)",
    re.IGNORECASE | re.MULTILINE,
)


class DeployError(Exception):
    """A problem the user must fix; nothing more is written."""


# Rendered content -------------------------------------------------------------------------------


def helper_config(
    envi_cfg: Mapping[str, Any],
    data_cfg: Mapping[str, Any],
    train_cfg: Mapping[str, Any],
    inference_cfg: Mapping[str, Any],
    sources: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """The content of `burnmap_envi.json`; raises DeployError when a config value is not usable.

    `dn_nodata` and `dn_offsets` are made as in `export.envi_constants` (the preprocessor of the
    model treats the same DN values as nodata). `inference_cfg`: configs/inference_v1.yaml
    (`tile_blend`, `tile_blend` of the JSON). `sources` maps each config file to its SHA-256
    (provenance only).
    """
    tool = envi_cfg["tool"]
    bands = [str(b) for b in data_cfg["bands"]]
    if len(bands) != int(train_cfg["input"]["bands_per_date"]):
        raise DeployError(f"data_v1.yaml bands {bands} differ from input.bands_per_date")
    dates = [str(d) for d in train_cfg["input"]["order"]]
    if len(dates) != 2 or len(set(dates)) != 2:
        raise DeployError(f"train_v1.yaml input.order must name two dates, got {dates}")
    dn_nodata = sorted({int(data_cfg[p]["dn_nodata"]) for p in export.ENVI_PRODUCTS})
    dn_offsets = sorted({int(data_cfg["s2l2a"]["offset_dn"]), int(data_cfg["local"]["offset_dn"])})
    cloud_masks = list(export.CLOUD_MASKS)
    if NO_QA_CLOUD_MASK not in cloud_masks:
        raise DeployError(f"{NO_QA_CLOUD_MASK!r} is not a preprocessor cloud mask {cloud_masks}")
    products = _check_products(tool["products"], len(bands), dn_offsets, cloud_masks)
    default_product = str(tool["default_product"])
    if default_product not in products:
        raise DeployError(f"tool.default_product {default_product!r} is not in {list(products)}")
    decimals = int(tool["perimeter_decimals"])
    if not 0 <= decimals <= MAX_DECIMALS:
        raise DeployError(f"tool.perimeter_decimals must be 0 to {MAX_DECIMALS}, got {decimals}")
    wavelength_um = {str(k): [float(v) for v in r] for k, r in tool["wavelength_um"].items()}
    if set(wavelength_um) != set(bands):
        raise DeployError(f"tool.wavelength_um roles {sorted(wavelength_um)} differ from {bands}")
    for role, limits in wavelength_um.items():
        if len(limits) != 2 or not 0.0 < limits[0] < limits[1]:
            raise DeployError(f"tool.wavelength_um.{role} must be [low, high] um, got {limits}")
    res_m = float(data_cfg["grid"]["res_m"])
    threshold = float(train_cfg["threshold"])
    if res_m <= 0.0 or not 0.0 < threshold < 1.0:
        raise DeployError(f"grid.res_m {res_m} or threshold {threshold} is out of range")
    evaluator: dict[str, Any] = {k: int(train_cfg["evaluator"][k]) for k in EVALUATOR_KEYS}
    simplify_m = float(train_cfg["evaluator"][SIMPLIFY_KEY])
    if not (math.isfinite(simplify_m) and simplify_m >= 0.0):
        raise DeployError(f"evaluator.{SIMPLIFY_KEY} must be 0 or more metres, got {simplify_m}")
    evaluator[SIMPLIFY_KEY] = simplify_m
    models = _check_models(tool["models"])
    default_model = str(tool["default_model"])
    if default_model not in models:
        raise DeployError(f"tool.default_model {default_model!r} is not in {list(models)}")
    model = envi_cfg["model"]
    class_names = [str(c) for c in model["class_names"]]
    tiles = tile_settings(train_cfg)
    s2l2a_offset = {
        "offset_dn": int(data_cfg["s2l2a"]["offset_dn"]),
        "baseline": float(data_cfg["s2l2a"]["offset_baseline"]),
    }
    if s2l2a_offset["offset_dn"] not in dn_offsets or s2l2a_offset["offset_dn"] == 0:
        raise DeployError(f"data_v1.yaml s2l2a.offset_dn must be a DN offset in {dn_offsets}")
    _check_detection_inputs(data_cfg)
    blend = tile_blend(inference_cfg, train_cfg)
    advanced = _check_advanced(tool["advanced"], dn_offsets, cloud_masks, blend["method"])
    detection = {
        "offset_rule": _check_offset_rule(tool["offset_rule"]),
        "s2l2a_offset": s2l2a_offset,
        "reflectance_p99_max": _positive(tool["reflectance_p99_max"], "tool.reflectance_p99_max"),
        "reflectance_scale": _positive(
            data_cfg["conventions"]["reflectance"]["scale"], "conventions.reflectance.scale"
        ),
        "qa_rules": _qa_rules(data_cfg),
        "reproject": _check_reproject(tool["reproject"]),
        "advanced": advanced,
    }
    return {
        "version": str(envi_cfg["version"]),
        "written_by": "burnmap.envi.deploy",
        "configs": dict(sources or {}),
        "task_name": str(tool["task_name"]),
        "display_name": str(tool["display_name"]),
        "revision": str(tool["revision"]),
        "dates": dates,
        "roles": bands,
        "products": products,
        "default_product": default_product,
        "models": models,
        "default_model": default_model,
        "perimeter_decimals": decimals,
        "wavelength_um": {role: wavelength_um[role] for role in bands},
        "res_m": res_m,
        "dn_nodata": dn_nodata,
        "dn_offsets": dn_offsets,
        "dn_nodata_out": int(tool["dn_nodata_out"]),
        "qa_fill": int(tool["qa_fill"]),
        "cloud_masks": cloud_masks,
        "cloud_mask_no_qa": NO_QA_CLOUD_MASK,
        "threshold": threshold,
        "evaluator": evaluator,
        "classify": {k: envi_cfg["classify"][k] for k in CLASSIFY_KEYS},
        "class_names": class_names,
        "class_colors": [[int(v) for v in rgb] for rgb in model["class_colors"]],
        "tile_px": tiles["tile_px"],
        "tile_overlap_px": tiles["tile_overlap_px"],
        "tile_blend": blend,
        **detection,
        "output": _output(envi_cfg["output"], len(class_names)),
        "utm": utm_zones(int(data_cfg["conventions"]["utm_epsg_base"])),
        "wgs84_wkt": crs_wkt(GEOGRAPHIC_EPSG),
        "gpkg": gpkg_layout(),
        "ellipsoid": wgs84_ellipsoid(),
        "cog": _cog(data_cfg["cog"]),
    }


def tile_settings(train_cfg: Mapping[str, Any]) -> dict[str, int]:
    """`tile_px` and `tile_overlap_px` of `burnmap_envi.json` (pixels); raises DeployError.

    `tile_px` is the model tile T: train_v1.yaml `export.input_shape` [1, bands, T, T], with T =
    `selection.tile_px` = `selection.stride_px` + 2 x `selection.margin_px`. `tile_overlap_px` is
    the overlap m = `selection.margin_px`. These are the IMAGE_WIDTH, IMAGE_HEIGHT and TILE_OVERLAP
    that `burnmap.envi.run.configure_parameters` gives ConfigureOnnxModel, and the values of the
    tile pad of the routine (helper `tile_pad`). The tile pad needs the stride S = T - 2m to be
    at least m (T >= 3m): with S < m it is not exact.
    """
    shape = [int(v) for v in train_cfg["export"]["input_shape"]]
    sel = train_cfg["selection"]
    tile, margin, stride = int(sel["tile_px"]), int(sel["margin_px"]), int(sel["stride_px"])
    if len(shape) != 4 or shape[0] != 1 or shape[2] != tile or shape[3] != tile:
        raise DeployError(
            f"train_v1.yaml export.input_shape {shape} must be [1, bands, tile, tile] with tile = "
            f"selection.tile_px ({tile} px)"
        )
    if margin < 0 or stride < 1 or tile != stride + 2 * margin:
        raise DeployError(
            f"train_v1.yaml selection: tile_px {tile} px must equal stride_px {stride} px + "
            f"2 x margin_px {margin} px, with stride_px >= 1 and margin_px >= 0"
        )
    if stride < margin:
        raise DeployError(
            f"train_v1.yaml selection: tile_px {tile} px must be at least 3 x margin_px {margin} "
            f"px (stride_px {stride} px >= margin_px): the tile pad of the tool needs it"
        )
    return {"tile_px": tile, "tile_overlap_px": margin}


def tile_blend(inference_cfg: Mapping[str, Any], train_cfg: Mapping[str, Any]) -> dict[str, Any]:
    """`tile_blend` of `burnmap_envi.json`: {"method", "shift_px"} of configs/inference_v1.yaml
    `tile_blend`, checked with the pipeline's own rule (`burnmap.train.tiling.check_blend`: method
    none or c2e; for c2e, shift_px = selection.stride_px // 2). The tool also needs an even stride
    for c2e: then the weights a(k) stay strictly between 0 and 1. Raises
    DeployError."""
    try:
        method, shift = tiling.check_blend(inference_cfg["tile_blend"], train_cfg["selection"])
    except (KeyError, TypeError, ValueError) as exc:
        raise DeployError(f"inference_v1.yaml tile_blend: {exc}") from exc
    stride = int(train_cfg["selection"]["stride_px"])
    if method == tiling.BLEND_C2E and stride % 2:
        raise DeployError(
            f"inference_v1.yaml tile_blend c2e: the tool needs an even selection.stride_px, got "
            f"{stride} px"
        )
    return {"method": method, "shift_px": shift}


def envi_model_tiles(path: Path) -> dict[str, int]:
    """The tile and overlap in the ENVI metadata of a `.envi.onnx` (pixels); raises DeployError.

    Returns {"image_width", "image_height", "tile_overlap"}. ConfigureOnnxModel stores them as
    JSON in metadata_props `envi_metadata`. The file is read with ONNX Runtime, as
    `burnmap.envi.run.embedded_scripts_equal` reads the embedded scripts (no graph optimization:
    about 0.2 s for the 489 MB file of AgniLine CNN v1.0.0).
    """
    try:
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        session = ort.InferenceSession(str(path), options, providers=[CPU_PROVIDER])
        props = session.get_modelmeta().custom_metadata_map
    except Exception as exc:  # onnxruntime raises its own exception types
        raise DeployError(f"{path}: ONNX Runtime cannot read the model: {exc}") from exc
    if ENVI_METADATA_KEY not in props:
        raise DeployError(
            f"{path}: no ENVI metadata (metadata_props {ENVI_METADATA_KEY!r}); configure the "
            "model in ENVI with burnmap.envi.run"
        )
    keys = (*ENVI_TILE_KEYS, ENVI_OVERLAP_KEY)
    try:
        metadata = json.loads(props[ENVI_METADATA_KEY])
        values = {key: metadata[key] for key in keys}
        if not all(isinstance(v, int) and not isinstance(v, bool) for v in values.values()):
            raise TypeError(f"not integers: {values}")
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        raise DeployError(
            f"{path}: the ENVI metadata has no integer {', '.join(keys)} ({exc!r})"
        ) from exc
    return values


def check_model_tiles(path: Path, cfg: Mapping[str, Any]) -> None:
    """Raise DeployError when the ENVI metadata of the model at `path` (`envi_model_tiles`) does not
    have the tile `cfg["tile_px"]` x `cfg["tile_px"]` and the overlap `cfg["tile_overlap_px"]`."""
    got = envi_model_tiles(path)
    want = {key: int(cfg["tile_px"]) for key in ENVI_TILE_KEYS}
    want[ENVI_OVERLAP_KEY] = int(cfg["tile_overlap_px"])
    if got != want:
        raise DeployError(
            f"{path}: the model has a tile of {got['image_width']} x {got['image_height']} px and "
            f"a tile overlap of {got[ENVI_OVERLAP_KEY]} px in its ENVI metadata. The tool pads the "
            f"model input for a tile of {cfg['tile_px']} x {cfg['tile_px']} px and an overlap of "
            f"{cfg['tile_overlap_px']} px ({HELPER_CONFIG} tile_px and tile_overlap_px, from "
            "train_v1.yaml). Configure the model again with burnmap.envi.run."
        )


def _check_products(
    products: Mapping[str, Any],
    n_bands: int,
    dn_offsets: Sequence[int],
    cloud_masks: Sequence[str],
) -> dict[str, Any]:
    """The `tool.products` mapping as plain JSON values in config order, checked: one entry per
    product of PRODUCT_NOTES (`hls_s30`, `s2l2a`, `hls_l30`), each with exactly PRODUCT_KEYS: a
    `label` (unique with the keys, case ignored), a `family` (a text; the two dates of a run must
    have one family), `band_names` (one non-empty list of names per role), `boa_offset` ("auto"
    or a DN offset of the preprocessor, `dn_offsets`) and `qa` (a QA type of QA_TYPES that the
    preprocessor takes, `cloud_masks`)."""
    if not products or sorted(products) != sorted(PRODUCT_NOTES):
        raise DeployError(
            f"tool.products must have one entry for each product of the tool "
            f"{list(PRODUCT_NOTES)}, got {list(products or {})}"
        )
    out: dict[str, Any] = {}
    names_seen: dict[str, str] = {}
    for key, product in products.items():
        if not isinstance(product, Mapping) or sorted(product) != sorted(PRODUCT_KEYS):
            found = sorted(product) if isinstance(product, Mapping) else product
            raise DeployError(
                f"tool.products.{key} must have exactly {list(PRODUCT_KEYS)}, got {found}"
            )
        label, family = str(product["label"]), product["family"]
        if not label.strip():
            raise DeployError(f"tool.products.{key}.label is empty")
        for name in {str(key).strip().lower(), label.strip().lower()}:
            if names_seen.setdefault(name, str(key)) != str(key):
                raise DeployError(
                    f"tool.products: {name!r} names the products {names_seen[name]!r} and {key!r} "
                    "(a key or a label, case ignored)"
                )
        if not isinstance(family, str) or not family.strip():
            raise DeployError(f"tool.products.{key}.family must be a text, got {family!r}")
        names = [[str(n) for n in role] for role in product["band_names"]]
        if len(names) != n_bands or not all(names):
            raise DeployError(f"tool.products.{key}.band_names needs {n_bands} non-empty lists")
        offset = product["boa_offset"]
        if offset != OFFSET_AUTO and (
            isinstance(offset, bool) or not isinstance(offset, int) or offset not in dn_offsets
        ):
            raise DeployError(
                f"tool.products.{key}.boa_offset must be {OFFSET_AUTO!r} or a DN offset of "
                f"{sorted(dn_offsets)}, got {offset!r}"
            )
        qa = product["qa"]
        if qa not in QA_TYPES or qa not in cloud_masks:
            raise DeployError(f"tool.products.{key}.qa must be one of {list(QA_TYPES)}, got {qa!r}")
        out[str(key)] = {
            "label": label,
            "family": family,
            "band_names": names,
            "boa_offset": offset,
            "qa": qa,
        }
    return out


def _check_detection_inputs(data_cfg: Mapping[str, Any]) -> None:
    """The data_v1.yaml values that the helper's detection reads must be there (s2l2a offset
    baseline, the SCL and Fmask rules)."""
    for section, keys in (("s2l2a", ("offset_baseline", "scl_invalid")), ("hls", FMASK_RULE_KEYS)):
        missing = [key for key in keys if key not in data_cfg[section]]
        if missing:
            raise DeployError(f"data_v1.yaml {section} has no {missing}")


def _positive(value: Any, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DeployError(f"{what} must be a number, got {value!r}")
    number = float(value)
    if not (math.isfinite(number) and number > 0.0):
        raise DeployError(f"{what} must be positive, got {value!r}")
    return number


def _check_offset_rule(rule: Mapping[str, Any]) -> dict[str, Any]:
    """`tool.offset_rule` as JSON values: no_offset_max_dn < offset_range_dn[0] <=
    offset_range_dn[1] (DN) and date_check, a date (written as "yyyy-mm-dd")."""
    try:
        low_max = float(rule["no_offset_max_dn"])
        band = [float(v) for v in rule["offset_range_dn"]]
        when = rule["date_check"]
    except (KeyError, TypeError, ValueError) as exc:
        raise DeployError(f"tool.offset_rule: {exc!r}") from exc
    if len(band) != 2 or not low_max < band[0] <= band[1]:
        raise DeployError(
            "tool.offset_rule needs no_offset_max_dn < offset_range_dn low <= high, got "
            f"{low_max}, {band}"
        )
    text = when.isoformat() if hasattr(when, "isoformat") else str(when)
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        raise DeployError(f"tool.offset_rule.date_check must be a date yyyy-mm-dd, got {when!r}")
    try:
        datetime.date.fromisoformat(text)
    except ValueError as exc:
        raise DeployError(f"tool.offset_rule.date_check: {exc}") from exc
    return {"no_offset_max_dn": low_max, "offset_range_dn": band, "date_check": text}


def _qa_rules(data_cfg: Mapping[str, Any]) -> dict[str, Any]:
    """The SCL and Fmask rules of data_v1.yaml for the helper's data rule (burnmap.imagery.masks
    without the dilation)."""
    hls = data_cfg["hls"]
    rules = {
        "scl_invalid": [int(v) for v in data_cfg["s2l2a"]["scl_invalid"]],
        "fmask_fill": int(hls["fmask_fill"]),
        "fmask_bits": {str(k): int(v) for k, v in hls["fmask_bits"].items()},
        "fmask_invalid_bits": [str(v) for v in hls["fmask_invalid_bits"]],
        "fmask_invalid_aerosol_level": int(hls["fmask_invalid_aerosol_level"]),
    }
    missing = [b for b in rules["fmask_invalid_bits"] if b not in rules["fmask_bits"]]
    if missing:
        raise DeployError(f"data_v1.yaml hls.fmask_invalid_bits {missing} are not in fmask_bits")
    return rules


def _check_reproject(reproject: Mapping[str, Any]) -> dict[str, int]:
    """`tool.reproject`: subgrid_k >= 1 and densify_points >= 2, integers."""
    out = {}
    for key, minimum in (("subgrid_k", 1), ("densify_points", 2)):
        value = reproject.get(key) if isinstance(reproject, Mapping) else None
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise DeployError(
                f"tool.reproject.{key} must be an integer >= {minimum}, got {value!r}"
            )
        out[key] = value
    return out


def _check_advanced(
    advanced: Mapping[str, Any], dn_offsets: Sequence[int], cloud_masks: list[str], method: str
) -> dict[str, Any]:
    """`tool.advanced` as JSON values, checked: boa_offsets (Automatic first, then the DN offsets
    of the preprocessor), cloud_masks ({label: null for Automatic, first; then preprocessor
    rules}), tile_blends ({label: tile blend method}, with a label for the method of
    inference_v1.yaml) and save_model_input (a bool). Labels are unique texts (case ignored)."""
    if not isinstance(advanced, Mapping) or sorted(advanced) != sorted(ADVANCED_KEYS):
        raise DeployError(f"tool.advanced must have exactly {list(ADVANCED_KEYS)}")
    offsets = [str(v) for v in advanced["boa_offsets"]]
    try:
        values = sorted(int(v) for v in offsets[1:])
    except ValueError as exc:
        raise DeployError(f"tool.advanced.boa_offsets after the first must be DN: {exc}") from exc
    if len(offsets) < 2 or values != sorted(dn_offsets):
        raise DeployError(f"tool.advanced.boa_offsets must be Automatic, then {sorted(dn_offsets)}")
    masks = dict(advanced["cloud_masks"])
    rules = list(masks.values())
    if not rules or rules[0] is not None or any(r not in cloud_masks for r in rules[1:]):
        raise DeployError(
            f"tool.advanced.cloud_masks must map Automatic (first, null), then rules {cloud_masks}"
        )
    blends = {str(k): str(v) for k, v in dict(advanced["tile_blends"]).items()}
    if any(v not in tiling.BLEND_METHODS for v in blends.values()) or method not in blends.values():
        raise DeployError(
            f"tool.advanced.tile_blends must map labels to {list(tiling.BLEND_METHODS)}, with a "
            f"label for {method!r} (inference_v1.yaml tile_blend.method)"
        )
    if not isinstance(advanced["save_model_input"], bool):
        raise DeployError("tool.advanced.save_model_input must be true or false")
    for name, labels in (("boa_offsets", offsets), ("cloud_masks", masks), ("tile_blends", blends)):
        texts = [str(label).strip().lower() for label in labels]
        if not all(texts) or len(set(texts)) != len(texts):
            raise DeployError(f"tool.advanced.{name}: each label must be a text, used once")
    return {
        "boa_offsets": offsets,
        "cloud_masks": {str(k): (None if v is None else str(v)) for k, v in masks.items()},
        "tile_blends": blends,
        "save_model_input": advanced["save_model_input"],
    }


def _check_models(models: Mapping[str, Any]) -> dict[str, Any]:
    """The `tool.models` mapping (key -> label, file) as plain JSON values in config order, checked.

    `file` is a plain file name `<name>.envi.onnx` (no folder): the task routine opens it in the
    task folder when it runs, so no install path goes into a file. The helper (model_entry)
    takes a key or a label and ignores the case, so each key and each label names one model only
    (case-insensitive). Files are unique, also case-insensitive (Windows file names).
    """
    if not models:
        raise DeployError("tool.models is empty")
    out: dict[str, Any] = {}
    for key, entry in models.items():
        if not isinstance(entry, Mapping) or "label" not in entry or "file" not in entry:
            raise DeployError(f"tool.models.{key} needs a label and a file")
        label, file = str(entry["label"]).strip(), str(entry["file"])
        if not label:
            raise DeployError(f"tool.models.{key}.label is empty")
        stem = file[: -len(MODEL_SUFFIX)] if file.endswith(MODEL_SUFFIX) else ""
        if not stem or any(c in file for c in '/\\:*?"<>|') or file != Path(file).name:
            raise DeployError(
                f"tool.models.{key}.file must be a plain file name <name>{MODEL_SUFFIX} "
                f"(no folder), got {file!r}"
            )
        out[str(key)] = {"label": label, "file": file}
    names: dict[str, str] = {}  # key or label, lower case -> model key
    files: dict[str, str] = {}
    for key, entry in out.items():
        for name in {key.strip().lower(), entry["label"].lower()}:
            if names.setdefault(name, key) != key:
                raise DeployError(
                    f"tool.models: {name!r} names the models {names[name]!r} and {key!r} "
                    "(a key or a label, case ignored)"
                )
        other = files.setdefault(entry["file"].lower(), key)
        if other != key:
            raise DeployError(
                f"tool.models: the file {entry['file']!r} is used by {other!r} and {key!r}"
            )
    return out


def _output(output: Mapping[str, Any], n_classes: int) -> dict[str, Any]:
    """The values of the tool outputs (envi_v1.yaml `output`), checked: the nodata values, the
    band names, the colour table and the default stretch of the probability, the producer."""
    class_nodata = int(output["class_nodata"])
    probability_nodata = float(output["p_burned_nodata"])
    if not 0 <= class_nodata <= 255 or class_nodata < n_classes:  # uint8, not a class value
        raise DeployError(
            f"output.class_nodata {class_nodata} must be a byte value above the class values "
            f"0 to {n_classes - 1}"
        )
    if not math.isfinite(probability_nodata) or 0.0 <= probability_nodata <= 1.0:
        raise DeployError(f"output.p_burned_nodata {probability_nodata} must be outside [0, 1]")
    names = output["band_names"]
    if not isinstance(names, Mapping) or set(names) != set(OUTPUT_RASTERS):
        raise DeployError(f"output.band_names must name the rasters {list(OUTPUT_RASTERS)}")
    band_names = {kind: str(names[kind]) for kind in OUTPUT_RASTERS}
    for kind, name in band_names.items():
        if not name.strip() or HDR_LIST_FORBIDDEN.search(name):
            raise DeployError(
                f"output.band_names.{kind} {name!r} must be a text without a comma, a brace or a "
                "control character (an ENVI header list item)"
            )
    try:
        stretch = [float(v) for v in output["probability_stretch"]]
    except (TypeError, ValueError) as exc:
        raise DeployError(f"output.probability_stretch must be [low, high]: {exc}") from exc
    if len(stretch) != 2 or not all(map(math.isfinite, stretch)) or not stretch[0] < stretch[1]:
        raise DeployError(f"output.probability_stretch {stretch} must be [low, high], low < high")
    producer = str(output["producer"])
    if not producer.strip() or CONTROL_CHARACTER.search(producer):
        raise DeployError(f"output.producer {producer!r} must be one line of text")
    colormap = str(output["probability_colormap"])
    return {
        "class_nodata": class_nodata,
        "probability_nodata": probability_nodata,
        "band_names": band_names,
        "probability_colormap": colormap,
        "probability_color_table": color_table(colormap),
        "probability_stretch": stretch,
        "producer": producer,
    }


def color_table(name: str) -> list[list[int]]:
    """The ENVI colour table of the matplotlib colormap `name`: ENVI_COLOR_TABLE_ENTRIES (256)
    [red, green, blue] values 0 to 255, from the colormap at 256 equally spaced positions of
    [0, 1], rounded as matplotlib.colors.to_hex rounds (round(255 x value)). Raises DeployError
    for a name that matplotlib does not have."""
    try:
        colormap = matplotlib.colormaps[name]
    except KeyError as exc:
        raise DeployError(
            f"output.probability_colormap {name!r} is not a matplotlib colormap"
        ) from exc
    rgba = colormap(np.linspace(0.0, 1.0, ENVI_COLOR_TABLE_ENTRIES))
    return [[round(float(v) * 255) for v in color[:3]] for color in rgba]


def _output_summary(output: Mapping[str, Any]) -> dict[str, Any]:
    """`output` of burnmap_envi.json for the deploy report: the colour table as its size."""
    summary = dict(output)
    table = summary.pop("probability_color_table")
    summary["probability_color_table"] = f"{len(table)} RGB entries"
    return summary


def _cog(cog: Mapping[str, Any]) -> dict[str, Any]:
    """The COG settings of the tool outputs (data_v1.yaml `cog`), checked."""
    blocksize = int(cog["blocksize"])
    if blocksize <= 0 or blocksize % TIFF_TILE_MULTIPLE:
        raise DeployError(f"cog.blocksize {blocksize} must be a positive multiple of 16")
    resampling = cog["overview_resampling"]
    return {
        "compress": str(cog["compress"]),
        "blocksize": blocksize,
        # The classification holds class values; the probability is a continuous value.
        "overview_resampling": {
            "classification": str(resampling["label"]),
            "probability": str(resampling["reflectance"]),
        },
    }


def wgs84_ellipsoid() -> dict[str, Any]:
    """The WGS 84 ellipsoid of EPSG:4326 (pyproj): name, semi-major axis (m), 1/f."""
    ellipsoid = CRS.from_epsg(GEOGRAPHIC_EPSG).ellipsoid
    return {
        "name": str(ellipsoid.name),
        "semi_major_m": float(ellipsoid.semi_major_metre),
        "inverse_flattening": float(ellipsoid.inverse_flattening),
    }


def crs_wkt(code: int, crs: CRS | None = None) -> str:
    """The OGC WKT 1 definition of EPSG:`code` (pyproj, GDAL form, one line).

    The helper writes it into the `definition` column of the GeoPackage table
    gpkg_spatial_ref_sys, as GDAL does. The text must name the code: AUTHORITY["EPSG","<code>"].
    """
    try:
        crs = CRS.from_epsg(code) if crs is None else crs
        wkt = crs.to_wkt(WktVersion.WKT1_GDAL)
    except Exception as exc:  # pyproj.exceptions.CRSError
        raise DeployError(f"EPSG:{code}: no OGC WKT 1 definition: {exc}") from exc
    if not wkt or "\n" in wkt or not wkt.endswith(f'AUTHORITY["EPSG","{code}"]]'):
        raise DeployError(f"EPSG:{code}: the OGC WKT 1 definition does not name the code: {wkt!r}")
    return wkt


def gpkg_layout() -> dict[str, Any]:
    """The layout of the perimeter GeoPackage (burnmap_envi.json `gpkg`, see GPKG_LAYER)."""
    return {
        "layer": GPKG_LAYER,
        "fid_column": GPKG_FID_COLUMN,
        "geometry_column": GPKG_GEOMETRY_COLUMN,
        "geometry_type": GPKG_GEOMETRY_TYPE,
        "fields": [{"name": name, "type": sql_type} for name, sql_type in GPKG_FIELDS],
    }


def utm_zones(base: int) -> dict[str, Any]:
    """The WGS 84 / UTM north codes base + 1 to base + 60 and their projection parameters.

    The parameters come from the EPSG definition of each code (pyproj): central meridian in
    degrees, scale factor (unitless), false easting and false northing in metres, and `wkt`, the
    OGC WKT 1 definition (crs_wkt), and `conversion_code`, the EPSG code of the map projection
    of the zone (16000 + zone; the GeoTIFF ProjectionGeoKey). Each code must be a transverse
    Mercator projection on the
    WGS 84 ellipsoid with latitude of origin 0, named "WGS 84 / UTM zone <z>N", with easting and
    northing axes in metres.
    """
    wgs84 = wgs84_ellipsoid()
    zones: dict[str, Any] = {}
    conversions: dict[int, int] = {}  # conversion code -> zone code
    for zone in range(1, UTM_ZONES + 1):
        code = base + zone
        try:
            crs = CRS.from_epsg(code)
        except Exception as exc:  # pyproj.exceptions.CRSError
            raise DeployError(f"conventions.utm_epsg_base {base}: EPSG:{code}: {exc}") from exc
        name = f"WGS 84 / UTM zone {zone}N"
        operation = crs.coordinate_operation
        if crs.name != name or operation is None or operation.method_code != TM_METHOD_CODE:
            raise DeployError(
                f"conventions.utm_epsg_base {base}: EPSG:{code} is {crs.name!r}, not {name!r} "
                "(transverse Mercator)"
            )
        ellipsoid = crs.ellipsoid
        if (
            ellipsoid is None
            or float(ellipsoid.semi_major_metre) != wgs84["semi_major_m"]
            or float(ellipsoid.inverse_flattening) != wgs84["inverse_flattening"]
        ):
            raise DeployError(f"EPSG:{code} does not use the WGS 84 ellipsoid")
        axes = [(a.direction, a.unit_name) for a in crs.axis_info]
        if axes != [("east", "metre"), ("north", "metre")]:
            raise DeployError(f"EPSG:{code} axes {axes} are not easting, northing in metres")
        values = _tm_parameters(code, operation.params)
        if values.pop("latitude_of_origin_deg") != 0.0:
            raise DeployError(f"EPSG:{code}: the latitude of origin is not 0")
        conversion = _conversion_code(code, operation)
        if conversion in conversions:
            raise DeployError(f"EPSG:{code} has the conversion of EPSG:{conversions[conversion]}")
        conversions[conversion] = code
        zones[str(code)] = {**values, "conversion_code": conversion, "wkt": crs_wkt(code, crs)}
    return {"epsg_min": base + 1, "epsg_max": base + UTM_ZONES, "zones": zones}


def _conversion_code(code: int, operation: Any) -> int:
    """The EPSG code of the map projection (conversion) of EPSG:`code` (pyproj), for example
    16017 for UTM zone 17N. A GeoTIFF without a projected CRS code gives it in ProjectionGeoKey;
    the helper compares the two (epsg_from_geotiff)."""
    ident = operation.to_json_dict().get("id") or {}
    if ident.get("authority") != CONVERSION_AUTHORITY or not isinstance(ident.get("code"), int):
        raise DeployError(f"EPSG:{code}: its conversion {operation.name!r} has no EPSG code")
    return int(ident["code"])


def _tm_parameters(code: int, params: Sequence[Any]) -> dict[str, float]:
    """Transverse Mercator parameters in degrees, metres and unitless from pyproj Params."""
    by_code = {int(p.code): p for p in params if p.auth_name == "EPSG"}
    keys = {TM_LATITUDE_OF_ORIGIN: "latitude_of_origin_deg", **TM_PARAMETERS}
    missing = sorted(set(keys) - set(by_code))
    if missing:
        raise DeployError(f"EPSG:{code}: no projection parameter with the EPSG codes {missing}")
    out: dict[str, float] = {}
    for param_code, key in keys.items():
        param = by_code[param_code]
        if param.unit_category != TM_UNIT_CATEGORIES[param_code]:
            raise DeployError(f"EPSG:{code}: parameter {param.name} has the unit {param.unit_name}")
        value = float(param.value)
        if param.unit_category == "angular" and param.unit_name != "degree":
            value = math.degrees(value * float(param.unit_conversion_factor))  # via radians
        elif param.unit_category != "angular":
            value *= float(param.unit_conversion_factor)  # metres, or unitless
        out[key] = value
    return out


def product_choices(products: Mapping[str, Any]) -> dict[str, str]:
    """The task choice list of a product parameter: label shown in ENVI -> product key."""
    return {str(p["label"]): str(key) for key, p in products.items()}


def model_choices(models: Mapping[str, Any]) -> dict[str, str]:
    """The task choice list of MODEL: label shown in ENVI -> model key (`tool.models`)."""
    return {str(m["label"]): str(key) for key, m in models.items()}


def product_notes(products: Mapping[str, Any]) -> str:
    """One sentence per product for the product descriptions: its label, what it takes
    (PRODUCT_NOTES), its DN offset ("auto": the task finds it) and its QA layer type (config)."""
    notes = []
    for key, p in products.items():
        offset = p["boa_offset"]
        offset_text = "found by the task" if offset == OFFSET_AUTO else _text(offset)
        notes.append(
            f"{p['label']}: {PRODUCT_NOTES[key]}. DN offset: {offset_text}. QA layer: "
            f"{QA_NAMES[p['qa']]}."
        )
    return " ".join(notes)


def _labels_text(labels: Sequence[str], word: str = "and") -> str:
    """ "A", "A and B", "A, B and C" (or with `word` "or")."""
    labels = [str(label) for label in labels]
    if len(labels) < 2:
        return "".join(labels)
    return f"{', '.join(labels[:-1])} {word} {labels[-1]}"


def product_texts(products: Mapping[str, Any]) -> dict[str, str]:
    """The text placeholders of the product descriptions, from the config (labels, families, DN
    offsets and QA types of `tool.products`): @PRODUCT_LABELS@ (the labels in list order),
    @PRODUCT_GROUPS@ (the products that two dates can have, by family), @PRODUCT_QA@ (the QA
    layer type of each product), @FIXED_OFFSETS@ (the products with a fixed DN offset) and
    @AUTO_OFFSET_PRODUCTS@ (the products whose DN offset the task finds). Raises DeployError
    when a text would be empty."""
    entries = list(products.values())
    families: dict[str, list[str]] = {}
    qa: dict[str, list[str]] = {}
    fixed: dict[str, list[str]] = {}
    auto: list[str] = []
    for entry in entries:
        label = str(entry["label"])
        families.setdefault(str(entry["family"]), []).append(label)
        qa.setdefault(str(entry["qa"]), []).append(label)
        if entry["boa_offset"] == OFFSET_AUTO:
            auto.append(label)
        else:
            fixed.setdefault(_text(entry["boa_offset"]), []).append(label)
    groups = [
        f"{_labels_text(labels)} in any mix" if len(labels) > 1 else f"{labels[0]} on both dates"
        for labels in families.values()
    ]
    texts = {
        "@PRODUCT_LABELS@": _labels_text([str(e["label"]) for e in entries], "or"),
        "@PRODUCT_GROUPS@": "; or ".join(groups),
        "@PRODUCT_QA@": ", ".join(
            f"{QA_NAMES[kind]} for {_labels_text(labels)}" for kind, labels in qa.items()
        ),
        "@FIXED_OFFSETS@": "; ".join(
            f"{_labels_text(labels)}: {value} DN" for value, labels in fixed.items()
        ),
        "@AUTO_OFFSET_PRODUCTS@": _labels_text(auto),
    }
    empty = [key for key, text in texts.items() if not text]
    if empty:
        raise DeployError(f"tool.products gives no text for {empty} of the task descriptions")
    return texts


def _text(value: Any) -> str:
    """A number for a description: 30.0 -> "30", -1.0 -> "-1", 0.25 -> "0.25"."""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def task_values(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """The placeholder values of the task template, from the helper config (`helper_config`)."""
    products = product_choices(cfg["products"])
    classes = ", ".join(f"{i} is {name}" for i, name in enumerate(cfg["class_names"]))
    return {
        "@TASK_NAME@": str(cfg["task_name"]),
        "@DISPLAY_NAME@": str(cfg["display_name"]),
        "@REVISION@": str(cfg["revision"]),
        "@PRODUCTS@": products,
        "@DEFAULT_PRODUCT@": str(cfg["products"][cfg["default_product"]]["label"]),
        "@PRODUCT_NOTES@": product_notes(cfg["products"]),
        **product_texts(cfg["products"]),
        "@MODELS@": model_choices(cfg["models"]),
        "@DEFAULT_MODEL@": str(cfg["models"][cfg["default_model"]]["label"]),
        "@GPKG_LAYER@": str(cfg["gpkg"]["layer"]),
        "@RES_M@": _text(cfg["res_m"]),
        "@CLASSES@": classes[:1].upper() + classes[1:],
        "@CLASS_NODATA@": _text(cfg["output"]["class_nodata"]),
        "@PROBABILITY_NODATA@": _text(cfg["output"]["probability_nodata"]),
        "@PERIMETER_DECIMALS@": _text(cfg["perimeter_decimals"]),
        "@SIMPLIFY_M@": _text(cfg["evaluator"][SIMPLIFY_KEY]),
        "@UTM_EPSG_MIN@": _text(cfg["utm"]["epsg_min"]),
        "@UTM_EPSG_MAX@": _text(cfg["utm"]["epsg_max"]),
        "@TILE_PX@": _text(cfg["tile_px"]),
        "@TILE_OVERLAP_PX@": _text(cfg["tile_overlap_px"]),
        **advanced_values(cfg),
    }


def advanced_values(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """The placeholders of the Advanced options of the task, from the helper config: choice
    lists and defaults (whole values: ADVANCED_CHOICE_PARAMS), the defaults of SAVE_MODEL_INPUT
    (bool), CUDA_DEVICE_ID (int) and TARGET_EPSG (0, automatic), and texts for the descriptions
    (the sub-grid pixel in metres, the data rule and the date check)."""
    advanced = cfg["advanced"]
    blends = dict(advanced["tile_blends"])
    method = cfg["tile_blend"]["method"]
    rule = cfg["offset_rule"]
    k = int(cfg["reproject"]["subgrid_k"])
    low, high = rule["offset_range_dn"]
    return {
        "@BOA_OFFSETS@": [str(label) for label in advanced["boa_offsets"]],
        "@DEFAULT_BOA_OFFSET@": str(advanced["boa_offsets"][0]),
        "@CLOUD_MASKS@": [str(label) for label in advanced["cloud_masks"]],
        "@DEFAULT_CLOUD_MASK@": str(next(iter(advanced["cloud_masks"]))),
        "@TILE_BLENDS@": blends,
        "@DEFAULT_TILE_BLEND@": next(label for label, m in blends.items() if m == method),
        "@SAVE_MODEL_INPUT@": bool(advanced["save_model_input"]),
        "@CUDA_DEVICE_ID@": int(cfg["classify"]["cuda_device_id"]),
        "@TARGET_EPSG_DEFAULT@": 0,
        "@SUBGRID_M@": _text(float(cfg["res_m"]) / k),
        "@NO_OFFSET_MAX_DN@": _text(rule["no_offset_max_dn"]),
        "@OFFSET_RANGE_DN@": f"{_text(low)} to {_text(high)}",
        "@DATE_CHECK@": str(rule["date_check"]),
    }


def _fill(value: Any, values: Mapping[str, Any]) -> Any:
    """Fill the placeholders: a whole string value, or text placeholders inside a string."""
    if isinstance(value, str):
        if value in values:
            return values[value]

        def text(match: re.Match[str]) -> str:
            key = match.group(0)
            if key in REMOVED_PLACEHOLDERS:
                raise DeployError(f"{key} is removed: {REMOVED_PLACEHOLDERS[key]}")
            if not isinstance(values.get(key), str):
                raise DeployError(f"unknown or non-text placeholder {key} in {value!r}")
            return values[key]

        return PLACEHOLDER.sub(text, value)
    if isinstance(value, list):
        return [_fill(v, values) for v in value]
    if isinstance(value, dict):
        return {k: _fill(v, values) for k, v in value.items()}
    return value


def render_task(template: str, cfg: Mapping[str, Any]) -> str:
    """The task template filled from the helper config (names, choice lists, defaults, texts).

    Each parameter of CHOICE_PARAMS must have its choice list placeholder and its default
    placeholder; the default must be a label of the choice list.
    """
    try:
        task = json.loads(template)
    except json.JSONDecodeError as exc:
        raise DeployError(f"{TASK_TEMPLATE} is not valid JSON: {exc}") from exc
    values = task_values(cfg)
    try:
        task = _fill(task, values)
    except DeployError as exc:
        raise DeployError(f"{TASK_TEMPLATE}: {exc}") from exc
    params = {p["name"]: p for p in task["parameters"]}
    for name, (choices_key, default_key) in CHOICE_PARAMS.items():
        param = params.get(name, {})
        default = values[default_key]
        if param.get("choice_list") != values[choices_key]:
            raise DeployError(f"{TASK_TEMPLATE}: {name} has no {choices_key} choice list")
        if param.get("default") != default or default not in param["choice_list"]:
            raise DeployError(
                f"{TASK_TEMPLATE}: the default of {name} must be {default_key} ({default!r}), "
                "a label of the choice list"
            )
    text = json.dumps(task, indent=2, ensure_ascii=True) + "\n"
    if PLACEHOLDER.search(text):
        raise DeployError(f"{TASK_TEMPLATE}: placeholders left {PLACEHOLDER.findall(text)}")
    return text


def style_callbacks(style: str) -> set[str]:
    """The function names of the field callbacks of a style sheet (CALLBACK_KEY of each
    parameter), upper case as IDL names them; raises DeployError for a style that is not JSON."""
    try:
        sheet = json.loads(style)
    except json.JSONDecodeError as exc:
        raise DeployError(f"{STYLE} is not valid JSON: {exc}") from exc
    names = set()
    for entry in sheet.get("parameters", []):
        name = entry.get("keywords", {}).get(CALLBACK_KEY)
        if name is not None:
            if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_$]*", name):
                raise DeployError(f"{STYLE}: {entry.get('name')} has the callback {name!r}")
            names.add(name.upper())
    return names


def check_style_callbacks(style: str, ui: "SavUnit") -> None:
    """Raise DeployError when a field callback of the style is not a function of the Toolbox
    extension `ui` (its SAVE file holds every routine of UI_TEMPLATE)."""
    missing = sorted(style_callbacks(style) - set(ui.functions))
    if missing:
        raise DeployError(
            f"{STYLE}: the callbacks {missing} are not functions of {UI_TEMPLATE}, so "
            f"{ui.sav_name} would not hold them"
        )


def idl_string(value: str) -> str:
    """`value` for the inside of a single-quoted IDL string (a quote is doubled)."""
    if "\n" in value or "\r" in value:
        raise DeployError(f"an IDL string cannot hold a line break: {value!r}")
    return value.replace("'", "''")


def render_ui(template: str, tool: Mapping[str, Any]) -> str:
    """The Toolbox extension with display name, Toolbox path, task name and file names.

    No install path goes into the extension: it finds the task folder when it runs.
    """
    values = {
        "@DISPLAY_NAME@": idl_string(str(tool["display_name"])),
        "@TOOLBOX_PATH@": idl_string(str(tool["toolbox_path"])),
        "@TASK_NAME@": idl_string(str(tool["task_name"])),
        "@INSTALL_SUBDIR@": idl_string(INSTALL_SUBDIR),
        "@TASK_FILE@": idl_string(TASK_TEMPLATE),
        "@STYLE_FILE@": idl_string(STYLE),
    }
    removed = sorted(set(PLACEHOLDER.findall(template)) & set(REMOVED_PLACEHOLDERS))
    if removed:
        reasons = "; ".join(f"{k}: {REMOVED_PLACEHOLDERS[k]}" for k in removed)
        raise DeployError(f"{UI_TEMPLATE}: placeholder removed ({reasons})")
    head = (
        f"; Written by burnmap.envi.deploy from envi_task/{UI_TEMPLATE} "
        f"(task revision {tool['revision']}). Do not edit: deploy again.\n"
    )
    text = PLACEHOLDER.sub(lambda m: values.get(m.group(0), m.group(0)), template)
    left = sorted(set(PLACEHOLDER.findall(text)))
    if left:
        raise DeployError(f"{UI_TEMPLATE}: unknown placeholders {left}")
    return head + text


# IDL SAVE files ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class SavUnit:
    """One `.pro` file to save: the SAVE file `<stem>.sav` holds every routine of the file."""

    name: str  # file name, <stem>.pro
    text: bytes  # the source (filled in, for the extension)
    procedures: tuple[str, ...]  # upper case, as IDL names them
    functions: tuple[str, ...]

    @property
    def stem(self) -> str:
        return Path(self.name).stem

    @property
    def sav_name(self) -> str:
        return self.stem + SAV_SUFFIX

    @property
    def routines(self) -> tuple[str, ...]:
        return self.procedures + self.functions


def sav_unit(name: str, text: bytes) -> SavUnit:
    """The routines that `name` defines (`pro` and `function` lines); one is the file stem."""
    source = text.decode("utf-8", errors="replace")
    procedures: list[str] = []
    functions: list[str] = []
    for kind, routine in ROUTINE_DEF.findall(source):
        (procedures if kind.lower() == "pro" else functions).append(routine.upper())
    every = procedures + functions
    stem = Path(name).stem
    if Path(name).suffix.lower() != PRO_SUFFIX or not re.fullmatch(r"[a-z0-9_]+", stem):
        raise DeployError(f"{name}: an IDL source file name must be lower case <name>.pro")
    if stem.upper() not in every:
        raise DeployError(f"{name}: defines no routine {stem} (IDL finds the file by that name)")
    if len(set(every)) != len(every):
        raise DeployError(f"{name}: a routine is defined twice: {sorted(every)}")
    clash = set(every) & {r.upper() for r in SAV_DRIVER_ROUTINES}
    if clash:
        raise DeployError(f"{name}: the routine names {sorted(clash)} are used by the build")
    return SavUnit(name, text, tuple(procedures), tuple(functions))


def find_idl(path: str | Path | None = None) -> Path:
    """The IDL command-line executable: `path`, else $BURNMAP_IDL, else the newest NV5 install."""
    if path is None:
        path = os.environ.get(IDL_ENV) or None
    if path is None:
        pattern = IDL_PATTERNS.get(sys.platform)
        found = sorted(glob.glob(pattern)) if pattern else []
        if not found:
            raise DeployError(
                f"IDL not found: give --idl or set {IDL_ENV} (searched {pattern!r}); "
                "or install the .pro files with --source"
            )
        path = found[-1]
    path = Path(path)
    if not path.is_file():
        raise DeployError(f"IDL not found at {path}")
    return path


def idl_command(idl: Path) -> list[str]:
    """The command that starts IDL (a stand-in can replace it)."""
    return [str(idl)]


def sav_driver(units: Sequence[SavUnit], out_dir: Path) -> str:
    """The IDL source of the build procedure `burnmap_sav_build` (not installed).

    For each unit: compile the file, print the source file of each routine, SAVE exactly the
    routines of the file, and print the routines in the SAVE file. A caught error prints
    "BURNMAP_SAV ERROR <message>"; the end prints "BURNMAP_SAV DONE".
    """
    mark = SAV_MARK
    lines = [
        "; Written by burnmap.envi.deploy: builds the IDL SAVE files of the ENVI tool.",
        "pro burnmap_sav_source, name, isFunction",
        "  compile_opt idl2",
        "  info = routine_info(name, /SOURCE, FUNCTIONS=isFunction)",
        f"  print, '{mark} SOURCE ' + strupcase(name) + ' ' + info.PATH",
        "end",
        "",
        "pro burnmap_sav_contents, stem, file",
        "  compile_opt idl2",
        "  savefile = IDL_Savefile(file)",
        "  procedures = savefile.Names(/PROCEDURE)",
        "  functions = savefile.Names(/FUNCTION)",
        "  obj_destroy, savefile",
        "  foreach name, procedures do if (name ne '') then $",
        f"    print, '{mark} PRO ' + stem + ' ' + strupcase(name)",
        "  foreach name, functions do if (name ne '') then $",
        f"    print, '{mark} FUNCTION ' + stem + ' ' + strupcase(name)",
        "end",
        "",
        f"pro {SAV_DRIVER}",
        "  compile_opt idl2",
        "  catch, err",
        "  if (err ne 0) then begin",
        "    catch, /CANCEL",
        f"    print, '{mark} ERROR ' + !error_state.msg",
        "    return",
        "  endif",
    ]
    for unit in units:
        sav = idl_string((out_dir / unit.sav_name).as_posix())
        lines.append(f"  resolve_routine, '{unit.stem}', /COMPILE_FULL_FILE, /EITHER")
        lines += [f"  burnmap_sav_source, '{r}', 0" for r in unit.procedures]
        lines += [f"  burnmap_sav_source, '{r}', 1" for r in unit.functions]
        names = [f"'{r}'" for r in unit.routines]
        lines.append(f"  save, /ROUTINES, FILENAME='{sav}', $")
        lines += [f"    {n}, $" for n in names[:-1]] + [f"    {names[-1]}"]
        lines.append(f"  burnmap_sav_contents, '{unit.stem}', '{sav}'")
    lines += [f"  print, '{mark} DONE'", "end", ""]
    return "\n".join(lines)


def build_sav(
    units: Sequence[SavUnit], idl: Sequence[str], timeout_s: float = IDL_TIMEOUT_S
) -> dict[str, bytes]:
    """Build `<stem>.sav` for each unit with IDL in a temporary folder; return name -> bytes.

    Raises DeployError when IDL prints an error or a message other than IDL_INFO_MESSAGES,
    when a routine was not compiled from its unit, when a SAVE file does not hold exactly the
    routines of its unit, or when a SAVE file is missing or empty.
    """
    try:
        # A process that IDL started can hold a file of the folder after a timeout on Windows.
        with tempfile.TemporaryDirectory(prefix="burnmap_sav_", ignore_cleanup_errors=True) as tmp:
            return _build_sav_in(Path(tmp), units, idl, timeout_s)
    except OSError as exc:  # the temporary folder
        raise DeployError(f"IDL SAVE build: {exc.filename}: {exc}") from exc


def _build_sav_in(
    build: Path, units: Sequence[SavUnit], idl: Sequence[str], timeout_s: float
) -> dict[str, bytes]:
    out_dir = build / "sav"
    out_dir.mkdir()
    for unit in units:
        (build / unit.name).write_bytes(unit.text)
    (build / f"{SAV_DRIVER}{PRO_SUFFIX}").write_text(sav_driver(units, out_dir), encoding="utf-8")
    statement = f"cd, '{idl_string(build.as_posix())}' & {SAV_DRIVER}"
    command = [*idl, "-quiet", "-e", statement]
    try:
        done = subprocess.run(
            command,
            cwd=build,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise DeployError(f"IDL did not end in {timeout_s} s: {command[0]}") from exc
    except OSError as exc:
        raise DeployError(f"IDL does not start: {command[0]}: {exc}") from exc
    output = ANSI_ESCAPE.sub("", done.stdout.decode("utf-8", errors="replace"))
    _check_idl_output(output, done.returncode, units, build)
    built = {}
    for unit in units:
        sav = out_dir / unit.sav_name
        data = sav.read_bytes() if sav.is_file() else b""
        if not data:
            raise DeployError(f"IDL wrote no SAVE file {unit.sav_name} (or an empty one)")
        built[unit.sav_name] = data
    return built


def _check_idl_output(output: str, returncode: int, units: Sequence[SavUnit], build: Path) -> None:
    lines = [line.strip() for line in output.splitlines()]
    tail = "\n".join(line for line in lines if line)[-2000:]
    errors = [line for line in lines if line.startswith(f"{SAV_MARK} ERROR")]
    messages = [line for line in lines if line.startswith("%")]
    messages = [line for line in messages if not line.startswith(IDL_INFO_MESSAGES)]
    if returncode != 0 or errors or messages or f"{SAV_MARK} DONE" not in lines:
        problems = errors + messages or [f"exit code {returncode}, no {SAV_MARK} DONE"]
        raise DeployError(
            "the IDL SAVE build failed: " + "; ".join(problems) + f"\nIDL output:\n{tail}"
        )
    sources: dict[str, str] = {}
    contents: dict[str, set[tuple[str, str]]] = {unit.stem.upper(): set() for unit in units}
    for line in lines:
        parts = line.split(" ", 3)
        if len(parts) == 4 and parts[:2] == [SAV_MARK, "SOURCE"]:
            sources[parts[2]] = parts[3]
        elif len(parts) == 4 and parts[0] == SAV_MARK and parts[1] in ("PRO", "FUNCTION"):
            contents.setdefault(parts[2].upper(), set()).add((parts[1], parts[3]))
    for unit in units:
        source = build / unit.name
        for routine in unit.routines:
            path = sources.get(routine)
            if path is None or not _same_file(path, source):
                raise DeployError(
                    f"IDL did not compile {routine} from {unit.name} (source: {path})"
                )
        expected = {("PRO", r) for r in unit.procedures} | {("FUNCTION", r) for r in unit.functions}
        got = contents.get(unit.stem.upper(), set())
        if got != expected:
            raise DeployError(
                f"{unit.sav_name} holds {sorted(got)}, not the routines of {unit.name} "
                f"{sorted(expected)}"
            )


def _same_file(path: str, expected: Path) -> bool:
    try:
        return os.path.samefile(path, expected)
    except OSError:
        return False


# Install folders --------------------------------------------------------------------------------


def user_envi_folders(home: Path) -> tuple[Path, Path]:
    """`custom_code<a>_<b>` and `extensions<a>_<b>` of the highest ENVI version with both."""
    base = home / USER_ENVI_DIR
    versions = []
    if base.is_dir():
        for path in base.iterdir():
            match = CUSTOM_CODE_DIR.match(path.name)
            if match and path.is_dir() and (base / EXTENSIONS_DIR.format(*match.groups())).is_dir():
                versions.append(tuple(int(g) for g in match.groups()))
    if not versions:
        raise DeployError(
            f"no ENVI user folders custom_code<a>_<b> and extensions<a>_<b> in {base}; "
            "start ENVI once, or give --custom-code and --extensions"
        )
    major, minor = max(versions)
    return base / f"custom_code{major}_{minor}", base / EXTENSIONS_DIR.format(major, minor)


# Plan, install, uninstall -----------------------------------------------------------------------


@dataclass(frozen=True)
class Item:
    """One file to install: `data` (generated or small source) or `src` (copied, the model)."""

    folder: str  # a key of FOLDERS
    relpath: str  # POSIX path under the folder
    data: bytes | None = None
    src: Path | None = None
    note: str = ""

    @functools.cached_property
    def sha256(self) -> str:
        if self.data is not None:
            return hashlib.sha256(self.data).hexdigest()
        assert self.src is not None
        return _file_sha256(self.src)

    @property
    def size(self) -> int:
        if self.data is not None:
            return len(self.data)
        assert self.src is not None
        return self.src.stat().st_size

    def describe(self) -> str:
        what = f"copy of {self.src}" if self.src is not None else self.note
        if self.src is not None and self.note:
            what = f"{self.note}, {what}"
        return f"{what}; {self.size} B, sha256 {self.sha256[:12]}"


def _file_sha256(path: Path) -> str:
    try:
        return export.file_sha256(path)
    except OSError as exc:
        raise DeployError(f"{path}: {exc}") from exc


def _read_bytes(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except OSError as exc:
        raise DeployError(f"{path}: {exc}") from exc


def build_plan(
    source: Path,
    configs: Mapping[str, Path],
    model: Path | None = None,
    idl: Sequence[str] | None = None,
) -> tuple[list[Item], dict[str, Any]]:
    """The files to install and the helper config.

    `idl`: the IDL command for the SAVE build; None installs the `.pro` files (`--source`).
    """
    try:
        loaded = {key: load_config(path) for key, path in configs.items()}
    except OSError as exc:
        raise DeployError(f"{exc.filename}: {exc}") from exc
    sources = {_label(cfg.path): cfg.sha256 for cfg in loaded.values()}
    tool = loaded["envi"].values["tool"]
    cfg = helper_config(
        loaded["envi"].values,
        loaded["data"].values,
        loaded["train"].values,
        loaded["inference"].values,
        sources,
    )
    missing = [name for name in REQUIRED if not (source / name).is_file()]
    if missing:
        raise DeployError(f"missing in {source}: {', '.join(missing)}")
    model_item = None if model is None else _model_item(model, cfg["models"])
    if model is not None:
        check_model_tiles(model, cfg)
    sub = INSTALL_SUBDIR
    items: list[Item] = []
    pro_files: list[tuple[str, str, bytes]] = []  # (folder, relpath of the .pro file, source)
    for path in sorted(source.iterdir()):
        name = path.name
        if not path.is_file() or name.startswith("._"):  # macOS metadata files
            continue
        if name == TASK_TEMPLATE:
            text = render_task(_read_bytes(path).decode("utf-8"), cfg)
            items.append(
                Item("custom_code", f"{sub}/{name}", text.encode("utf-8"), note="task, filled in")
            )
        elif name == UI_TEMPLATE:
            text = render_ui(_read_bytes(path).decode("utf-8"), tool)
            pro_files.append(("extensions", name, text.encode("utf-8")))
        elif path.suffix == PRO_SUFFIX:
            pro_files.append(("custom_code", f"{sub}/{name}", _read_bytes(path)))
        elif path.suffix in (".task", ".style") or name == HELPER:
            items.append(Item("custom_code", f"{sub}/{name}", _read_bytes(path), note="as is"))
    units = {relpath: sav_unit(Path(relpath).name, text) for _, relpath, text in pro_files}
    check_style_callbacks(_read_bytes(source / STYLE).decode("utf-8"), units[UI_TEMPLATE])
    built = build_sav(list(units.values()), idl) if idl is not None else {}
    for folder, relpath, text in pro_files:
        unit = units[relpath]
        if idl is None:
            note = f"IDL source, {len(unit.routines)} routines"
            items.append(Item(folder, relpath, text, note=note))
        else:
            sav_relpath = relpath[: -len(PRO_SUFFIX)] + SAV_SUFFIX
            note = f"IDL SAVE file of {unit.name}: {', '.join(unit.routines)}"
            items.append(Item(folder, sav_relpath, built[unit.sav_name], note=note))
    helper = (json.dumps(cfg, indent=2, allow_nan=False) + "\n").encode("utf-8")
    items.append(Item("custom_code", f"{sub}/{HELPER_CONFIG}", helper, note="from the configs"))
    if model_item is not None:
        items.append(model_item)
    return items, cfg


def _model_item(model: Path, models: Mapping[str, Any]) -> Item:
    """The install item of `--model`: a file of `tool.models`, installed under its listed name."""
    by_file = {str(m["file"]): (str(key), str(m["label"])) for key, m in models.items()}
    if not model.name.endswith(MODEL_SUFFIX) or not model.is_file():
        raise DeployError(f"--model must be an existing {MODEL_SUFFIX} file: {model}")
    if model.name not in by_file:
        raise DeployError(
            f"--model {model.name} is not a model file of envi_v1.yaml tool.models "
            f"{sorted(by_file)}: the MODEL list of the task cannot select it"
        )
    key, label = by_file[model.name]
    relpath = f"{INSTALL_SUBDIR}/{model.name}"
    return Item("custom_code", relpath, src=model, note=f"model {key} ({label!r})")


def installed_models(
    items: Sequence[Item], cfg: Mapping[str, Any], roots: Mapping[str, Path]
) -> list[Item]:
    """The model files of `tool.models` that an earlier deploy installed and `items` do not write.

    A file is kept when its SHA-256 equals the entry of the last manifest or of the journal: the
    deploy then keeps it and the new manifest lists it again. Any other file is not added: deploy
    stops on a changed file of the last deploy, and leaves a file of another origin alone. A kept
    model must have the tile and overlap of `cfg` (`check_model_tiles`), else DeployError.
    """
    planned = {(i.folder, i.relpath) for i in items}
    known = _known(roots)
    kept = []
    for key, entry in cfg["models"].items():
        target = ("custom_code", f"{INSTALL_SUBDIR}/{entry['file']}")
        if target in planned:
            continue
        dest = _target(roots, *target)
        if dest.is_file() and _file_sha256(dest) in known.get(target, set()):
            check_model_tiles(dest, cfg)
            note = f"model {key} ({entry['label']!r}), installed before"
            kept.append(Item(target[0], target[1], src=dest, note=note))
    return kept


def model_report(items: Sequence[Item], kept: Sequence[Item], cfg: Mapping[str, Any]) -> list[str]:
    """One line per model of `tool.models`: from --model, kept (installed before), or missing."""
    by_path = {(i.folder, i.relpath): i for i in items}
    kept_paths = {(i.folder, i.relpath) for i in kept}
    lines = []
    for key, entry in cfg["models"].items():
        path = ("custom_code", f"{INSTALL_SUBDIR}/{entry['file']}")
        item = by_path.get(path)
        if item is None:
            state = "NOT INSTALLED: the task cannot run this model (give --model)"
        elif path in kept_paths:
            state = "kept (installed before)"
        else:
            state = f"from {item.src}"
        default = ", the default" if key == cfg["default_model"] else ""
        lines.append(f"model {key} ({entry['label']!r}{default}): {entry['file']} {state}")
    return lines


def _label(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def _target(roots: Mapping[str, Path], folder: str, relpath: str) -> Path:
    rel = Path(relpath)
    if folder not in roots or rel.is_absolute() or ".." in rel.parts or not rel.parts:
        raise DeployError(f"bad manifest entry: {folder} {relpath!r}")
    return roots[folder] / rel


def _manifest_path(roots: Mapping[str, Path]) -> Path:
    return roots["custom_code"] / INSTALL_SUBDIR / MANIFEST


def _pending_path(roots: Mapping[str, Path]) -> Path:
    return roots["custom_code"] / INSTALL_SUBDIR / PENDING


def _read_entries(roots: Mapping[str, Path], path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    try:
        entries = json.loads(_read_bytes(path).decode("utf-8"))["files"]
        for entry in entries:
            _target(roots, entry["folder"], entry["path"])
            str(entry["sha256"])
    except (json.JSONDecodeError, UnicodeDecodeError, KeyError, TypeError) as exc:
        raise DeployError(f"{path}: not a deploy manifest ({exc})") from exc
    return entries


def read_manifest(roots: Mapping[str, Path]) -> list[dict[str, Any]]:
    """The file entries of the last deploy (empty when there is no manifest)."""
    return _read_entries(roots, _manifest_path(roots))


def read_pending(roots: Mapping[str, Path]) -> list[dict[str, Any]]:
    """The file entries of an interrupted deploy (empty when there is no journal)."""
    return _read_entries(roots, _pending_path(roots))


def _known(roots: Mapping[str, Path]) -> dict[tuple[str, str], set[str]]:
    """(folder, path) -> the SHA-256 values that the manifest and the journal accept."""
    known: dict[tuple[str, str], set[str]] = {}
    for entry in [*read_manifest(roots), *read_pending(roots)]:
        known.setdefault((entry["folder"], entry["path"]), set()).add(entry["sha256"])
    return known


def _entries(items: Sequence[Item]) -> list[dict[str, Any]]:
    return [
        {"folder": i.folder, "path": i.relpath, "sha256": i.sha256, "bytes": i.size} for i in items
    ]


def _write_checked(item: Item, dest: Path) -> None:
    """Write one item to a temporary name next to `dest`, read it back, rename it to `dest`."""
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        handle, name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=TMP_SUFFIX, dir=dest.parent)
        tmp = Path(name)
        try:
            with os.fdopen(handle, "wb") as out:
                if item.data is not None:
                    out.write(item.data)
                else:
                    assert item.src is not None
                    with open(item.src, "rb") as src:
                        shutil.copyfileobj(src, out)
            got = export.file_sha256(tmp)
            if got != item.sha256:
                raise DeployError(
                    f"{dest}: SHA-256 after the write {got} differs from {item.sha256}"
                )
            if dest.suffix in JSON_SUFFIXES and item.data is not None:
                if json.loads(tmp.read_bytes()) != json.loads(item.data):
                    raise DeployError(f"{dest}: the JSON does not read back as written")
            os.replace(tmp, dest)
        finally:
            tmp.unlink(missing_ok=True)
    except OSError as exc:
        raise DeployError(f"{dest}: {exc}") from exc


def _unlink(path: Path) -> None:
    try:
        path.unlink()
    except OSError as exc:
        raise DeployError(f"{path}: {exc}") from exc


def deploy(
    items: Sequence[Item], roots: Mapping[str, Path], dry_run: bool, mode: str = "sav"
) -> list[str]:
    """Install `items`; return the report lines. Checks every conflict before the first write."""
    for folder in FOLDERS:
        if not roots[folder].is_dir():
            raise DeployError(f"the ENVI {folder} folder does not exist: {roots[folder]}")
    known = _known(roots)
    planned = {(i.folder, i.relpath): i for i in items}
    if len(planned) != len(items):
        raise DeployError("two planned files have the same path")
    writes, keeps = [], []
    for key, item in planned.items():
        dest = _target(roots, *key)
        if dest.exists():
            if not dest.is_file():
                raise DeployError(f"{dest} exists and is not a file: move it away first")
            sha = _file_sha256(dest)
            if sha == item.sha256:
                keeps.append(dest)
                continue
            if sha not in known.get(key, set()):
                raise DeployError(
                    f"{dest} exists and is not a file of the last deploy (or was changed): "
                    "move it away first"
                )
        writes.append((item, dest))
    stale = []
    for key, shas in known.items():
        dest = _target(roots, *key)
        if key not in planned and dest.exists():
            if _file_sha256(dest) not in shas:
                raise DeployError(f"{dest} was changed since the last deploy: move it away first")
            stale.append(dest)
    pending = _pending_path(roots)
    lines = [f"{'plan' if dry_run else 'deploy'}: {f} = {roots[f]}" for f in FOLDERS]
    lines += [f"remove (last deploy) {dest}" for dest in stale]
    lines += [f"keep (same SHA-256) {dest}" for dest in keeps]
    lines += [f"write {dest}  [{item.describe()}]" for item, dest in writes]
    lines.append(f"write {_manifest_path(roots)}  [manifest, written last]")
    if dry_run:
        return lines + ["dry run: nothing was written"]
    journal = {"written_by": "burnmap.envi.deploy", "mode": mode, "files": _entries(items)}
    _write_checked(Item("custom_code", PENDING, json.dumps(journal, indent=2).encode()), pending)
    for item, dest in writes:
        _write_checked(item, dest)
    for dest in stale:
        _unlink(dest)
    manifest = {"written_by": "burnmap.envi.deploy", "mode": mode, "files": _entries(items)}
    data = json.dumps(manifest, indent=2).encode("utf-8")
    _write_checked(Item("custom_code", MANIFEST, data), _manifest_path(roots))
    _unlink(pending)
    total = sum(i.size for i in items)
    lines.append(
        f"deployed {len(items)} files ({total} B; {len(writes)} written, {len(keeps)} kept), "
        "all read back with equal SHA-256"
    )
    lines.append("restart ENVI: the tool is in the Toolbox")
    return lines


def _helper_cache(folder: Path) -> list[Path]:
    """The bytecode files of the helper in `folder/__pycache__` (`burnmap_envi.<tag>.pyc`).

    ENVI's embedded Python writes them when the routine imports the helper. No deploy writes them,
    so they are not in the manifest; other files in `__pycache__` are not ours and stay.
    """
    cache = folder / PY_CACHE
    if not cache.is_dir():
        return []
    stem = Path(HELPER).stem
    return sorted(
        p
        for p in cache.iterdir()
        if p.is_file() and p.suffix == ".pyc" and p.name.split(".", 1)[0] == stem
    )


def uninstall(roots: Mapping[str, Path], dry_run: bool) -> tuple[list[str], int]:
    """Remove the files of the manifest and the journal whose SHA-256 is unchanged.

    When no changed file is kept, also remove the helper's bytecode files that ENVI's Python wrote
    (`_helper_cache`), then each folder that is empty: `__pycache__` and the install folder.
    Returns (report lines, number of changed files kept).
    """
    manifest, pending = _manifest_path(roots), _pending_path(roots)
    known = _known(roots)
    if not manifest.is_file() and not pending.is_file():
        return [f"nothing to remove: no manifest {manifest}"], 0
    lines, kept = [], 0
    for key, shas in sorted(known.items()):
        dest = _target(roots, *key)
        if not dest.exists():
            lines.append(f"gone already {dest}")
        elif _file_sha256(dest) not in shas:
            kept += 1
            lines.append(f"KEEP (changed since the deploy) {dest}")
        else:
            lines.append(f"remove {dest}")
            if not dry_run:
                _unlink(dest)
    if kept:
        lines.append(f"{kept} changed files kept; the manifest {manifest} is kept")
    else:
        for path in (manifest, pending):
            if path.is_file():
                lines.append(f"remove {path}")
                if not dry_run:
                    _unlink(path)
        folder = manifest.parent
        for path in _helper_cache(folder):
            lines.append(f"remove {path}  [Python cache of the helper, written by ENVI]")
            if not dry_run:
                _unlink(path)
        for empty in (folder / PY_CACHE, folder):
            if not dry_run and empty.is_dir() and not any(empty.iterdir()):
                try:
                    empty.rmdir()
                except OSError as exc:
                    raise DeployError(f"{empty}: {exc}") from exc
                lines.append(f"remove empty folder {empty}")
        if not dry_run and folder.is_dir():
            lines.append(f"folder kept, it holds files of another origin: {folder}")
    if dry_run:
        lines.append("dry run: nothing was removed")
    return lines, kept


# CLI --------------------------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--model", type=Path, help=f"a model file of envi_v1.yaml tool.models ({MODEL_SUFFIX})"
    )
    parser.add_argument("--custom-code", type=Path, help="ENVI custom code folder")
    parser.add_argument("--extensions", type=Path, help="ENVI Toolbox extensions folder")
    parser.add_argument(
        "--idl", type=Path, help=f"IDL executable for the SAVE build (else ${IDL_ENV}, else found)"
    )
    parser.add_argument(
        "--source", action="store_true", help="install the .pro files, not SAVE files (development)"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="print the deploy plan, write nothing"
    )
    parser.add_argument("--uninstall", action="store_true", help="remove the deployed files")
    parser.add_argument("--source-dir", type=Path, default=SOURCE_DIR, help="the envi_task folder")
    parser.add_argument("--config", type=Path, default=ENVI_CONFIG)
    parser.add_argument("--data-config", type=Path, default=DATA_CONFIG)
    parser.add_argument("--train-config", type=Path, default=TRAIN_CONFIG)
    parser.add_argument("--inference-config", type=Path, default=INFERENCE_CONFIG)
    args = parser.parse_args(argv)
    try:
        custom_code, extensions = args.custom_code, args.extensions
        if custom_code is None or extensions is None:
            home = Path(os.environ.get("USERPROFILE") or Path.home())
            default_code, default_ext = user_envi_folders(home)
            custom_code = custom_code or default_code
            extensions = extensions or default_ext
        roots = {"custom_code": custom_code.resolve(), "extensions": extensions.resolve()}
        if args.uninstall:
            lines, kept = uninstall(roots, args.dry_run)
            print("\n".join(lines))
            return 1 if kept else 0
        configs = {
            "envi": args.config,
            "data": args.data_config,
            "train": args.train_config,
            "inference": args.inference_config,
        }
        idl = None
        if not args.source:
            idl_path = find_idl(args.idl)
            idl = idl_command(idl_path)
            print(f"IDL SAVE build with {idl_path}", flush=True)
        items, cfg = build_plan(args.source_dir.resolve(), configs, args.model, idl)
        print(
            f"{HELPER_CONFIG}: res_m={cfg['res_m']} threshold={cfg['threshold']} "
            f"dn_nodata={cfg['dn_nodata']} dn_offsets={cfg['dn_offsets']} "
            f"products={list(cfg['products'])} default_product={cfg['default_product']} "
            f"models={list(cfg['models'])} default_model={cfg['default_model']} "
            f"output={_output_summary(cfg['output'])} "
            f"perimeter_decimals={cfg['perimeter_decimals']} "
            f"utm=EPSG:{cfg['utm']['epsg_min']}-{cfg['utm']['epsg_max']} "
            f"gpkg layer={cfg['gpkg']['layer']} tile_px={cfg['tile_px']} "
            f"tile_overlap_px={cfg['tile_overlap_px']} tile_blend={cfg['tile_blend']} "
            f"offset_rule={cfg['offset_rule']} reproject={cfg['reproject']}",
            flush=True,
        )
        mode = "source" if args.source else "sav"
        kept = installed_models(items, cfg, roots)
        items = [*items, *kept]
        print("\n".join(model_report(items, kept, cfg)), flush=True)
        print("\n".join(deploy(items, roots, args.dry_run, mode)), flush=True)
        return 0
    except DeployError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:  # a path that the checks above did not wrap
        print(f"error: {exc.filename}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
