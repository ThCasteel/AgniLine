"""ONNX export of the selected fold ensemble.

    uv run --group train python -m burnmap.train.export --runs "$RUNS" \
        --out models/AgniLine_CNN_v1.0.0.onnx [--arm R1] [--root "$DATA" | --norm-stats FILE]

The arm is `--arm`, else `selection.arm` of `$RUNS/gates_v1.json` (written by `gates.py`): a
key of `runs` in configs/train_v1.yaml. When G1 failed, give `--arm R0` if B5 is the release.
The members are the fold models `<runs>/<arm>/fold<f>/best.ckpt`
(`<runs>/stretch/<arm>/...` for a stretch arm), one per seed of `seeds`.
Each member is built from the config of the arm (`runs.<arm>.set` applied)
WITHOUT the fuel head: the fuel-head tensors of a run R12 checkpoint are dropped and the
rest loads strictly. The members are wrapped as one mean-logit graph (`export_spike.MeanEnsemble`)
that takes `x` `export.input_shape` (1, 12, 512, 512) standardized reflectance and returns
`logit` (1, 1, 512, 512), and are exported with `export_spike.export_graph` (dynamo,
opset `export.opset`, one file, IR at most `export.max_ir_version`; on a dynamo failure the
fallback `dynamo=False`, opset `export.fallback_opset`). A ViT arm is built on one base from the
pinned file (SHA-256 checked); every fold's base must equal the file bit for bit, and the members
are tied with `vit.share_frozen_base`, so the file stores the base once.

After the export: the ONNX limit checks (`graph_checks`) and ONNX Runtime parity
(CPUExecutionProvider) on `export.parity_random_tensors` random tensors.

Files written next to the model `<dir>/<stem>.onnx`:
- `<stem>_preprocessor.py`: `envi/burnmap_preprocessor.py` with the standardization constants of
  `stats/norm_stats_v1.json` and the radiometry of configs/data_v1.yaml in its CONSTANTS block.
  ENVI reads these constants from the script itself; no file is read at run time.
- `<stem>_postprocessor.py`: a copy of `envi/burnmap_postprocessor.py`.
- `<stem>_export.json`: what was exported (runs, checkpoint SHA-256, config and statistics
  hashes, dropped fuel-head keys, exporter, checks, parity, versions).

The exit code is 1 when a check fails. Units: sizes in bytes, reflectance unitless, times in
seconds. Nothing is downloaded. This module imports without torch, so `envi_constants` and
`write_envi_scripts` run without it; torch, onnx and onnxruntime are imported where they are
used.
"""

import argparse
import ast
import copy
import gc
import hashlib
import json
import math
import os
import platform
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from burnmap.config import data_root, load_config
from burnmap.data.normstats import check_statistics

if TYPE_CHECKING:
    from torch import Tensor, nn

REPO = Path(__file__).resolve().parents[3]
ENVI_DIR = REPO / "envi"
PREPROCESSOR = "burnmap_preprocessor.py"
POSTPROCESSOR = "burnmap_postprocessor.py"
CONSTANTS_BEGIN = "# BEGIN CONSTANTS"
CONSTANTS_END = "# END CONSTANTS"
GATES_FILE = "gates_v1.json"
ENVI_PRODUCTS = ("s2l2a", "local", "hls")  # data_v1.yaml sections of the ENVI tool's inputs
# Values of the ENVI metadata keys cloud_mask_<date> (envi/burnmap_preprocessor.py, step 4).
CLOUD_MASKS = ("brightness", "fmask", "none", "scl")
BRIGHTNESS_BAND = "blue"  # masks.brightness_invalid screens the blue band
GATE_SELECTION = "selection"  # gates.py: {"status": "decided", "arm": ..., "g1_failed": ...}
GATE_BEST_BASELINE = "best_baseline"  # gates.py: {"best": "B1" ... "B7", "ranking": [...]}
B5_BASELINE = "B5"  # the baseline name of B5 in gates.G1_BASELINES
B5_ARCH = "b5"  # model.B5_ARCH; repeated here because model.py imports torch
NORM_STATS = Path("stats") / "norm_stats_v1.json"  # under the data root
STRETCH_DIR = "stretch"  # stretch arms write to $RUNS/stretch/<arm>
MODEL_PREFIX = "model."  # loop.BurnmapModule keeps the network as `self.model`
PARITY_TENSORS_KEY = "parity_random_tensors"  # export.parity_random_tensors
WEIGHTS_ENV = "BURNMAP_WEIGHTS"
ONNX_DOMAINS = {"", "ai.onnx"}
SIAMESE_ARCHS = ("fcsiamconc", "fcsiamdiff")
PARENT = "parent"


# ENVI scripts (no torch) ----------------------------------------------------------------------


def envi_constants(
    norm_stats: Mapping[str, Any],
    data_cfg: Mapping[str, Any],
    train_cfg: Mapping[str, Any],
) -> dict[str, Any]:
    """Constants of the ENVI preprocessor: the pipeline radiometry and standardization.

    - `dates`: `input.order` (pre, post): bands [6 i, 6 i + 6) of the chip are date i; the
      metadata key of its DN offset is `boa_offset_<date>`.
    - `bands`: the band names (`bands` of configs/data_v1.yaml).
    - `mean`, `sd`: `norm_stats_v1.json`, reflectance (unitless), one per band.
    - `scale`: reflectance per stored unit (`conventions.reflectance.scale`, 1e-4).
    - `stored_min`, `stored_max`: the stored int16 limits; a value at or below `stored_min`
      (the stored nodata) or above `stored_max` is nodata, as in `radiometry.dn_to_stored`.
    - `dn_nodata`: every DN nodata value of the products the ENVI tool takes, sorted:
      Sentinel-2 L2A and the supplied GeoTIFFs (`s2l2a.dn_nodata`, `local.dn_nodata`, 0) and
      HLS v2.0 L30 and S30 (`hls.dn_nodata`, -9999). Each value is nodata
      in every input: Sentinel-2 DN is never negative; an HLS band with reflectance exactly 0
      becomes nodata in ENVI (the pipeline staging keeps it).
    - `dn_offsets`: the DN offsets the preprocessor accepts (`s2l2a.offset_dn`, -1000, and
      `local.offset_dn`, 0, which is also the offset of HLS); any other value is refused.
    - `fill`: the standardized value of nodata (`input.nodata_after_standardization`, 0).
    - `cloud_masks`: the allowed values of the metadata keys `cloud_mask_<date>`.
    - `scl`, `fmask`, `brightness`: the cloud rules of `burnmap.imagery.masks` for the QA band
      of each date (clouds never reach the model as data). `scl`:
      `s2l2a.scl_invalid` classes dilated by `s2l2a.scl_dilate_px` pixels. `fmask`:
      `hls.fmask_fill`, the bit numbers of `hls.fmask_invalid_bits`, the two aerosol bits
      (low, high) and `hls.fmask_invalid_aerosol_level`. `brightness` (no QA band): blue
      reflectance (`band`, the index of blue) above `local.brightness_blue_max`.
    """
    bands = int(train_cfg["input"]["bands_per_date"])
    names = [str(b) for b in data_cfg["bands"]]
    if len(names) != bands:
        raise ValueError(f"input.bands_per_date={bands} differs from bands {names}")
    mean = [float(v) for v in norm_stats["mean"]]
    sd = [float(v) for v in norm_stats["sd"]]
    check_statistics(mean, sd, bands)
    refl = data_cfg["conventions"]["reflectance"]
    info = np.iinfo(np.dtype(refl["dtype"]))
    dn_nodata = sorted({int(data_cfg[product]["dn_nodata"]) for product in ENVI_PRODUCTS})
    dates = [str(d) for d in train_cfg["input"]["order"]]
    if len(dates) != 2 or len(set(dates)) != 2:
        raise ValueError(f"input.order must name two dates, got {dates}")
    # The DN offsets ENVI can get: Sentinel-2 L2A of processing baseline 04.00 or later
    # (s2l2a.offset_dn) and the supplied GeoTIFFs, older baselines and HLS (0).
    offsets = sorted({int(data_cfg["s2l2a"]["offset_dn"]), int(data_cfg["local"]["offset_dn"])})
    s2, hls = data_cfg["s2l2a"], data_cfg["hls"]
    fmask_bits = hls["fmask_bits"]
    return {
        "dates": dates,
        "bands": names,
        "mean": mean,
        "sd": sd,
        "scale": float(refl["scale"]),
        "stored_min": int(refl["nodata"]),
        "stored_max": int(info.max),
        "dn_nodata": dn_nodata,
        "dn_offsets": offsets,
        "fill": float(train_cfg["input"]["nodata_after_standardization"]),
        "cloud_masks": list(CLOUD_MASKS),
        "scl": {
            "invalid": [int(c) for c in s2["scl_invalid"]],
            "dilate_px": int(s2["scl_dilate_px"]),
        },
        "fmask": {
            "fill": int(hls["fmask_fill"]),
            "invalid_bits": [int(fmask_bits[name]) for name in hls["fmask_invalid_bits"]],
            "aerosol_bits": [int(fmask_bits["aerosol_low"]), int(fmask_bits["aerosol_high"])],
            "invalid_aerosol_level": int(hls["fmask_invalid_aerosol_level"]),
        },
        "brightness": {
            "band": names.index(BRIGHTNESS_BAND),
            "max": float(data_cfg["local"]["brightness_blue_max"]),
        },
    }


def render_preprocessor(template: str, constants: Mapping[str, Any]) -> str:
    """The preprocessor source with `CONSTANTS = <constants>` in its CONSTANTS block.

    The block is the text between the lines that start with CONSTANTS_BEGIN and with
    CONSTANTS_END (both lines are kept); it must occur
    once. The constants are written as a Python literal (JSON numbers keep every float digit),
    and the result is parsed back and compared, so a constant can never change on the way.
    """
    lines = template.splitlines()
    begin = [i for i, line in enumerate(lines) if line.strip().startswith(CONSTANTS_BEGIN)]
    end = [i for i, line in enumerate(lines) if line.strip().startswith(CONSTANTS_END)]
    if len(begin) != 1 or len(end) != 1 or begin[0] >= end[0]:
        raise ValueError("the preprocessor template needs exactly one CONSTANTS block")
    literal = json.dumps(dict(constants), indent=4, allow_nan=False)
    block = ["# Written by burnmap.train.export. Do not edit.", f"CONSTANTS = {literal}"]
    source = "\n".join([*lines[: begin[0] + 1], *block, *lines[end[0] :]]) + "\n"
    tree = ast.parse(source)
    values = [
        node.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "CONSTANTS" for t in node.targets)
    ]
    if len(values) != 1 or ast.literal_eval(values[0]) != json.loads(literal):
        raise ValueError("the rendered CONSTANTS block does not read back as written")
    return source


def _write_text(path: Path, text: str) -> None:
    """Write `text` with LF line ends and check that it reads back equal."""
    path.write_text(text, encoding="utf-8", newline="\n")
    if path.read_text(encoding="utf-8") != text:
        raise OSError(f"{path}: the file did not read back as written")


def envi_script_paths(onnx_path: str | Path) -> dict[str, Path]:
    """Paths of the two ENVI scripts next to the model: <stem>_preprocessor.py and so on."""
    path = Path(onnx_path)
    return {
        "preprocessor": path.with_name(f"{path.stem}_preprocessor.py"),
        "postprocessor": path.with_name(f"{path.stem}_postprocessor.py"),
    }


def write_envi_scripts(
    onnx_path: str | Path, constants: Mapping[str, Any], envi_dir: str | Path = ENVI_DIR
) -> dict[str, Path]:
    """Write the ENVI preprocessor (with `constants`) and postprocessor next to the model."""
    envi_dir = Path(envi_dir)
    paths = envi_script_paths(onnx_path)
    template = (envi_dir / PREPROCESSOR).read_text(encoding="utf-8")
    _write_text(paths["preprocessor"], render_preprocessor(template, constants))
    post = (envi_dir / POSTPROCESSOR).read_text(encoding="utf-8")
    _write_text(paths["postprocessor"], post.replace("\r\n", "\n"))
    return paths


# Inputs -----------------------------------------------------------------------------------------


def file_sha256(path: str | Path) -> str:
    """SHA-256 of a file's bytes, hex."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_norm_stats(path: str | Path, allow_trial: bool = False) -> dict[str, Any]:
    """`mean` and `sd` (reflectance) of `stats/norm_stats_v1.json`; a trial file is refused.

    A trial file (written with `normstats --allow-missing`) names missing development fires in
    `source.fires_missing`; it is accepted only with `allow_trial`.
    """
    content = json.loads(Path(path).read_text())
    missing = (content.get("source") or {}).get("fires_missing") or []
    if missing and not allow_trial:
        raise ValueError(f"{path} is a trial file ({len(missing)} fires missing), not the release")
    return content


def set_dotted(values: dict[str, Any], key: str, value: Any) -> None:
    """Set `values[a][b][c] = value` for key "a.b.c"; every part except the last must exist."""
    parts = key.split(".")
    node = values
    for part in parts[:-1]:
        if not isinstance(node, dict) or part not in node:
            raise ValueError(f"config key {key!r} does not exist")
        node = node[part]
    if not isinstance(node, dict) or parts[-1] not in node:
        raise ValueError(f"config key {key!r} does not exist")
    node[parts[-1]] = copy.deepcopy(value)


def arm_config(train_values: Mapping[str, Any], arm: str) -> dict[str, Any]:
    """A deep copy of the training config with the declared differences `runs.<arm>.set`."""
    runs = train_values["runs"]
    if arm not in runs:
        raise ValueError(f"arm {arm!r} is not in runs {sorted(runs)}")
    values = copy.deepcopy(dict(train_values))
    for key, value in (runs[arm].get("set") or {}).items():
        set_dotted(values, str(key), value)
    return values


def b5_arm(runs_cfg: Mapping[str, Any]) -> str:
    """The key of `runs` whose arch is B5 (R0); exactly one must exist."""
    keys = [key for key, spec in runs_cfg.items() if str(spec["arch"]) == B5_ARCH]
    if len(keys) != 1:
        raise ValueError(f"runs needs exactly one arm with arch {B5_ARCH!r}, found {keys}")
    return str(keys[0])


def select_arm(runs_dir: Path, arm: str | None, runs_cfg: Mapping[str, Any]) -> str:
    """`arm`, else the arm that `<runs>/gates_v1.json` selects (`gates.py`: `selection`).

    The gate file must have `selection.status` "decided" and an `arm` (after G9 that may be a
    ViT arm). When G1 failed (`selection.g1_failed`), the release is the best baseline
    (`best_baseline.best`): for B5 the arm of `runs_cfg` with arch b5 (R0); any other
    baseline (B1 to B3, B6, B7) has no fold models to export, so this raises.
    """
    if arm:
        return str(arm)
    gates = runs_dir / GATES_FILE
    if not gates.is_file():
        raise ValueError(f"give --arm, or write the gate file {gates}")
    content = json.loads(gates.read_text())
    sel = content.get(GATE_SELECTION) or {}
    if sel.get("g1_failed"):
        best = (content.get(GATE_BEST_BASELINE) or {}).get("best")
        if best == B5_BASELINE:
            return b5_arm(runs_cfg)
        raise ValueError(
            f"{gates}: G1 failed and the best baseline is {best!r}, not {B5_BASELINE}; it has no "
            "fold models to export (of the baselines, only B5 has fold models)"
        )
    if sel.get("status") != "decided" or not sel.get("arm"):
        raise ValueError(f"{gates}: selection is {sel.get('status')!r}, no arm; give --arm")
    return str(sel["arm"])


def run_dirs(runs_dir: Path, arm: str, values: Mapping[str, Any]) -> list[Path]:
    """The fold run folders of `arm`, one per seed; every one needs best.ckpt and run_log.json."""
    from burnmap.train.loop import BEST_NAME, RUN_LOG_FILE

    base = runs_dir / STRETCH_DIR / arm if values["runs"][arm].get("stretch") else runs_dir / arm
    dirs = [base / f"fold{fold}" for fold in range(len(values["seeds"]))]
    lacking = [
        str(d / name)
        for d in dirs
        for name in (f"{BEST_NAME}.ckpt", RUN_LOG_FILE)
        if not (d / name).is_file()
    ]
    if lacking:
        raise ValueError(f"arm {arm}: an ensemble needs every fold; missing {lacking}")
    return dirs


def read_run_logs(
    dirs: Sequence[Path],
    arm: str,
    values: Mapping[str, Any],
    config_sha256: str,
    norm_sha256: str,
    allow_config_change: bool,
) -> tuple[str, list[dict[str, Any]], list[str]]:
    """Check the run logs of the members; returns (arch, logs, warnings).

    Every fold f has `fold` f and `seed` = seeds[f]; all folds have one arch and one config
    hash. The arch is `runs.<arm>.arch`, or for `parent` one of the R1/R2 archs. A config hash
    that differs from the config file is an error unless `allow_config_change`. A run log with
    `norm_stats_sha256` must name the statistics file of the export; a log without it gives a
    warning (the check is then not made).
    """
    from burnmap.train.loop import RUN_LOG_FILE

    logs = [json.loads((d / RUN_LOG_FILE).read_text()) for d in dirs]
    seeds = [int(s) for s in values["seeds"]]
    warnings: list[str] = []
    for fold, (d, log) in enumerate(zip(dirs, logs, strict=True)):
        if int(log["fold"]) != fold or int(log["seed"]) != seeds[fold]:
            raise ValueError(
                f"{d}: fold {log['fold']}, seed {log['seed']}; expected {fold}, {seeds}"
            )
        if log.get("run") is not None and str(log["run"]) != arm:
            raise ValueError(f"{d}: the run log is for run {log['run']}, not {arm}")
        stats = log.get("norm_stats_sha256")
        if stats is None:
            warnings.append(f"{d}: the run log has no norm_stats_sha256; statistics not checked")
        elif stats != norm_sha256:
            raise ValueError(f"{d}: trained with statistics {stats}, export uses {norm_sha256}")
    archs = {str(log["arch"]) for log in logs}
    hashes = {str(log["config_sha256"]) for log in logs}
    if len(archs) != 1 or len(hashes) != 1:
        raise ValueError(f"arm {arm}: folds differ in arch {archs} or config hash {hashes}")
    arch = archs.pop()
    declared = str(values["runs"][arm]["arch"])
    if (declared == PARENT and arch not in SIAMESE_ARCHS) or (
        declared != PARENT and arch != declared
    ):
        raise ValueError(f"arm {arm} declares arch {declared!r}; its runs used {arch!r}")
    trained = hashes.pop()
    if trained != config_sha256:
        message = f"runs used config {trained}; the config file is {config_sha256}"
        if not allow_config_change:
            raise ValueError(message + " (give --allow-config-change to export anyway)")
        warnings.append(message)
    return arch, logs, warnings


# Members ----------------------------------------------------------------------------------------


def load_state(path: str | Path) -> tuple[dict[str, "Tensor"], list[str]]:
    """Network weights of a Lightning checkpoint without the fuel head.

    Keeps the `state_dict` keys under MODEL_PREFIX (other module state, for example a loss
    buffer, is not part of the network), strips the prefix, and drops the fuel-head keys
    (`model.without_fuel_head`). Returns (state, dropped fuel-head keys). Reads with
    weights_only=True on the CPU.
    """
    import torch

    from burnmap.train.model import without_fuel_head

    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=True)
    network = {
        key[len(MODEL_PREFIX) :]: value
        for key, value in checkpoint["state_dict"].items()
        if key.startswith(MODEL_PREFIX)
    }
    if not network:
        raise ValueError(f"{path}: no {MODEL_PREFIX}* keys in state_dict")
    kept = without_fuel_head(network)
    return kept, sorted(set(network) - set(kept))


def _same(a: "Tensor", b: "Tensor") -> bool:
    import torch

    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)


def build_members(
    arch: str,
    values: Mapping[str, Any],
    checkpoints: Sequence[Path],
    norm_stats: Mapping[str, Any],
    weights_dir: str | Path | None,
) -> tuple[list["nn.Module"], dict[str, Any]]:
    """The fold models in eval mode, without the fuel head, with their checkpoint weights.

    CNN arms and B5: each member is built with random weights (nothing is downloaded) and
    loads its checkpoint strictly. vitsiam: member 0 is built on the pinned base file of
    `model.vit.weights` in `weights_dir` (SHA-256 checked); for every fold the base tensors of
    the checkpoint must equal that file bit for bit and the BandRemap buffers must equal the
    ones built from `norm_stats`; then the members are tied with `vit.share_frozen_base`.
    Returns (members, info) with the dropped fuel-head keys per fold.
    """
    import torch

    from burnmap.train import vit as V
    from burnmap.train.model import VIT_ARCH, FuelHead, build_model

    members: list[nn.Module] = []
    dropped: list[list[str]] = []
    info: dict[str, Any] = {"arch": arch}
    stats = {"mean": list(norm_stats["mean"]), "sd": list(norm_stats["sd"])}
    if arch == VIT_ARCH:
        if weights_dir is None:
            raise ValueError(f"vitsiam needs the pinned base file: give --weights or {WEIGHTS_ENV}")
        weights_cfg = values["model"]["vit"]["weights"]
        pinned = V.fetch_pretrained(weights_cfg, weights_dir, download=False)
        info["base_file"] = str(pinned)
        info["base_sha256"] = str(weights_cfg["sha256"])
    for fold, path in enumerate(checkpoints):
        state, fuel_keys = load_state(path)
        dropped.append(fuel_keys)
        if arch == VIT_ARCH:
            if fold == 0:
                member = build_model(
                    VIT_ARCH,
                    values,
                    norm_stats=stats,
                    checkpoint=info["base_file"],
                    fuel_head=False,
                )
            else:
                member = build_model(
                    VIT_ARCH, values, encoder_weights=None, norm_stats=stats, fuel_head=False
                )
            reference = members[0] if members else member
            ref_state = reference.state_dict()
            encoder = reference.siamese.encoder
            base = [f"siamese.encoder.{k}" for k in sorted(V.base_state_keys(encoder))]
            unequal = [k for k in base if k not in state or not _same(state[k], ref_state[k])]
            if unequal:
                raise ValueError(f"{path}: base differs from the pinned file: {unequal[:3]}")
            own = member.state_dict()
            for key in ("siamese.remap.scale", "siamese.remap.shift"):
                if key not in state or not _same(state[key], own[key]):
                    raise ValueError(f"{path}: {key} is not built from the export statistics")
        else:
            member = build_model(arch, values, encoder_weights=None, fuel_head=False)
        member.load_state_dict(state, strict=True)
        del state
        member.eval()
        if any(isinstance(m, FuelHead) for m in member.modules()):
            raise RuntimeError("an export member holds a fuel head")
        if arch == VIT_ARCH and members:
            V.share_frozen_base([members[0].siamese.encoder, member.siamese.encoder])
        members.append(member)
        gc.collect()
    info["fuel_head_keys_dropped"] = [len(keys) for keys in dropped]
    info["fuel_head_keys_example"] = next((keys[:3] for keys in dropped if keys), [])
    with torch.no_grad():
        info["parameters_unique"] = int(
            sum(t.numel() for t in {id(p): p for m in members for p in m.parameters()}.values())
        )
    return members, info


def fuel_head_tensors(checkpoints: Sequence[Path]) -> list[np.ndarray]:
    """The fuel-head weight tensors (2 or more dimensions) of the checkpoints, as numpy.

    Used to prove that no fuel-head weight reached the graph. Vectors (biases, BatchNorm) are
    left out: an untrained BatchNorm vector equals other BatchNorm vectors of the model.
    """
    import torch

    from burnmap.train.model import FUEL_HEAD

    tensors = []
    for path in checkpoints:
        checkpoint = torch.load(Path(path), map_location="cpu", weights_only=True)
        for key, value in checkpoint["state_dict"].items():
            if FUEL_HEAD in key.split(".") and value.ndim >= 2:
                tensors.append(value.detach().float().numpy().copy())
    return tensors


# Checks -----------------------------------------------------------------------------------------


def _tensor_type(value_info: Any) -> tuple[int, list[int]]:
    tensor = value_info.type.tensor_type
    return int(tensor.elem_type), [
        int(d.dim_value) if d.HasField("dim_value") else -1 for d in tensor.shape.dim
    ]


def graph_checks(
    path: str | Path,
    exp: Mapping[str, Any],
    fuel_tensors: Sequence[np.ndarray] = (),
    base_weight: np.ndarray | None = None,
) -> dict[str, Any]:
    """Limit checks of the ONNX file at `path`; returns {"checks": {name: bool}, details...}.

    One file (no external data) below `export.max_bytes`; IR <= `export.max_ir_version`; opsets
    only in the `ai.onnx` domain and <= `export.max_opset`; every node in that domain; one
    input `export.input_name`, float32, shape `export.input_shape`; one output
    `export.output_name`, float32, shape (1, 1, H, W); no name with "fuel_head" and no
    initializer equal to one of `fuel_tensors`; with `base_weight` (a ViT base weight),
    exactly one initializer holds it (the tied base is stored once).
    """
    import onnx
    from onnx import numpy_helper
    from onnx.external_data_helper import uses_external_data

    from burnmap.train.export_spike import initializer_copies
    from burnmap.train.model import FUEL_HEAD

    path = Path(path)
    proto = onnx.load(str(path), load_external_data=False)
    graph = proto.graph
    init_names = {i.name for i in graph.initializer}
    inputs = [i for i in graph.input if i.name not in init_names]
    outputs = list(graph.output)
    opsets = {o.domain: int(o.version) for o in proto.opset_import}
    node_domains = sorted({n.domain for n in graph.node})
    float32 = int(onnx.TensorProto.FLOAT)
    shape = [int(v) for v in exp["input_shape"]]
    out_shape = [shape[0], 1, *shape[2:]]
    names = [
        *init_names,
        *(n.name for n in graph.node),
        *(v.name for v in graph.value_info),
        *(v.name for v in [*graph.input, *graph.output]),
    ]
    fuel_names = sorted({n for n in names if FUEL_HEAD in n})
    fuel_values = 0
    if fuel_tensors:
        by_size: dict[int, list[np.ndarray]] = {}
        for t in fuel_tensors:
            by_size.setdefault(int(t.size), []).append(t.reshape(-1))
        for init in graph.initializer:
            size = int(np.prod(list(init.dims), dtype=np.int64))
            if size not in by_size:
                continue
            array = numpy_helper.to_array(init).astype(np.float32).reshape(-1)
            fuel_values += sum(np.array_equal(array, t) for t in by_size[size])
    file_bytes = path.stat().st_size
    checks = {
        "one_file_below_max_bytes": file_bytes < int(exp["max_bytes"])
        and not any(uses_external_data(i) for i in graph.initializer),
        "ir_version": int(proto.ir_version) <= int(exp["max_ir_version"]),
        "opset": set(opsets) <= ONNX_DOMAINS
        and bool(opsets)
        and max(opsets.values()) <= int(exp["max_opset"]),
        "ai_onnx_only": set(node_domains) <= ONNX_DOMAINS,
        "input": len(inputs) == 1
        and inputs[0].name == exp["input_name"]
        and _tensor_type(inputs[0]) == (float32, shape),
        "output": len(outputs) == 1
        and outputs[0].name == exp["output_name"]
        and _tensor_type(outputs[0]) == (float32, out_shape),
        "no_fuel_tensor": not fuel_names and fuel_values == 0,
    }
    details: dict[str, Any] = {
        "file_bytes": file_bytes,
        "ir_version": int(proto.ir_version),
        "opsets": opsets,
        "node_domains": node_domains,
        "operators": sorted({n.op_type for n in graph.node}),
        "local_functions": len(proto.functions),  # a call to one would fail ai_onnx_only
        "initializers": len(graph.initializer),
        "fuel_names": fuel_names[:5],
        "fuel_values_found": int(fuel_values),
        "fuel_tensors_compared": len(fuel_tensors),
    }
    if base_weight is not None:
        details["base_copies"] = initializer_copies(proto, base_weight)
        checks["base_stored_once"] = details["base_copies"] == 1
    return {"checks": checks, **details}


def parity(
    path: str | Path,
    model: "nn.Module",
    exp: Mapping[str, Any],
    inputs: Sequence["Tensor"],
) -> float:
    """Largest |ONNX Runtime - PyTorch| over `inputs` (CPUExecutionProvider, float32 logits)."""
    import onnxruntime as ort
    import torch

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    worst = 0.0
    for x in inputs:
        (out,) = session.run([exp["output_name"]], {exp["input_name"]: x.numpy()})
        with torch.no_grad():
            expected = model(x)
        if not isinstance(expected, torch.Tensor):
            raise RuntimeError("the export model must return the logit tensor only (eval mode)")
        expected = expected.numpy()
        if out.shape != expected.shape or not np.isfinite(out).all():
            raise RuntimeError(f"ONNX output {out.shape} (finite: {np.isfinite(out).all()})")
        worst = max(worst, float(np.abs(out - expected).max()))
    return worst


def parity_random_tensors(exp: Mapping[str, Any]) -> int:
    """`export.parity_random_tensors` of the config, a positive integer.

    Raises ValueError when the key is missing or is not a positive integer.
    """
    if PARITY_TENSORS_KEY not in exp:
        raise ValueError(
            f"the config has no export.{PARITY_TENSORS_KEY}: the number of random tensors of "
            "the ONNX Runtime parity check"
        )
    count = exp[PARITY_TENSORS_KEY]
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError(f"export.{PARITY_TENSORS_KEY} must be a positive integer, got {count!r}")
    return count


def random_inputs(exp: Mapping[str, Any], count: int, first_seed: int) -> list["Tensor"]:
    """`count` standard-normal tensors of `export.input_shape` (standardized bands), seeded."""
    import torch

    shape = [int(v) for v in exp["input_shape"]]
    return [
        torch.randn(*shape, generator=torch.Generator().manual_seed(first_seed + k))
        for k in range(count)
    ]


# Ensemble ---------------------------------------------------------------------------------------


def build_ensemble(
    runs_dir: str | Path,
    arm: str,
    train_cfg_path: str | Path,
    norm_stats_path: str | Path,
    weights_dir: str | Path | None = None,
    allow_config_change: bool = False,
    allow_trial_stats: bool = False,
) -> tuple["nn.Module", dict[str, Any]]:
    """The export model (`MeanEnsemble` of the fold models, eval mode) and what it is made of.

    It can also rebuild the PyTorch side of the parity check (`parity`) from the
    `<stem>_export.json` report.
    """
    from burnmap.train.export_spike import MeanEnsemble
    from burnmap.train.loop import BEST_NAME

    # Absolute paths, so the report rebuilds the same ensemble from any working folder.
    runs_dir, train_cfg_path = Path(runs_dir).resolve(), Path(train_cfg_path).resolve()
    norm_stats_path = Path(norm_stats_path).resolve()
    weights_dir = None if weights_dir is None else Path(weights_dir).resolve()
    train_config = load_config(train_cfg_path)
    if bool(train_config["tta"]["enabled"]):
        raise ValueError("tta.enabled is true; test-time flips in the graph are not built")
    values = arm_config(train_config.values, arm)
    norm_stats = read_norm_stats(norm_stats_path, allow_trial_stats)
    norm_sha = file_sha256(norm_stats_path)
    dirs = run_dirs(runs_dir, arm, values)
    arch, logs, warnings = read_run_logs(
        dirs, arm, values, train_config.sha256, norm_sha, allow_config_change
    )
    checkpoints = [d / f"{BEST_NAME}.ckpt" for d in dirs]
    members, info = build_members(arch, values, checkpoints, norm_stats, weights_dir)
    model = MeanEnsemble(members).eval()
    info |= {
        "arm": arm,
        "runs": str(runs_dir),
        "folds": [
            {
                "fold": int(log["fold"]),
                "seed": int(log["seed"]),
                "checkpoint": str(path),
                "checkpoint_sha256": file_sha256(path),
                "best_epoch": log.get("best_epoch"),
                "best_score": log.get("best_score"),
            }
            for log, path in zip(logs, checkpoints, strict=True)
        ],
        "config": str(train_cfg_path),
        "config_sha256": train_config.sha256,
        "declared_differences": values["runs"][arm].get("set") or {},
        "norm_stats": str(norm_stats_path),
        "norm_stats_sha256": norm_sha,
        "weights_dir": None if weights_dir is None else str(weights_dir),
        "allow_config_change": bool(allow_config_change),
        "allow_trial_stats": bool(allow_trial_stats),
        "warnings": warnings,
    }
    return model, info


def inference_settings(values: Mapping[str, Any]) -> dict[str, Any]:
    """Values the ENVI task applies around the model, copied from the config at export.

    `threshold` (p >= threshold is burned), the tiling rule (`selection`: tile, margin,
    stride, padding; pixels) and the clean-up of the gate evaluator (`evaluator`: majority
    filter, minimum region and hole size in pixels, connectivity, simplification in metres).
    The bootstrap and pair settings of `evaluator` are scoring settings and are left out.
    """
    sel, ev = values["selection"], values["evaluator"]
    tiling = ("tile_px", "margin_px", "stride_px", "padding")
    cleanup = (
        "majority_window_px",
        "majority_min",
        "min_component_px",
        "connectivity",
        "simplify_m",
    )
    return {
        "threshold": float(values["threshold"]),
        "selection": {key: copy.deepcopy(sel[key]) for key in tiling},
        "evaluator": {key: copy.deepcopy(ev[key]) for key in cleanup},
    }


def export_model(
    model: "nn.Module",
    info: Mapping[str, Any],
    values: Mapping[str, Any],
    out: str | Path,
    constants: Mapping[str, Any],
) -> dict[str, Any]:
    """Export, check, write the ENVI scripts and the report; returns the report."""
    import onnx
    import onnxruntime as ort
    import torch

    from burnmap.train.export_spike import export_graph
    from burnmap.train.model import VIT_ARCH

    exp = values["export"]
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    (x,) = random_inputs(exp, 1, 0)
    with torch.no_grad():
        probe = model(x)
    if not isinstance(probe, torch.Tensor) or tuple(probe.shape) != (1, 1, *x.shape[2:]):
        raise RuntimeError(f"the ensemble returns {type(probe).__name__}, not logits (1, 1, H, W)")
    exporter = export_graph(model, x, out, exp, fallback=True)
    base_weight = None
    if info["arch"] == VIT_ARCH:
        base_weight = model.members[0].siamese.encoder.blocks[0].attn.qkv.weight.detach().numpy()
    checkpoints = [Path(f["checkpoint"]) for f in info["folds"]]
    graph = graph_checks(out, exp, fuel_head_tensors(checkpoints), base_weight)
    tensors = parity_random_tensors(exp)
    worst = parity(out, model, exp, random_inputs(exp, tensors, 1))
    checks = dict(graph.pop("checks"))
    checks["parity"] = math.isfinite(worst) and worst < float(exp["parity_atol"])
    checks["members_are_folds"] = len(model.members) == len(values["seeds"])
    scripts = write_envi_scripts(out, constants)
    report = {
        "model": str(out),
        "model_sha256": file_sha256(out),
        **{k: v for k, v in info.items() if k != "folds"},
        "folds": info["folds"],
        "exporter": exporter,
        "graph": graph,
        "parity_max_abs": worst,
        "parity_atol": float(exp["parity_atol"]),
        "parity_tensors": tensors,
        "envi": {
            name: {"path": str(path), "sha256": file_sha256(path)} for name, path in scripts.items()
        },
        "envi_constants": dict(constants),
        "inference": inference_settings(values),
        "versions": {
            "torch": torch.__version__,
            "onnx": onnx.__version__,
            "onnxruntime": ort.__version__,
            "python": platform.python_version(),
            "machine": platform.machine(),
        },
        "checks": checks,
        "passed": all(checks.values()),
    }
    report_path = out.with_name(f"{out.stem}_export.json")
    _write_text(report_path, json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ONNX export of the fold ensemble.")
    parser.add_argument("--runs", required=True, help="the runs folder ($RUNS)")
    parser.add_argument(
        "--out", required=True, help="output model, e.g. models/AgniLine_CNN_v1.0.0.onnx"
    )
    parser.add_argument("--arm", default=None, help=f"arm of `runs`; default: {GATES_FILE}")
    parser.add_argument("--config", default="configs/train_v1.yaml")
    parser.add_argument("--data-config", default="configs/data_v1.yaml")
    parser.add_argument("--root", default=None, help="data root for stats; default BURNMAP_DATA")
    parser.add_argument("--norm-stats", default=None, help=f"default: <root>/{NORM_STATS}")
    parser.add_argument("--weights", default=None, help=f"ViT base folder; default {WEIGHTS_ENV}")
    parser.add_argument("--allow-config-change", action="store_true")
    parser.add_argument("--allow-trial-stats", action="store_true")
    args = parser.parse_args(argv)

    runs_dir = Path(args.runs)
    arm = select_arm(runs_dir, args.arm, load_config(args.config)["runs"])
    norm_path = Path(args.norm_stats) if args.norm_stats else data_root(args.root) / NORM_STATS
    weights = args.weights or os.environ.get(WEIGHTS_ENV)
    model, info = build_ensemble(
        runs_dir,
        arm,
        args.config,
        norm_path,
        weights,
        args.allow_config_change,
        args.allow_trial_stats,
    )
    train_config, data_config = load_config(args.config), load_config(args.data_config)
    values = arm_config(train_config.values, arm)
    constants = envi_constants(read_norm_stats(norm_path, True), data_config.values, values)
    info["data_config_sha256"] = data_config.sha256
    report = export_model(model, info, values, args.out, constants)
    for warning in report["warnings"]:
        print(f"WARNING: {warning}")
    summary = {k: report[k] for k in ("arm", "arch", "passed", "checks", "parity_max_abs")}
    print(json.dumps({**summary, "file_bytes": report["graph"]["file_bytes"]}))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
