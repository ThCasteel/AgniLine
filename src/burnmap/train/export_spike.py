"""G7 export check for the ViT arms.

Builds `vitsiam` with random weights for every fold seed (`seeds`), with `canon_blocks` from the
command line (6 = the R11c graph, the largest ViT arm), ties one frozen base across the fold
models (`vit.share_frozen_base`), gives LoRA, Canon and BatchNorm the non-zero values a
trained model has, and wraps the members as one mean-logit graph that takes x
`export.input_shape` (1, 12, 512, 512). It exports the graph with the release export settings
(`torch.onnx.export(dynamo=True, opset_version=export.opset, external_data=False)`, IR set to
`export.max_ir_version` when higher), checks the ONNX limits (one file below `export.max_bytes`,
IR, opset, the `ai.onnx` domain only, the base weights stored once), runs the file in ONNX
Runtime (CPUExecutionProvider) and compares it with PyTorch (`export.parity_atol`).

Writes <out>/vitsiam_g7.onnx and <out>/g7_report.json and exits 1 if any check fails. Units:
sizes and memory in bytes (memory is the peak resident set of this process, CPU only, null on
Windows; GPU memory under ENVI's runtime is measured separately, in ENVI), times in seconds.
`MeanEnsemble` and `export_graph` are also the export form and the export call of
`burnmap.train.export`. Nothing is downloaded. The
remap uses statistics equal to the pretraining statistics (an identity remap) unless
--norm-stats names a JSON file with `mean` and `sd` in reflectance.

    uv run --group train python -m burnmap.train.export_spike --config configs/train_v1.yaml \
        --canon-blocks 6 --out "$RUNS/g7"
"""

import argparse
import codecs
import contextlib
import copy
import gc
import json
import platform
import sys
import time
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from burnmap.config import Config, load_config
from burnmap.train import vit as V
from burnmap.train.model import VIT_ARCH, build_model

ONNX_FILE = "vitsiam_g7.onnx"
REPORT_FILE = "g7_report.json"
ONNX_DOMAINS = {"", "ai.onnx"}


class MeanEnsemble(nn.Module):
    """Mean logit of fold models that map (B, 12, H, W) to (B, 1, H, W) (the release form)."""

    def __init__(self, members: Sequence[nn.Module]) -> None:
        super().__init__()
        self.members = nn.ModuleList(members)

    def forward(self, x: Tensor) -> Tensor:
        return torch.stack([member(x) for member in self.members]).mean(dim=0)


def peak_rss_bytes() -> int | None:
    """Peak resident set of this process in bytes; None where the platform does not give it.

    ru_maxrss is bytes on macOS and KiB on Linux. Windows has no `resource` module, so the
    import is here and not at the top of the file (as in `burnmap.data.stage.peak_rss_mb`).
    """
    try:
        import resource
    except ImportError:  # Windows
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if platform.system() == "Darwin" else peak * 1024)


@contextlib.contextmanager
def utf8_streams() -> Iterator[None]:
    """In the block, sys.stdout and sys.stderr write UTF-8; after it, they get back their encoding.

    The dynamo exporter prints U+2705. A Windows console in cp1252 cannot encode it, so without
    this block the dynamo export fails and the export falls back. reconfigure() changes
    the stream object itself, so a logging handler that keeps the stream gets the change too. A
    stream without reconfigure(), or one that writes UTF-8 already, is not changed.
    """
    changed: list[tuple[Any, str, str]] = []
    for stream in dict.fromkeys((sys.stdout, sys.stderr)):  # one entry if they are the same
        encoding = getattr(stream, "encoding", None)
        if not hasattr(stream, "reconfigure") or not encoding:
            continue
        if codecs.lookup(encoding).name == "utf-8":
            continue
        stream.reconfigure(encoding="utf-8", errors=stream.errors)
        changed.append((stream, encoding, stream.errors))
    try:
        yield
    finally:
        for stream, encoding, errors in reversed(changed):
            stream.reconfigure(encoding=encoding, errors=errors)


def export_graph(
    model: nn.Module,
    x: Tensor,
    path: str | Path,
    exp: Mapping[str, Any],
    fallback: bool = False,
) -> dict[str, Any]:
    """The release export call: write `model` (in eval mode) as one ONNX file at `path`.

    `torch.onnx.export(dynamo=True, opset_version=export.opset, external_data=False)` with the
    input and output names of `exp` (the `export` section of configs/train_v1.yaml) and the
    example input `x` of shape `export.input_shape`. With `fallback` true, a failed dynamo
    export is repeated with `dynamo=False, opset_version=export.fallback_opset`; the
    G7 check never uses the fallback, because only the dynamo exporter stores a tied base once.
    The export calls run in `utf8_streams()`, so the text that the exporter prints cannot stop
    the export on a console that does not write UTF-8. After the export the IR version is set to
    `export.max_ir_version` when it is higher, and `onnx.checker.check_model` runs on the file.

    Returns {"exporter": "dynamo" or "torchscript", "opset": the opset asked for,
    "dynamo_error": None or the text of the dynamo failure}.
    """
    import onnx

    names = {"input_names": [exp["input_name"]], "output_names": [exp["output_name"]]}
    used: dict[str, Any] = {"exporter": "dynamo", "opset": int(exp["opset"]), "dynamo_error": None}
    with utf8_streams():
        try:
            torch.onnx.export(
                model,
                (x,),
                str(path),
                dynamo=True,
                opset_version=int(exp["opset"]),
                external_data=False,
                **names,
            )
        except Exception as error:
            if not fallback:
                raise
            used = {
                "exporter": "torchscript",
                "opset": int(exp["fallback_opset"]),
                "dynamo_error": f"{type(error).__name__}: {error}",
            }
            torch.onnx.export(
                model,
                (x,),
                str(path),
                dynamo=False,
                opset_version=int(exp["fallback_opset"]),
                **names,
            )
    proto = onnx.load(str(path))
    if proto.ir_version > int(exp["max_ir_version"]):
        proto.ir_version = int(exp["max_ir_version"])
        onnx.save(proto, str(path))
    del proto
    onnx.checker.check_model(str(path))
    return used


def neutral_norm_stats(train_cfg: Config | Mapping[str, Any]) -> dict[str, list[float]]:
    """Pipeline statistics equal to the pretraining statistics in reflectance: identity remap."""
    pre = train_cfg["model"]["vit"]["pretrained_norm"]
    unit = float(pre["dn_per_unit"])
    return {"mean": [m / unit for m in pre["mean"]], "sd": [s / unit for s in pre["sd"]]}


def randomize_trained_parts(module: nn.Module, seed: int) -> None:
    """Give LoRA up-projections, Canon mixers and BatchNorm statistics non-zero values, as a
    trained fold model has, so that the export exercises those paths."""
    generator = torch.Generator().manual_seed(int(seed))

    def noise(t: Tensor, scale: float) -> Tensor:
        return scale * torch.randn(t.shape, generator=generator, dtype=t.dtype)

    with torch.no_grad():
        for m in module.modules():
            if isinstance(m, V.LoRA):
                m.up.weight.copy_(noise(m.up.weight, 0.05))
            elif isinstance(m, V.CanonMixer):
                m.conv.weight.copy_(noise(m.conv.weight, 0.05))
                m.conv.bias.copy_(noise(m.conv.bias, 0.05))
            elif isinstance(m, nn.BatchNorm2d):
                m.running_mean.copy_(noise(m.running_mean, 0.1))
                m.running_var.copy_(0.5 + torch.rand(m.running_var.shape, generator=generator))


def build_tied_ensemble(
    train_cfg: Config | Mapping[str, Any],
    canon_blocks: int,
    norm_stats: Mapping[str, Sequence[float]],
) -> MeanEnsemble:
    """One random-weight vitsiam per seed of `seeds`, all on the base of the first, tied.

    Each member is tied as soon as it is built, so at most one extra base (1.2 GB for
    ViT-L) is in memory at a time."""
    values = copy.deepcopy(train_cfg.values if isinstance(train_cfg, Config) else dict(train_cfg))
    values["model"]["vit"]["canon_blocks"] = int(canon_blocks)
    members: list[nn.Module] = []
    base: dict[str, Tensor] = {}
    for seed in values["seeds"]:
        torch.manual_seed(int(seed))
        member = build_model(
            VIT_ARCH, values, encoder_weights=None, norm_stats=norm_stats, fuel_head=False
        )
        encoder = member.siamese.encoder
        if not members:
            keys = V.base_state_keys(encoder)
            base = {k: v for k, v in encoder.state_dict().items() if k in keys}
        else:
            encoder.load_state_dict(base, strict=False)
            V.share_frozen_base([members[0].siamese.encoder, encoder])
        members.append(member)
        gc.collect()
    for seed, member in zip(values["seeds"], members, strict=True):
        randomize_trained_parts(member, seed)
    return MeanEnsemble(members).eval()


def initializer_copies(proto: Any, weight: np.ndarray) -> int:
    """Initializers of the ONNX model `proto` that hold `weight` or its transpose."""
    from onnx import numpy_helper

    count = 0
    for init in proto.graph.initializer:
        if tuple(init.dims) not in (weight.shape, weight.T.shape):
            continue
        array = numpy_helper.to_array(init)
        if np.array_equal(array, weight) or np.array_equal(array, weight.T):
            count += 1
    return count


def _sizes(model: MeanEnsemble) -> tuple[int, int, np.ndarray]:
    """(bytes of the distinct tensors, bytes of one base, a copy of the block-1 qkv weight)."""
    unique = {id(t): t for t in [*model.parameters(), *model.buffers()]}
    model_bytes = sum(t.numel() * t.element_size() for t in unique.values())
    reference = model.members[0].siamese.encoder
    state = reference.state_dict()
    base_bytes = sum(
        state[k].numel() * state[k].element_size() for k in V.base_state_keys(reference)
    )
    return model_bytes, base_bytes, reference.blocks[0].attn.qkv.weight.detach().numpy().copy()


def run_spike(
    train_cfg: Config | Mapping[str, Any],
    canon_blocks: int,
    out_dir: str | Path,
    norm_stats: Mapping[str, Sequence[float]] | None = None,
) -> dict[str, Any]:
    """Run the G7 check; returns the report (also written to <out_dir>/g7_report.json)."""
    import onnx
    import onnxruntime as ort

    exp = train_cfg["export"]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / ONNX_FILE
    seconds: dict[str, float] = {}
    peaks: dict[str, int] = {}
    stats = norm_stats if norm_stats is not None else neutral_norm_stats(train_cfg)

    start = time.perf_counter()
    model = build_tied_ensemble(train_cfg, canon_blocks, stats)
    seconds["build"] = time.perf_counter() - start
    model_bytes, base_bytes, qkv = _sizes(model)
    x = torch.randn(*exp["input_shape"], generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        start = time.perf_counter()
        expected = model(x).numpy()
        seconds["torch_forward"] = time.perf_counter() - start
    peaks["after_torch"] = peak_rss_bytes()

    start = time.perf_counter()
    export_graph(model, x, path, exp)  # no fallback: G7 is a check of the dynamo exporter
    seconds["export"] = time.perf_counter() - start
    peaks["after_export"] = peak_rss_bytes()
    del model
    gc.collect()

    proto = onnx.load(str(path))
    opsets = {o.domain: int(o.version) for o in proto.opset_import}
    node_domains = sorted({n.domain for n in proto.graph.node})
    initializer_bytes = sum(len(i.raw_data) for i in proto.graph.initializer)
    base_copies = initializer_copies(proto, qkv)
    ir_version = int(proto.ir_version)
    operators = sorted({n.op_type for n in proto.graph.node})
    del proto
    gc.collect()

    start = time.perf_counter()
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    seconds["ort_session"] = time.perf_counter() - start
    peaks["after_session"] = peak_rss_bytes()
    start = time.perf_counter()
    (logit,) = session.run([exp["output_name"]], {exp["input_name"]: x.numpy()})
    seconds["ort_tile"] = time.perf_counter() - start
    peaks["after_run"] = peak_rss_bytes()
    parity = float(np.abs(logit - expected).max())

    file_bytes = path.stat().st_size
    checks = {
        "one_file_below_max_bytes": file_bytes < int(exp["max_bytes"]),
        "ir_version": ir_version <= int(exp["max_ir_version"]),
        "opset": set(opsets) <= ONNX_DOMAINS and max(opsets.values()) <= int(exp["max_opset"]),
        "ai_onnx_only": set(node_domains) <= ONNX_DOMAINS,
        "base_stored_once": base_copies == 1,
        "output_shape": list(logit.shape) == [1, 1, *exp["input_shape"][2:]],
        "parity": parity < float(exp["parity_atol"]),
    }
    report = {
        "gate": "G7",
        "arch": VIT_ARCH,
        "canon_blocks": int(canon_blocks),
        "folds": len(train_cfg["seeds"]),
        "input_shape": list(exp["input_shape"]),
        "onnx_file": str(path),
        "file_bytes": file_bytes,
        "max_bytes": int(exp["max_bytes"]),
        "initializer_bytes": initializer_bytes,
        "model_bytes_unique": model_bytes,
        "base_bytes": base_bytes,
        "base_copies": base_copies,
        "ir_version": ir_version,
        "opsets": opsets,
        "node_domains": node_domains,
        "operators": operators,
        "parity_max_abs": parity,
        "parity_atol": float(exp["parity_atol"]),
        "seconds": {k: round(v, 2) for k, v in seconds.items()},
        "peak_rss_bytes": peaks,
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
    (out / REPORT_FILE).write_text(json.dumps(report, indent=2) + "\n")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", required=True, help="configs/train_v1.yaml")
    parser.add_argument("--out", required=True, help="output folder for the ONNX file and report")
    parser.add_argument(
        "--canon-blocks",
        type=int,
        default=None,
        help="Canon mixers in the first N blocks (R11c: 6); default: model.vit.canon_blocks",
    )
    parser.add_argument("--norm-stats", default=None, help="JSON with mean and sd (reflectance)")
    args = parser.parse_args(argv)
    train_cfg = load_config(args.config)
    canon = args.canon_blocks
    if canon is None:
        canon = int(train_cfg["model"]["vit"]["canon_blocks"])
    stats = json.loads(Path(args.norm_stats).read_text()) if args.norm_stats else None
    report = run_spike(train_cfg, canon, args.out, stats)
    print(json.dumps({k: report[k] for k in ("passed", "checks", "file_bytes", "seconds")}))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
