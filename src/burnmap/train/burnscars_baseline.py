"""Score a local, pinned B7 ONNX file on development fires and no-fire scenes."""

import argparse
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from burnmap.config import data_root, load_config
from burnmap.train import baselines, neg_eval, onnx_eval

MODEL = "prithvi_burnscars"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", help="BURNMAP_DATA with staged development inputs")
    parser.add_argument("--model", type=Path, required=True, help="local B7 512 px ONNX")
    parser.add_argument("--sha256", required=True, help="expected digest of the B7 model file")
    parser.add_argument("--out", required=True, type=Path, help="new output directory")
    parser.add_argument("--data-config", default="configs/data_v1.yaml")
    parser.add_argument("--train-config", default="configs/train_v1.yaml")
    parser.add_argument("--negatives-config", default=neg_eval.NEGATIVES_CONFIG)
    parser.add_argument("--onnx-config", default=onnx_eval.ONNX_CONFIG)
    onnx_eval.add_threads_option(parser)
    args = parser.parse_args(argv)
    expected = args.sha256.lower()
    if not re.fullmatch("[0-9a-f]{64}", expected) or not args.model.is_file():
        parser.error("supply a local ONNX file and its expected SHA-256")
    if args.out.exists():
        parser.error(f"output already exists: {args.out}")
    root = data_root(args.root)
    refs = baselines.read_references(root / "splits" / "splits_v1.parquet", "train")
    if refs is None or refs.empty:
        parser.error("B7 needs development reference perimeters to score boundary distance")
    staged = {p.parent.name for p in (root / "stacks" / "train").glob("*/.complete")}
    if staged - set(refs["Event_ID"]):
        parser.error("a completed train stack has no development reference")
    adapter = load_config(args.onnx_config)
    model = adapter["models"][MODEL]
    if model["sha256"] and model["sha256"].lower() != expected:
        parser.error("the requested digest differs from the pinned adapter")
    model["sha256"] = expected
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        # Publish both tables and their provenance together.
        stage = Path(tmp) / "result"
        stage.mkdir()
        cfg = stage / "adapter.yaml"
        cfg.write_text(yaml.safe_dump(adapter.values), encoding="utf-8")
        common = [
            "--root",
            str(root),
            "--config",
            args.data_config,
            "--train-config",
            args.train_config,
            "--onnx-config",
            str(cfg),
            "--file",
            f"{MODEL}={args.model.resolve()}",
        ]
        if args.threads is not None:
            common += ["--threads", str(args.threads)]
        files = {"fires": stage / "fires.parquet", "no_fire": stage / "no_fire.parquet"}
        status = onnx_eval.main(
            [
                *common,
                "--split",
                "train",
                "--models",
                MODEL,
                "--out",
                str(files["fires"]),
            ]
        )
        if status:
            return status
        dev_set = load_config(args.negatives_config)["sets"]["dev"]
        status = neg_eval.main(
            [
                "score",
                *common,
                "--negatives-config",
                args.negatives_config,
                "--set",
                dev_set,
                "--methods",
                MODEL,
                "--out",
                str(files["no_fire"]),
            ]
        )
        if status:
            return status
        info = {
            "method": MODEL,
            "model_sha256": expected,
            "split": "train",
            "negative_set": dev_set,
            "adapter_sha256": load_config(cfg).sha256,
            "data_config_sha256": load_config(args.data_config).sha256,
            "train_config_sha256": load_config(args.train_config).sha256,
            "negatives_config_sha256": load_config(args.negatives_config).sha256,
            "table_sha256": {key: onnx_eval.file_sha256(p) for key, p in files.items()},
        }
        (stage / "run.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        stage.rename(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
