"""Matched R11 experiments and inner-validation fuel measurements on 30 m fire UTM grids."""

from collections.abc import Mapping, Sequence
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from burnmap.config import load_config

if TYPE_CHECKING:
    from burnmap.train.cache import Cache
    from burnmap.train.model import TwelveBand


_ARM_KEYS = {
    "r11": (),
    "overlap": ("model.vit.overlap_kernel_px",),
    "fuel": ("aux.fuel.enabled",),
    "post-only": ("model.vit.post_only",),
}
ARMS = (*_ARM_KEYS, "overlap-fuel", "overlap-fuel-last")


def configure_arm(
    values: Mapping[str, Any], arm: str, experiments: Mapping[str, Any]
) -> dict[str, Any]:
    """Copy resolved R11 training values and apply only the declared change for this arm."""
    if arm not in ARMS:
        raise ValueError(f"unknown ViT arm {arm!r}, expected one of {ARMS}")
    if arm in ("overlap-fuel", "overlap-fuel-last"):
        # Both component configurations must pass their original validation.
        out = configure_arm(values, "overlap", experiments)
        fuel = configure_arm(values, "fuel", experiments)
        out["aux"]["fuel"] = fuel["aux"]["fuel"]
        if arm == "overlap-fuel-last":
            cfg = load_config(Path(__file__).resolve().parents[3] / "configs/vit_last_block.yaml")
            scale = float(cfg["last_block_lr_scale"])
            if not 0 < scale < 1:
                raise ValueError("last_block_lr_scale must be between zero and one")
            out["optimizer"]["last_block_lr_scale"] = scale
        return out
    base = values["model"]["vit"]
    if (
        base.get("cnn_path") is not None
        or base["canon_blocks"]
        or base.get("overlap_kernel_px") is not None
        or base.get("post_only")
        or values["aux"]["fuel"]["enabled"]
    ):
        raise ValueError("matched arms require the R11 base without other model changes")
    overrides = experiments["arms"][arm]
    if not isinstance(overrides, Mapping) or set(overrides) != set(_ARM_KEYS[arm]):
        raise ValueError(f"the {arm} arm requires these overrides: {_ARM_KEYS[arm]}")
    out = deepcopy(dict(values))
    for dotted, value in overrides.items():
        if arm in ("post-only", "fuel") and value is not True:
            raise ValueError(f"{dotted} must be true for the {arm} arm")
        if arm == "overlap" and (type(value) is not int or value < 3 or value % 2 == 0):
            raise ValueError(f"{dotted} must be an odd integer of at least 3 pixels")
        group, section, key = dotted.split(".")
        out[group][section][key] = value
    return out


def score_inner_fuel(
    model: "TwelveBand",
    cache: "Cache",
    inner_ids: Sequence[str],
    norm: Mapping[str, Sequence[float]],
    values: Mapping[str, Any],
    data_values: Mapping[str, Any],
) -> dict[str, Any]:
    """Pool held-out canonical pre-fire fuel predictions over the supplied inner fires.

    Count a pixel once on its native 30 m UTM grid. Apply the training date rule,
    the canonical pair observability mask, and the fuel ignore value. A class with
    zero union has null IoU and is omitted from the macro average.
    """
    import torch

    from burnmap.train import dataset, tiling
    from burnmap.train.cache import FIRE

    fuel_cfg = values["aux"]["fuel"]
    if not fuel_cfg["enabled"]:
        raise ValueError("inner fuel scoring requires the fuel arm")
    if len(set(inner_ids)) != len(inner_ids):
        raise ValueError("duplicate fire IDs in inner fuel validation")
    classes = int(fuel_cfg["classes"])
    ignore = int(fuel_cfg["ignore_index"])
    pre, _ = dataset.pair_roles(values, "canonical")
    confusion = np.zeros((classes, classes), dtype=np.int64)
    with_layer = eligible = scored = observable_px = 0
    device = next(model.parameters()).device

    def predict_classes(tiles: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(tiles).to(device=device, dtype=torch.float32)
        _, logits = model.forward_fuel(x)
        if logits.shape[1:3] != (2, classes):
            raise ValueError(f"fuel head returned unexpected date or class count: {logits.shape}")
        return logits[:, 0].argmax(dim=1).cpu().numpy()

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
            for event_id in inner_ids:
                entry = cache.entry(event_id)
                if entry["kind"] != FIRE:
                    raise ValueError(f"{event_id} is not a validation fire")
                if not entry.get("fuel"):
                    continue
                with_layer += 1
                if not entry.get("fuel_version") or not entry.get("t0"):
                    raise ValueError(f"{event_id} lacks the fuel version or fire date")
                if not dataset.fuel_slot_on(
                    entry["roles"][pre]["day"], entry["t0"], entry["fuel_version"]
                ):
                    continue
                eligible += 1
                item = dataset.whole_item(cache, event_id, "canonical", norm, values, data_values)
                truth = cache.load(event_id, "fuel")
                observable_px += int(item["observable"].sum())
                valid = item["observable"] & (truth != ignore)
                if not valid.any():
                    continue
                # Each tile contributes its central pixels. Stitching class IDs is exact
                # for this rule and avoids storing whole-fire maps for every class.
                pred = tiling.predict_whole_fire(item["x"], predict_classes, values["selection"])
                ids = classes * truth[valid].astype(np.int64) + pred[valid].astype(np.int64)
                confusion += np.bincount(ids, minlength=classes**2).reshape(classes, classes)
                scored += 1
    finally:
        model.train(was_training)

    intersection = confusion.diagonal()
    support = confusion.sum(axis=1)
    union = support + confusion.sum(axis=0) - intersection
    present = union > 0
    iou = np.divide(intersection, union, out=np.zeros(classes), where=present)
    pixels = int(support.sum())
    return {
        "fuel_macro_iou_inner": float(iou[present].mean()) if present.any() else None,
        "fuel_per_class_iou": [
            float(v) if has else None for v, has in zip(iou, present, strict=True)
        ],
        "fuel_class_support_px": support.tolist(),
        "fuel_confusion_true_by_pred": confusion.tolist(),
        "inner_fires": len(inner_ids),
        "fires_with_fuel_layer": with_layer,
        "date_eligible_fires": eligible,
        "scored_fires": scored,
        "eligible_observable_px": observable_px,
        "scored_px": pixels,
        "labelled_fraction_of_eligible_observable": pixels / observable_px
        if observable_px
        else None,
    }
