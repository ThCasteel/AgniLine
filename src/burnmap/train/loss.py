"""Training losses.

Every value comes from configs/train_v1.yaml (`loss`, `aux.fuel`) and the `labels` section of
configs/data_v1.yaml. All losses are computed in float32, also under bf16 mixed precision.

Burn loss (every run): BCE with logits and `pos_weight`, plus soft Dice (`loss.dice`). Both
use only the pixels whose label is not `labels.ignore` (255). `pos_weight` is estimated from
training crops of fires only (`dataset.estimate_pos_weight`). The Dice term is computed
over all valid pixels of the batch: 1 - 2 sum(p t) / max(sum(p) + sum(t), tiny), p =
sigmoid(logit), t the target (the smp default: no smoothing term). A batch with no burned and
no predicted pixel gives a Dice term of 1 with no gradient; BCE then lowers the predictions.

Boundary loss (run R8, `loss.boundary.enabled`): the boundary loss
of Kervadec et al. (2019), mean over valid pixels of sigmoid(logit) * phi, with phi the signed
distance to the label boundary (negative inside the burn), clipped to +-`clip_px` pixels and
divided by `clip_px` (the batch key "bdist", built by the dataset). Its weight rises linearly
from `weight` / `ramp_epochs` in epoch 0 to `weight` from epoch `ramp_epochs` - 1 on, so the
region losses lead at the start (Kervadec's rebalancing). Total = BCE + Dice + w(epoch) * L_b.

Fuel loss (run R12, `aux.fuel.enabled`): cross-entropy of the fuel logits (B, 2, K, H, W)
against "fuel" (B, H, W), with label smoothing `aux.fuel.label_smoothing` and ignore index
`aux.fuel.ignore_index`, only in the date slots where "fuel_on" (B, 2) is true. Total = burn
loss + `aux.fuel.weight` * cross-entropy. A batch with no fuel target adds 0.
"""

from collections.abc import Mapping
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def _plane(logit: Tensor) -> Tensor:
    """Logits (B, 1, H, W) or (B, H, W) as float32 (B, H, W)."""
    if logit.ndim == 4 and logit.shape[1] == 1:
        logit = logit[:, 0]
    if logit.ndim != 3:
        raise ValueError(f"burn logits must be (B, 1, H, W) or (B, H, W), got {tuple(logit.shape)}")
    return logit.float()


def masked_bce(
    logit: Tensor, y: Tensor, pos_weight: float, labels_cfg: Mapping[str, Any]
) -> Tensor:
    """BCE with logits and `pos_weight` over the pixels whose label is not ignore (mean)."""
    logit = _plane(logit)
    if logit.shape != y.shape:
        raise ValueError(f"logit {tuple(logit.shape)} and label {tuple(y.shape)} differ")
    valid = y != labels_cfg["ignore"]
    if not bool(valid.any()):
        return logit.sum() * 0.0
    target = (y == labels_cfg["burned"]).float()
    weight = torch.tensor(float(pos_weight), dtype=torch.float32, device=logit.device)
    return F.binary_cross_entropy_with_logits(logit[valid], target[valid], pos_weight=weight)


def masked_dice(logit: Tensor, y: Tensor, labels_cfg: Mapping[str, Any]) -> Tensor:
    """Soft Dice loss over the valid pixels of the whole batch (see the module docstring)."""
    logit = _plane(logit)
    valid = (y != labels_cfg["ignore"]).float()
    p = torch.sigmoid(logit) * valid
    t = (y == labels_cfg["burned"]).float() * valid
    denominator = (p.sum() + t.sum()).clamp_min(torch.finfo(torch.float32).tiny)
    return 1.0 - 2.0 * (p * t).sum() / denominator


def boundary_term(logit: Tensor, y: Tensor, bdist: Tensor, labels_cfg: Mapping[str, Any]) -> Tensor:
    """Mean of sigmoid(logit) * bdist over the valid pixels (Kervadec et al. 2019)."""
    logit = _plane(logit)
    if bdist.shape != logit.shape:
        raise ValueError(f"bdist {tuple(bdist.shape)} and logit {tuple(logit.shape)} differ")
    valid = y != labels_cfg["ignore"]
    if not bool(valid.any()):
        return logit.sum() * 0.0
    return (torch.sigmoid(logit)[valid] * bdist.float()[valid]).mean()


def boundary_weight(boundary_cfg: Mapping[str, Any], epoch: int) -> float:
    """Weight of the boundary term in `epoch` (0-based): weight * min(1, (epoch + 1) / ramp)."""
    weight, ramp = float(boundary_cfg["weight"]), int(boundary_cfg["ramp_epochs"])
    if ramp < 1 or weight < 0:
        raise ValueError(f"loss.boundary needs weight >= 0 and ramp_epochs >= 1: {boundary_cfg}")
    return weight * min(1.0, (int(epoch) + 1) / ramp)


def fuel_term(
    fuel_logits: Tensor, fuel: Tensor, fuel_on: Tensor, fuel_cfg: Mapping[str, Any]
) -> Tensor:
    """Cross-entropy of the fuel head over the date slots with `fuel_on`.

    `fuel_logits` (B, 2, K, H, W), `fuel` (B, H, W) with values 0 to K - 1 or the ignore
    index, `fuel_on` bool (B, 2). Mean over the scored pixels of all slots; 0 when none.
    """
    if fuel_logits.ndim != 5:
        raise ValueError(f"fuel logits must be (B, 2, K, H, W), got {tuple(fuel_logits.shape)}")
    b, slots, k, height, width = fuel_logits.shape
    if k != int(fuel_cfg["classes"]) or fuel.shape != (b, height, width):
        raise ValueError(
            f"fuel logits {tuple(fuel_logits.shape)} and fuel {tuple(fuel.shape)} do not match "
            f"aux.fuel.classes = {fuel_cfg['classes']}"
        )
    if fuel_on.shape != (b, slots):
        raise ValueError(f"fuel_on must be (B, {slots}), got {tuple(fuel_on.shape)}")
    ignore = int(fuel_cfg["ignore_index"])
    target = fuel.long().unsqueeze(1).expand(b, slots, height, width).clone()
    target[~fuel_on.bool()] = ignore
    if not bool((target != ignore).any()):
        return fuel_logits.float().sum() * 0.0
    return F.cross_entropy(
        fuel_logits.float().reshape(b * slots, k, height, width),
        target.reshape(b * slots, height, width),
        ignore_index=ignore,
        label_smoothing=float(fuel_cfg["label_smoothing"]),
    )


class TrainingLoss(nn.Module):
    """The training loss of one run, called as `loss(output, batch) -> (total, parts)`.

    `output` is the model output in training mode: the logits, (logits, fuel_logits) with
    `aux.fuel.enabled`, or (logits, cnn_logits) with `model.vit.cnn_path.aux_weight` > 0
    (run R11f: total + aux_weight x (BCE + Dice of the CNN-path logits)). `batch` holds
    "y" and, as the run needs them, "bdist", "fuel" and "fuel_on" (the dataset contract).
    `parts` holds the detached terms for logging. The loop sets `epoch` at the start of every
    training epoch (boundary weight ramp).
    """

    takes_batch = True

    def __init__(
        self, train_cfg: Mapping[str, Any], labels_cfg: Mapping[str, Any], pos_weight: float
    ) -> None:
        super().__init__()
        loss_cfg = train_cfg["loss"]
        if loss_cfg.get("pos_weight_scope", "fires") != "fires":
            raise ValueError(f"loss.pos_weight_scope must be 'fires': {loss_cfg}")
        lo, hi = (float(v) for v in loss_cfg["pos_weight_clip"])
        if not lo <= float(pos_weight) <= hi:
            raise ValueError(f"pos_weight {pos_weight} is outside loss.pos_weight_clip {lo, hi}")
        self.labels_cfg = dict(labels_cfg)
        self.pos_weight = float(pos_weight)
        self.dice = bool(loss_cfg["dice"])
        boundary = loss_cfg["boundary"]
        self.boundary = dict(boundary) if bool(boundary.get("enabled", False)) else None
        if self.boundary is not None:
            boundary_weight(self.boundary, 0)  # checks the keys of the R8 definition
        fuel = train_cfg["aux"]["fuel"]
        self.fuel = dict(fuel) if bool(fuel["enabled"]) else None
        # Run R11f: the extra loss on the CNN-path logits, weight cnn_path.aux_weight.
        cnn = ((train_cfg.get("model") or {}).get("vit") or {}).get("cnn_path")
        weight = float(cnn["aux_weight"]) if cnn else 0.0
        self.aux_weight = weight if weight > 0 else None
        if self.fuel is not None and self.aux_weight is not None:
            raise ValueError("aux.fuel and model.vit.cnn_path.aux_weight cannot train together")
        self.epoch = 0

    def forward(self, output: Any, batch: Mapping[str, Tensor]) -> tuple[Tensor, dict[str, Tensor]]:
        fuel_logits: Tensor | None = None
        cnn_logits: Tensor | None = None
        if self.fuel is not None:
            if not isinstance(output, tuple | list) or len(output) != 2:
                raise ValueError("aux.fuel.enabled: the model must return (logits, fuel_logits)")
            logit, fuel_logits = output
        elif self.aux_weight is not None:
            if not isinstance(output, tuple | list) or len(output) != 2:
                raise ValueError("cnn_path.aux_weight > 0: the model must return two outputs")
            logit, cnn_logits = output
        else:
            if isinstance(output, tuple | list):
                raise ValueError("the model returned a tuple, but no training head is enabled")
            logit = output
        y = batch["y"]
        parts: dict[str, Tensor] = {"bce": masked_bce(logit, y, self.pos_weight, self.labels_cfg)}
        total = parts["bce"]
        if self.dice:
            parts["dice"] = masked_dice(logit, y, self.labels_cfg)
            total = total + parts["dice"]
        if self.boundary is not None:
            if "bdist" not in batch:
                raise KeyError("loss.boundary.enabled: the batch has no 'bdist'")
            parts["boundary"] = boundary_term(logit, y, batch["bdist"], self.labels_cfg)
            total = total + boundary_weight(self.boundary, self.epoch) * parts["boundary"]
        if self.fuel is not None:
            parts["fuel"] = fuel_term(fuel_logits, batch["fuel"], batch["fuel_on"], self.fuel)
            total = total + float(self.fuel["weight"]) * parts["fuel"]
        if cnn_logits is not None and self.aux_weight is not None:
            # The burn loss of the main output (BCE and Dice, no boundary term) on the CNN path.
            parts["cnn_bce"] = masked_bce(cnn_logits, y, self.pos_weight, self.labels_cfg)
            extra = parts["cnn_bce"]
            if self.dice:
                parts["cnn_dice"] = masked_dice(cnn_logits, y, self.labels_cfg)
                extra = extra + parts["cnn_dice"]
            total = total + self.aux_weight * extra
        return total, {name: value.detach() for name, value in parts.items()}
