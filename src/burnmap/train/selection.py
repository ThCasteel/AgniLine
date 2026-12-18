"""Selection metric. No torch.

The selection IoU of a fire is the gate IoU: the logit is thresholded, then the gate
evaluator post-processes the mask (`evaluate.postprocess`) and scores it on the pixels whose
label is not `ignore` (`evaluate.raster_metrics`). The selection metric is the mean IoU over
fires.
"""

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from burnmap.train import evaluate


def logit_threshold(p: float) -> float:
    """The logit of probability `p`: log(p / (1 - p)). p must lie in (0, 1).

    sigmoid(logit) >= p exactly when logit >= logit_threshold(p), so the prediction needs no
    exponential and cannot overflow.
    """
    p = float(p)
    if not 0.0 < p < 1.0:
        raise ValueError(f"the threshold must lie in (0, 1), got {p}")
    return math.log(p / (1.0 - p))


def fire_selection_row(
    logit: np.ndarray,
    observable: np.ndarray,
    label: np.ndarray,
    train_cfg: Mapping[str, Any],
    labels_cfg: Mapping[str, Any],
) -> dict[str, Any]:
    """Selection row of one fire: empty flag, predicted pixels, IoU, omission, commission.

    All arrays are (H, W) on the fire grid (fire UTM, EPSG:326zz, 30 m pixels): `logit` is the
    whole-fire model output, `observable` is True where both dates are valid, and `label` holds
    the burned, unburned and ignore classes of `labels_cfg` (the `labels` section of
    configs/data_v1.yaml). `train_cfg` gives `threshold` (a probability) and `evaluator`.
    The IoU equals the IoU of `evaluate.evaluate_fire` for the same thresholded prediction.
    """
    logit, label = np.asarray(logit), np.asarray(label)
    observable = np.asarray(observable).astype(bool, copy=False)
    if logit.ndim != 2 or logit.shape != observable.shape or logit.shape != label.shape:
        raise ValueError(
            f"logit, observable and label must share one (H, W) shape: "
            f"{logit.shape}, {observable.shape}, {label.shape}"
        )
    pred = logit >= logit_threshold(train_cfg["threshold"])
    mask = evaluate.postprocess(pred, observable, train_cfg["evaluator"])
    row: dict[str, Any] = {"empty": bool(not mask.any()), "pred_px": int(mask.sum())}
    row.update(evaluate.raster_metrics(mask, label, labels_cfg))
    return row


def selection_metric(rows: list[dict[str, Any]]) -> float:
    """Mean per-fire IoU over the selection rows (`evaluate.summarize`).

    Every row must carry a finite IoU, so that no fire drops out of the mean silently.
    """
    if not rows:
        raise ValueError("no selection rows")
    missing = [i for i, row in enumerate(rows) if not np.isfinite(row.get("iou", np.nan))]
    if missing:
        raise ValueError(f"rows without a finite IoU: {missing}")
    return float(evaluate.summarize(rows)["mean_iou"])
