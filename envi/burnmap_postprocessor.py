"""ENVI postprocessor of the burnmap model.

ENVI calls postprocessor() one time for each chip, after the model runs.
This file runs in the ENVI sandbox. It imports only modules that the sandbox allows (numpy).

Input: data[0] with shape [1, 1, ROWS, COLUMNS], the burn logit of the model.

Output: one array with shape [1, ROWS, COLUMNS, 2], float32, in the ENVI pixel-segmentation
format. Class 0 is Unburned and class 1 is Burned:

    p = sigmoid(logit)        output[..., 0] = 1 - p        output[..., 1] = p

The two values of a pixel sum to 1. A pixel that is nodata on the pre-fire or on the post-fire
image (shared["nodata_mask"], set by preprocessor()) gets Unburned = 1 and Burned = 0.

This file has no constants. p >= 0.5 is the same test as logit >= 0 (the threshold of the
training pipeline), except for |logit| below about 1e-7, where float32 rounding gives p = 0.5.
"""

import numpy as np

NODATA_KEY = "nodata_mask"


def postprocessor(data, metadata, shared, **kwargs):
    """Convert the model logit [1, 1, ROWS, COLUMNS] to probabilities [1, ROWS, COLUMNS, 2]."""
    logit = np.asarray(data[0], dtype=np.float64)
    if logit.ndim != 4 or logit.shape[0] != 1 or logit.shape[1] != 1:
        raise ValueError(f"The model output has shape {logit.shape}; need [1, 1, ROWS, COLUMNS].")
    # sigmoid(v) = (1 + tanh(v / 2)) / 2. tanh does not overflow for a large logit.
    half = np.tanh(0.5 * logit[:, 0])
    probabilities = np.empty((*half.shape, 2), dtype=np.float32)
    probabilities[..., 0] = 0.5 * (1.0 - half)
    probabilities[..., 1] = 0.5 * (1.0 + half)
    mask = shared.get(NODATA_KEY) if isinstance(shared, dict) else None
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != half.shape:
            raise ValueError(f"The nodata mask has shape {mask.shape}; need {half.shape}.")
        probabilities[mask, 0] = 1.0
        probabilities[mask, 1] = 0.0
    return [np.ascontiguousarray(probabilities)]
