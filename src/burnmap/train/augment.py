"""Training augmentation. No torch.

A crop is a dict of arrays on one pixel window (rows north to south, columns west to east):

- "rho": float32 (2, 6, S, S), reflectance (unitless) of the first and the second date, NaN
  where a date is nodata;
- "y": uint8 (S, S), the pair label (255 = ignore);
- optional "fuel": uint8 (S, S), fuel group or 255; optional "bdist": float32 (S, S), the
  scaled signed boundary distance of run R8.

`augment` changes the crop in this order, all values from the `augment` section of
configs/train_v1.yaml:

1. radiometry, on valid pixels only: rho' = g_d * rho + e_{d,b}, with one gain g_d ~
   U(`gain`) per date for all bands, and one offset e_{d,b} ~ N(0, `noise_sd`^2) per date and
   band (reflectance). Nodata stays NaN.
2. with probability `dropout_p`, one rectangle set to nodata on all 6 bands of one date (the
   date with equal chance). Its height and width are each uniform in [1, floor(S *
   sqrt(`dropout_max_frac`))] pixels, so it covers at most `dropout_max_frac` of the crop, and
   its position is uniform in the crop. The label there becomes 255, and so does the fuel
   label (the fuel loss never scores a pixel that a date does not show). After
   standardization these pixels are 0, the value of SCL-masked pixels.
3. D4 (`d4`): one of the 8 rotations and reflections, the same for both dates, every band,
   the label, the fuel label and the boundary distance. A crop has no affine transform: it is
   a model input only.

Every draw is made in this order whether or not it changes the crop (for example with
`noise_sd` 0 in run R10), so two arms see the same rectangles and the same D4 transforms.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

D4_COUNT = 8  # 4 rotations x (no flip, flip)


@dataclass(frozen=True)
class AugmentDraw:
    """The random values of one crop."""

    gains: np.ndarray  # (dates,)
    offsets: np.ndarray  # (dates, bands), reflectance
    rect: tuple[int, int, int, int, int] | None  # (date, top, left, height, width) or None
    d4: int  # 0..7; 0 is the identity


def d4(array: np.ndarray, index: int) -> np.ndarray:
    """D4 transform `index` (0..7) on the last two axes: rotate by 90 degrees (index % 4)
    times, then flip the columns when index >= 4. Returns a contiguous copy."""
    index = int(index)
    if not 0 <= index < D4_COUNT:
        raise ValueError(f"the D4 index must be in [0, {D4_COUNT}), got {index}")
    out = np.rot90(array, index % 4, axes=(-2, -1))
    if index >= 4:
        out = np.flip(out, axis=-1)
    return np.ascontiguousarray(out)


def d4_inverse(index: int) -> int:
    """The D4 index that undoes `index`."""
    index = int(index)
    return (4 - index) % 4 if index < 4 else index  # a reflection is its own inverse


def draw(
    rng: np.random.Generator, aug_cfg: Mapping[str, Any], dates: int, bands: int, size: int
) -> AugmentDraw:
    """The random values of one crop of `size` x `size` pixels, in a fixed order."""
    lo, hi = (float(v) for v in aug_cfg["gain"])
    if lo > hi or lo <= 0:
        raise ValueError(f"augment.gain must be [low, high] with 0 < low <= high: {lo, hi}")
    noise_sd = float(aug_cfg["noise_sd"])
    p, max_frac = float(aug_cfg["dropout_p"]), float(aug_cfg["dropout_max_frac"])
    if noise_sd < 0 or not 0 <= p <= 1 or not 0 < max_frac <= 1:
        raise ValueError(f"augment values out of range: {dict(aug_cfg)}")
    gains = rng.uniform(lo, hi, size=dates)
    offsets = rng.normal(0.0, 1.0, size=(dates, bands)) * noise_sd
    longest = max(1, int(math.floor(size * math.sqrt(max_frac))))
    on = bool(rng.random() < p)
    date = int(rng.integers(dates))
    height, width = int(rng.integers(1, longest + 1)), int(rng.integers(1, longest + 1))
    top, left = int(rng.integers(0, size - height + 1)), int(rng.integers(0, size - width + 1))
    index = int(rng.integers(D4_COUNT))
    return AugmentDraw(
        gains=gains,
        offsets=offsets,
        rect=(date, top, left, height, width) if on else None,
        d4=index if bool(aug_cfg["d4"]) else 0,
    )


def augment(
    crop: Mapping[str, np.ndarray],
    rng: np.random.Generator,
    aug_cfg: Mapping[str, Any],
    ignore: int,
    fuel_ignore: int | None = None,
) -> tuple[dict[str, np.ndarray], AugmentDraw]:
    """Augment one crop (see the module docstring). Returns (new crop, the draws).

    `ignore` is `labels.ignore` (255) and `fuel_ignore` is `aux.fuel.ignore_index`; it is
    needed when the crop has "fuel". The input arrays are not changed.
    """
    if "fuel" in crop and fuel_ignore is None:
        raise ValueError("a crop with a fuel label needs fuel_ignore (aux.fuel.ignore_index)")
    rho = np.array(crop["rho"], dtype=np.float32, copy=True)
    if rho.ndim != 4 or rho.shape[-1] != rho.shape[-2]:
        raise ValueError(f"rho must have shape (dates, bands, S, S), got {rho.shape}")
    dates, bands, size, _ = rho.shape
    values = draw(rng, aug_cfg, dates, bands, size)
    out: dict[str, np.ndarray] = {k: np.array(v, copy=True) for k, v in crop.items() if k != "rho"}

    gains = values.gains.astype(np.float32)[:, None, None, None]
    offsets = values.offsets.astype(np.float32)[:, :, None, None]
    rho = rho * gains + offsets  # NaN (nodata) stays NaN
    if values.rect is not None:
        date, top, left, height, width = values.rect
        window = np.s_[top : top + height, left : left + width]
        rho[date, :, window[0], window[1]] = np.nan
        out["y"][window] = ignore
        if "fuel" in out:
            out["fuel"][window] = fuel_ignore
    out["rho"] = rho
    for key in list(out):
        out[key] = d4(out[key], values.d4)
    return out, values
