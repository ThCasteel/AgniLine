"""The tile rule of ENVI's DeepLearningPixelClassification, emulated in numpy. No torch.

Observed on ENVI 6.3 + Deep Learning Runtime 4.0.1 (an ONNX Runtime emulation matched ENVI's CPU
output exactly on 150 x 230, 40 x 96 and 20 x 30 pixel rasters), with tile T, overlap m
(ConfigureOnnxModel TILE_OVERLAP) and stride S = T - 2m, all in pixels:

1. one axis of N pixels gets K = ceil(N / S) patches; patch k < K - 1 starts at k * S and the
   last patch starts at N - S (below 0 when N < S);
2. the model sees the tile of T pixels from (start - m), with numpy "reflect" values outside the
   raster;
3. the patch keeps the centre S x S pixels of the tile output; where patches overlap, the later
   patch in row-major order wins.

`burnmap.train.tiling` differs only in step 1: its last patch starts at (K - 1) * S, with extra
reflect padding beyond the raster. The two rules give the same output when N % S == 0 on both
axes, or when the model's receptive field is not wider than m. Otherwise they can differ in the
last S rows (columns) of the axis, the pixels that ENVI's last patch writes (`last_band_mask`;
`predict_envi_rule` on an unpadded raster).

The ENVI tool AgniLinePerimeter (envi_task/) therefore pads its model raster before ENVI tiles
it, so that ENVI's rule equals `burnmap.train.tiling` on every original pixel (the tile pad,
`tool_pad`). Per axis of N pixels, Q = 0 when N % S == 0, else Q = K * S - N + S, at the bottom
(right) only, numpy "reflect"; the output is cropped back to N. The padded axis has (K + 1) * S
pixels: ENVI's patches that write original pixels start at k * S as the pipeline's, with the
same tile inputs, and ENVI's last patch (at K * S) writes only pad pixels. No pad at the top or
the left, so the grid and the transform do not change. `predict_tool_rule` emulates the tool
(pad, ENVI's rule, crop); for a deterministic model it equals
`burnmap.train.tiling.predict_whole_fire` bit for bit. The tile pad needs S >= m (T >= 3 m); with
S < m it can fail, and `tool_pad` refuses it. Evidence: a 1-D index proof, 2-D checks, and a
probe on ROSE and OWYHEE (fold and shipped models: 0 logit difference). Run in ENVI 6.3 on CPU
(the installed tool): the probability equals `predict_tool_rule` bit for bit on every observed
pixel on First Point (also on two subsets with one axis of 384 px, so with no pad on that axis),
ROSE and OWYHEE.
"""

import math
from collections.abc import Callable

import numpy as np

from burnmap.train import tiling


def _ceil_div(n: int, d: int) -> int:
    return -(-n // d)


def patch_starts(n: int, stride_px: int) -> list[int]:
    """ENVI's patch starts in pixels along one axis of `n` pixels (the first kept pixel)."""
    if n < 1 or stride_px < 1:
        raise ValueError(f"need n >= 1 and stride_px >= 1: {n}, {stride_px}")
    count = _ceil_div(n, stride_px)
    return [k * stride_px for k in range(count - 1)] + [n - stride_px]


def last_band_mask(height: int, width: int, stride_px: int) -> np.ndarray:
    """(H, W) bool: the pixels where ENVI's rule and `burnmap.train.tiling` can differ.

    On an axis with N % S != 0 these are the rows (columns) from N - S on, which ENVI's last
    patch writes (the whole axis when N < S); nothing on an axis with N % S == 0.
    """
    mask = np.zeros((height, width), dtype=bool)
    if height % stride_px:
        mask[max(height - stride_px, 0) :, :] = True
    if width % stride_px:
        mask[:, max(width - stride_px, 0) :] = True
    return mask


def predict_envi_rule(
    x: np.ndarray,
    predict_tiles: Callable[[np.ndarray], np.ndarray],
    tile_px: int,
    margin_px: int,
    tile_batch: int,
) -> np.ndarray:
    """Logits on the input grid with ENVI's tile rule. Returns float32 (H, W).

    `x` is the (C, H, W) float32 model input (standardized, nodata already 0). `predict_tiles`
    takes (N, C, T, T) with N <= `tile_batch` and returns (N, T, T) or (N, 1, T, T). Sizes in
    pixels; the output pixel (r, c) is the input pixel (r, c) (same grid and transform).
    """
    stride = tile_px - 2 * margin_px
    if stride < 1 or margin_px < 0 or tile_batch < 1:
        raise ValueError(f"need tile > 2 * margin >= 0 and tile_batch >= 1: {tile_px, margin_px}")
    if x.ndim != 3 or x.dtype != np.float32:
        raise ValueError(f"x must be float32 (C, H, W), got {x.dtype} {x.shape}")
    _, height, width = x.shape
    rows, cols = patch_starts(height, stride), patch_starts(width, stride)
    # Room for the tile of every patch: a last patch can start up to S - 1 pixels before 0.
    pad = tile_px
    padded = np.pad(x, ((0, 0), (pad, pad), (pad, pad)), mode="reflect")
    out = np.full((height, width), np.nan, dtype=np.float32)
    origins = [(r, c) for r in rows for c in cols]  # row-major: the later patch wins
    for first in range(0, len(origins), tile_batch):
        chunk = origins[first : first + tile_batch]
        tiles = np.stack(
            [
                padded[:, pad + r - margin_px : pad + r - margin_px + tile_px][
                    :, :, pad + c - margin_px : pad + c - margin_px + tile_px
                ]
                for r, c in chunk
            ]
        )
        logits = np.asarray(predict_tiles(np.ascontiguousarray(tiles)))
        if logits.ndim == 4 and logits.shape[1] == 1:
            logits = logits[:, 0]
        if logits.shape != (len(chunk), tile_px, tile_px):
            raise ValueError(f"predict_tiles returned {logits.shape}; expected (N, T, T)")
        for (r, c), logit in zip(chunk, logits, strict=True):
            r0, c0 = max(r, 0), max(c, 0)
            r1, c1 = min(r + stride, height), min(c + stride, width)
            out[r0:r1, c0:c1] = logit[
                margin_px + r0 - r : margin_px + r1 - r, margin_px + c0 - c : margin_px + c1 - c
            ]
    if np.isnan(out).any():
        raise AssertionError("the ENVI tile rule left pixels without a value")
    return out


def tool_pad(n: int, tile_px: int, margin_px: int) -> int:
    """The bottom (right) reflect pad in pixels of the ENVI tool for an axis of `n` px.

    With S = `tile_px` - 2 * `margin_px` and K = ceil(n / S): 0 when n % S == 0, else
    K * S - n + S. The helper of the tool (envi_task/burnmap_envi.py `tile_pad`) uses the same
    rule. Raises ValueError unless n >= 1, `margin_px` >= 0 and S >= max(`margin_px`, 1)
    (`tile_px` >= 3 * `margin_px`).
    """
    stride = tile_px - 2 * margin_px
    if n < 1 or margin_px < 0 or stride < max(margin_px, 1):
        raise ValueError(
            f"need n >= 1, margin_px >= 0 and tile_px >= 3 * margin_px (stride >= margin >= 0, "
            f"stride >= 1): n {n}, tile_px {tile_px}, margin_px {margin_px}"
        )
    if n % stride == 0:
        return 0
    return _ceil_div(n, stride) * stride - n + stride


def predict_tool_rule(
    x: np.ndarray,
    predict_tiles: Callable[[np.ndarray], np.ndarray],
    tile_px: int,
    margin_px: int,
    tile_batch: int,
) -> np.ndarray:
    """Logits on the input grid as the ENVI tool gets them. Returns float32 (H, W).

    The tile pad (`tool_pad`, numpy "reflect" at the bottom and the right), ENVI's rule
    (`predict_envi_rule`) on the padded raster, then the crop to (H, W). Arguments as
    `predict_envi_rule`; sizes in pixels. The output pixel (r, c) is the input pixel (r, c): same
    grid and transform. The tool pads its int32 DN raster before the preprocessor; the steps of
    the preprocessor are per pixel, so this pad of the standardized input gives the same tile
    inputs (bit-equal on ROSE and OWYHEE). Not covered: an SCL cloud
    dilation that ENVI may run per chip.
    """
    if x.ndim != 3:
        raise ValueError(f"x must be float32 (C, H, W), got {x.dtype} {x.shape}")
    _, height, width = x.shape
    pad_rows = tool_pad(height, tile_px, margin_px)
    pad_cols = tool_pad(width, tile_px, margin_px)
    padded = np.pad(x, ((0, 0), (0, pad_rows), (0, pad_cols)), mode="reflect")
    out = predict_envi_rule(padded, predict_tiles, tile_px, margin_px, tile_batch)
    return np.ascontiguousarray(out[:height, :width])


# Tile blend c2e (configs/inference_v1.yaml tile_blend). Two passes of the tile rule, the second on
# the input with a reflect pad of h = shift_px = S / 2 px at the top and the left, blended with
# Hann-ratio weights. (a) The rule on the raw logits is the pipeline's own
# `burnmap.train.tiling.predict_whole_fire_c2e`. (b) `predict_c2e_tool` is the ENVI tool's path:
# per pass the tile pad and ENVI's rule (`predict_tool_rule`), the postprocessor, the logit
# rebuilt from the class bands and clipped to +-LOGIT_SATURATION (`class_logit`; equal to the raw
# logit within about 1e-7 for |logit| <= 20 and 2.5e-6 for |logit| <= 25, less exact above), the
# blend with the weights of `tiling.blend_weights` and the postprocessor formula. The helper of
# the tool (envi_task/burnmap_envi.py `blend_passes`) must equal (b) bit for bit.


def blend_weights(height: int, width: int, stride_px: int) -> np.ndarray:
    """The weight of the first pass, float64 (H, W): w = a(i) a(j) / (a(i) a(j) + (1 - a(i))
    (1 - a(j))) with a = `burnmap.train.tiling.blend_weights` per row i and column j, the
    expressions of `tiling.predict_whole_fire_c2e`."""
    a_rows = tiling.blend_weights(height, stride_px)
    a_cols = tiling.blend_weights(width, stride_px)
    first = np.outer(a_rows, a_cols)
    second = np.outer(1.0 - a_rows, 1.0 - a_cols)
    return first / (first + second)


def blend_logits(now: np.ndarray, shift: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """w * now + (1 - w) * shift in float64, then float32 (H, W), as
    `tiling.predict_whole_fire_c2e`. Finite inputs only (`class_logit` clips the rebuilt
    logits)."""
    first, second = now.astype(np.float64), shift.astype(np.float64)
    return (weight * first + (1.0 - weight) * second).astype(np.float32)


# The largest |logit| that float64 tanh tells from 1 (unitless, about 37.43): 2 atanh(1 - 2**-53).
# The helper of the tool (envi_task/burnmap_envi.py _LOGIT_SATURATION) uses the same expression.
LOGIT_SATURATION = 2.0 * math.atanh(math.nextafter(1.0, 0.0))


def class_logit(unburned: np.ndarray, burned: np.ndarray) -> np.ndarray:
    """log(burned) - log(unburned) in float64, clipped to [-LOGIT_SATURATION, +LOGIT_SATURATION]
    (a band of exactly 0 gives the limit). The logit rebuilt from the postprocessor's float32
    class bands: within about 1e-7 of the model's logit for |logit| up to about 25, less exact
    above (the float64 tanh of the postprocessor loses digits near +-1)."""
    with np.errstate(divide="ignore"):
        logit = np.log(burned.astype(np.float64)) - np.log(unburned.astype(np.float64))
    return np.clip(logit, -LOGIT_SATURATION, LOGIT_SATURATION)


def class_bands(logit: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The postprocessor formula: (unburned, burned) float32 of a float32 logit,
    half = tanh(0.5 * float64(logit)), unburned = 0.5 (1 - half), burned = 0.5 (1 + half)."""
    half = np.tanh(0.5 * logit.astype(np.float64))
    return (0.5 * (1.0 - half)).astype(np.float32), (0.5 * (1.0 + half)).astype(np.float32)


def predict_c2e_tool(
    x: np.ndarray,
    nodata: np.ndarray,
    predict_tiles: Callable[[np.ndarray], np.ndarray],
    tile_px: int,
    margin_px: int,
    tile_batch: int,
    postprocess: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
    shift_px: int,
) -> dict[str, np.ndarray]:
    """(b) The tile blend as the ENVI tool makes it. Returns {"unburned", "burned"} float32,
    "observed" bool (H, W), and per pass "now" and "shift": (unburned, burned) on the grid.

    Pass 1: `predict_tool_rule` (tile pad, ENVI's rule, crop) on `x`, then `postprocess`.
    Pass 2: `x` and `nodata` with a reflect pad of h = `shift_px` px (tile_blend.shift_px, which
    tiling.check_blend makes S // 2) at the top and the left, then
    `predict_tool_rule` and `postprocess` on the padded raster, then rows and columns
    [h, h + H) x [h, h + W). `postprocess(logit, nodata)` gives the class bands (unburned,
    burned) as the rendered ENVI postprocessor ((1, 0) at nodata). Then per pass `class_logit`,
    `blend_logits` with `blend_weights`, `class_bands`; a pixel has no observation only when
    both passes give exactly (1, 0), and it gets (1, 0). The tool pads its int32 DN stack before
    the preprocessor; the preprocessor is per pixel (also its nodata mask), so padding the
    model input gives the same tile inputs (not covered: an SCL dilation that ENVI may run per
    chip).
    """
    h = int(shift_px)
    _, height, width = x.shape
    now = postprocess(predict_tool_rule(x, predict_tiles, tile_px, margin_px, tile_batch), nodata)
    shifted = np.pad(x, ((0, 0), (h, 0), (h, 0)), mode="reflect")
    shifted_nodata = np.pad(nodata, ((h, 0), (h, 0)), mode="reflect")
    logit = predict_tool_rule(shifted, predict_tiles, tile_px, margin_px, tile_batch)
    shift = tuple(
        np.ascontiguousarray(band[h : h + height, h : h + width])
        for band in postprocess(logit, shifted_nodata)
    )
    seen = ~((now[0] == 1.0) & (now[1] == 0.0)) | ~((shift[0] == 1.0) & (shift[1] == 0.0))
    weight = blend_weights(height, width, tile_px - 2 * margin_px)
    blended = blend_logits(class_logit(*now), class_logit(*shift), weight)
    unburned, burned = class_bands(blended)
    unburned[~seen] = 1.0
    burned[~seen] = 0.0
    return {"unburned": unburned, "burned": burned, "observed": seen, "now": now, "shift": shift}
