"""Whole-fire tiled inference. No torch.

The rule, with m = margin and s = stride (pixels), tile = s + 2m:

1. pad the (C, H, W) input once with numpy "reflect", widths (m, m + ceil(H/s)*s - H) on the
   rows and (m, m + ceil(W/s)*s - W) on the columns;
2. cut tiles of tile x tile pixels at padded origins (i*s, j*s);
3. keep rows and columns [m, m + s) of each tile's output and write them to output rows
   [i*s, i*s + s) and columns [j*s, j*s + s);
4. crop the output to (H, W).

Every kept pixel sees at least m pixels of context on each side. The padding beyond m pixels
still changes edge pixels through the receptive field, so the ENVI tiler copies this rule
exactly. The output is on the input grid: same shape, same CRS and same transform.

Tile blend "c2e" (`tile_blend` of configs/inference_v1.yaml). The rule above keeps one tile
per output pixel, so a tile with much reflect padding gives a step in the logits at a tile
seam. c2e runs the rule twice and blends:

1. L_now = the rule above on x;
2. L_shift = the rule above on x reflect-padded by h = S/2 pixels at the top and left only,
   cropped back to rows and columns [h, h + H) and [h, h + W);
3. a(k) = sin(pi ((k mod S) + 0.5) / S)^2 on each axis, w = a(i) a(j) / (a(i) a(j) +
   (1 - a(i)) (1 - a(j))), L = w L_now + (1 - w) L_shift in float64, then float32.

w is near 1 at the centre of a current tile and near 0 at its seam, where the shifted grid has
its centre. The ENVI tool implements the same rule. Training and the gates used the rule above
only (`selection` of configs/train_v1.yaml); c2e is the inference rule after training.
"""

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

BLEND_NONE = "none"  # tile_blend.method: the rule of `selection` only
BLEND_C2E = "c2e"  # tile_blend.method: two grids, Hann-ratio weights
BLEND_METHODS = (BLEND_NONE, BLEND_C2E)

WholeFire = Callable[
    [np.ndarray, Callable[[np.ndarray], np.ndarray], Mapping[str, Any]], np.ndarray
]


def _ceil_div(n: int, d: int) -> int:
    return -(-n // d)


def pad_widths(n: int, margin_px: int, stride_px: int) -> tuple[int, int]:
    """Reflect-padding widths (before, after) in pixels for one axis of length `n` pixels.

    before = m; after = m + ceil(n/s)*s - n, with m = `margin_px` and s = `stride_px`.
    """
    if n < 1 or stride_px < 1 or margin_px < 0:
        raise ValueError(f"need n >= 1, stride_px >= 1, margin_px >= 0: {n, stride_px, margin_px}")
    return margin_px, margin_px + _ceil_div(n, stride_px) * stride_px - n


def tile_origins(n: int, stride_px: int) -> list[int]:
    """Tile origins in pixels of the padded axis: i*s for i < ceil(n/s), with s = `stride_px`.

    Origin i*s in the padded array is also the first output pixel that tile i writes.
    """
    if n < 1 or stride_px < 1:
        raise ValueError(f"need n >= 1 and stride_px >= 1: {n}, {stride_px}")
    return [i * stride_px for i in range(_ceil_div(n, stride_px))]


def _tile_settings(sel_cfg: Mapping[str, Any]) -> tuple[int, int, int, int]:
    tile, margin = int(sel_cfg["tile_px"]), int(sel_cfg["margin_px"])
    stride, batch = int(sel_cfg["stride_px"]), int(sel_cfg["tile_batch"])
    if tile != stride + 2 * margin:
        raise ValueError(
            f"selection.tile_px ({tile}) must equal stride_px + 2 * margin_px "
            f"({stride} + 2 * {margin})"
        )
    if sel_cfg["padding"] != "reflect":
        raise ValueError(f"selection.padding must be 'reflect', got {sel_cfg['padding']!r}")
    if stride < 1 or margin < 0 or batch < 1:
        raise ValueError(f"need stride_px >= 1, margin_px >= 0, tile_batch >= 1: {sel_cfg}")
    return tile, margin, stride, batch


def predict_whole_fire(
    x: np.ndarray,
    predict_tiles: Callable[[np.ndarray], np.ndarray],
    sel_cfg: Mapping[str, Any],
) -> np.ndarray:
    """Logits for a whole fire from a tile model. Returns float32 (H, W) on the input grid.

    `x` is the (C, H, W) float32 model input on the fire grid (fire UTM, EPSG:326zz, 30 m
    pixels): standardized, with nodata already set to 0. `predict_tiles` takes a float32 batch
    (N, C, T, T) with N <= `tile_batch` and returns logits (N, T, T) or (N, 1, T, T).
    `sel_cfg` is the `selection` section of configs/train_v1.yaml (`tile_px`, `margin_px`,
    `stride_px`, `padding`, `tile_batch`; sizes in pixels). The output pixel (r, c) is the
    input pixel (r, c): the grid and the affine transform do not change.
    """
    tile, margin, stride, batch = _tile_settings(sel_cfg)
    if x.ndim != 3:
        raise ValueError(f"x must have shape (C, H, W), got {x.shape}")
    if x.dtype != np.float32:
        raise ValueError(f"x must be float32 (standardized), got {x.dtype}")
    _, height, width = x.shape
    if height < 1 or width < 1:
        raise ValueError(f"x has an empty spatial axis: {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError("x has non-finite values; nodata must be 0 after standardization")

    padded = np.pad(
        x,
        ((0, 0), pad_widths(height, margin, stride), pad_widths(width, margin, stride)),
        mode="reflect",
    )
    rows, cols = tile_origins(height, stride), tile_origins(width, stride)
    out = np.empty((len(rows) * stride, len(cols) * stride), dtype=np.float32)
    origins = [(oy, ox) for oy in rows for ox in cols]
    for start in range(0, len(origins), batch):
        chunk = origins[start : start + batch]
        tiles = np.stack([padded[:, oy : oy + tile, ox : ox + tile] for oy, ox in chunk])
        logits = np.asarray(predict_tiles(tiles))
        if logits.ndim == 4 and logits.shape[1] == 1:
            logits = logits[:, 0]
        if logits.shape != (len(chunk), tile, tile):
            raise ValueError(
                f"predict_tiles returned shape {logits.shape}; expected "
                f"({len(chunk)}, {tile}, {tile}) or ({len(chunk)}, 1, {tile}, {tile})"
            )
        for (oy, ox), logit in zip(chunk, logits, strict=True):
            out[oy : oy + stride, ox : ox + stride] = logit[
                margin : margin + stride, margin : margin + stride
            ]
    return np.ascontiguousarray(out[:height, :width])


def blend_weights(n: int, stride_px: int) -> np.ndarray:
    """a(k) = sin(pi ((k mod S) + 0.5) / S)^2 for k = 0 .. n-1 pixels, S = `stride_px`.

    float64, strictly between 0 and 1: near 1 at the centre of a tile of the current grid and
    near 0 at its seam.
    """
    if n < 1 or stride_px < 1:
        raise ValueError(f"need n >= 1 and stride_px >= 1: {n}, {stride_px}")
    k = np.arange(n, dtype=np.float64) % stride_px
    return np.sin(np.pi * (k + 0.5) / stride_px) ** 2


def check_blend(blend_cfg: Mapping[str, Any], sel_cfg: Mapping[str, Any]) -> tuple[str, int]:
    """(method, shift_px) of `tile_blend` (configs/inference_v1.yaml), checked against
    `selection` of configs/train_v1.yaml: method in BLEND_METHODS; for c2e, shift_px must be
    selection.stride_px // 2 (the weights assume a half-stride shift). Raises ValueError."""
    method = str(blend_cfg["method"])
    if method not in BLEND_METHODS:
        raise ValueError(f"tile_blend.method {method!r}; expected one of {list(BLEND_METHODS)}")
    _, _, stride, _ = _tile_settings(sel_cfg)
    shift = int(blend_cfg["shift_px"])
    if method == BLEND_C2E and shift != stride // 2:
        raise ValueError(
            f"tile_blend.shift_px is {shift}; c2e needs selection.stride_px // 2 = {stride // 2}"
        )
    return method, shift


def predict_whole_fire_c2e(
    x: np.ndarray,
    predict_tiles: Callable[[np.ndarray], np.ndarray],
    sel_cfg: Mapping[str, Any],
    shift_px: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Logits of the c2e blend and of the current rule: (L, L_now), float32 (H, W) each.

    `x`, `predict_tiles` and `sel_cfg` are as for `predict_whole_fire`; `shift_px` is
    `tile_blend.shift_px` (h = selection.stride_px // 2 pixels). L_now is exactly
    `predict_whole_fire(x, ...)`, so a caller gets the current rule at no extra model call.
    Both outputs are on the input grid (fire UTM, 30 m pixels): same shape and transform.
    """
    _, _, stride, _ = _tile_settings(sel_cfg)
    h = int(shift_px)
    if h != stride // 2:
        raise ValueError(f"shift_px is {h}; c2e needs selection.stride_px // 2 = {stride // 2}")
    l_now = predict_whole_fire(x, predict_tiles, sel_cfg)  # also checks x
    _, height, width = x.shape
    shifted = np.pad(x, ((0, 0), (h, 0), (h, 0)), mode="reflect")
    l_shift = predict_whole_fire(shifted, predict_tiles, sel_cfg)[h : h + height, h : h + width]
    a_row, a_col = blend_weights(height, stride), blend_weights(width, stride)
    w_now = np.outer(a_row, a_col)
    w_shift = np.outer(1.0 - a_row, 1.0 - a_col)
    w = w_now / (w_now + w_shift)
    blended = w * l_now.astype(np.float64) + (1.0 - w) * l_shift.astype(np.float64)
    return np.ascontiguousarray(blended.astype(np.float32)), l_now


def whole_fire_rule(blend_cfg: Mapping[str, Any] | None, sel_cfg: Mapping[str, Any]) -> WholeFire:
    """The whole-fire function of `tile_blend`: `predict_whole_fire` for method none (or no
    blend config), else the c2e logits. The result has the signature of `predict_whole_fire`."""
    if blend_cfg is None:
        return predict_whole_fire
    method, shift = check_blend(blend_cfg, sel_cfg)
    if method == BLEND_NONE:
        return predict_whole_fire

    def c2e(x, predict_tiles, sel):
        return predict_whole_fire_c2e(x, predict_tiles, sel, shift)[0]

    return c2e
