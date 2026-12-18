"""Cloud and quality masks.

Hard-invalid pixels become nodata. Flag-only conditions go to the uint8 QA raster:
bit 0 shadow-suspect, bit 1 water, bit 2 warped from another UTM zone, bit 4 SCL unclassified.
All arrays are on the fire grid; QA layers reach it with nearest resampling.
"""

from typing import Any

import numpy as np
from scipy import ndimage

from burnmap.imagery.radiometry import stored_to_reflectance


def dilate(mask: np.ndarray, pixels: int) -> np.ndarray:
    """Binary dilation by `pixels` grid pixels with a square window (1 px -> 3 x 3)."""
    if pixels <= 0:
        return mask.copy()
    size = 2 * pixels + 1
    return ndimage.binary_dilation(mask, structure=np.ones((size, size), dtype=bool))


def scl_invalid(scl: np.ndarray, s2_cfg: dict[str, Any]) -> np.ndarray:
    """Hard-invalid mask from the Sentinel-2 scene classification, dilated by one pixel."""
    return dilate(np.isin(scl, s2_cfg["scl_invalid"]), int(s2_cfg["scl_dilate_px"]))


def fmask_bit(fmask: np.ndarray, bit: int) -> np.ndarray:
    return (fmask >> bit) & 1 == 1


def fmask_aerosol_level(fmask: np.ndarray, hls_cfg: dict[str, Any]) -> np.ndarray:
    """Aerosol level 0-3 from the two Fmask aerosol bits."""
    bits = hls_cfg["fmask_bits"]
    low = (fmask >> bits["aerosol_low"]) & 1
    high = (fmask >> bits["aerosol_high"]) & 1
    return (high << 1) | low


def fmask_invalid(fmask: np.ndarray, hls_cfg: dict[str, Any]) -> np.ndarray:
    """Hard-invalid mask from HLS Fmask: cloud, adjacent, snow, aerosol level 3, fill."""
    bits = hls_cfg["fmask_bits"]
    bad = fmask == hls_cfg["fmask_fill"]
    for name in hls_cfg["fmask_invalid_bits"]:
        bad |= fmask_bit(fmask, bits[name])
    bad |= fmask_aerosol_level(fmask, hls_cfg) == hls_cfg["fmask_invalid_aerosol_level"]
    return bad


def mndwi(stored: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    """MNDWI = (green - swir16) / (green + swir16), float32; NaN where undefined."""
    rho = stored_to_reflectance(stored, cfg["conventions"]["reflectance"])
    green = rho[cfg["bands"].index("green")]
    swir16 = rho[cfg["bands"].index("swir16")]
    total = green + swir16
    with np.errstate(invalid="ignore", divide="ignore"):
        index = (green - swir16) / total
    index[~np.isfinite(index)] = np.nan
    return index


def _water(stored: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    index = mndwi(stored, cfg)
    with np.errstate(invalid="ignore"):
        return index > float(cfg["mndwi_water_min"])


def s2_qa(
    scl: np.ndarray, stored: np.ndarray, cfg: dict[str, Any], warped: np.ndarray | None = None
) -> np.ndarray:
    """QA raster for the `s2l2a` tier (uint8, shape (H, W))."""
    s2, bits = cfg["s2l2a"], cfg["qa_bits"]
    qa = np.zeros(scl.shape, dtype=np.uint8)
    qa |= np.isin(scl, s2["scl_shadow"]).astype(np.uint8) << bits["shadow_suspect"]
    water = np.isin(scl, s2["scl_water"]) | _water(stored, cfg)
    qa |= water.astype(np.uint8) << bits["water"]
    qa |= np.isin(scl, s2["scl_unclassified"]).astype(np.uint8) << bits["scl_unclassified"]
    if warped is not None:
        qa |= warped.astype(np.uint8) << bits["warped"]
    return qa


def hls_qa(
    fmask: np.ndarray, stored: np.ndarray, cfg: dict[str, Any], warped: np.ndarray | None = None
) -> np.ndarray:
    """QA raster for the `hls` tier (uint8, shape (H, W))."""
    hls, bits = cfg["hls"], cfg["qa_bits"]
    not_fill = fmask != hls["fmask_fill"]
    qa = np.zeros(fmask.shape, dtype=np.uint8)
    shadow = fmask_bit(fmask, hls["fmask_bits"]["shadow"]) & not_fill
    qa |= shadow.astype(np.uint8) << bits["shadow_suspect"]
    water = (fmask_bit(fmask, hls["fmask_bits"]["water"]) & not_fill) | _water(stored, cfg)
    qa |= water.astype(np.uint8) << bits["water"]
    if warped is not None:
        qa |= warped.astype(np.uint8) << bits["warped"]
    return qa


def brightness_invalid(stored: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    """Brightness screen for a supplied image without SCL: blue rho above the limit (flag F07)."""
    rho = stored_to_reflectance(stored, cfg["conventions"]["reflectance"])
    blue = rho[cfg["bands"].index("blue")]
    with np.errstate(invalid="ignore"):
        return blue > float(cfg["local"]["brightness_blue_max"])


def apply_invalid(stored: np.ndarray, invalid: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    """Set hard-invalid pixels to nodata in every band. There is no gap-filling."""
    out = stored.copy()
    out[:, invalid] = int(cfg["conventions"]["reflectance"]["nodata"])
    return out


def valid_fraction(valid: np.ndarray, zone: np.ndarray | None = None) -> float:
    """Fraction of valid pixels over `zone` (the core zone or the AOI); 0.0 for an empty zone."""
    if zone is None:
        return float(valid.mean()) if valid.size else 0.0
    count = int(zone.sum())
    return float(valid[zone].sum()) / count if count else 0.0
