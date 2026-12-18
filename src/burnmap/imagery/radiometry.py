"""Radiometry.

Reflectance rho is unitless surface reflectance. The stored value is int16 = round(1e4 * rho)
with nodata -32768. Negative reflectance is kept; there is no clamp at zero.

- Sentinel-2 L2A: rho = 1e-4 * (DN + o), o = -1000 when float(processing baseline) >= 4.0,
  else 0. DN = 0 is nodata.
- HLS: rho = 1e-4 * DN. DN = -9999 is nodata.
- Supplied GeoTIFFs (First Point format): rho = 1e-4 * DN, no offset. DN = 0 is nodata.
"""

import re
from typing import Any

import numpy as np


def s2_offset_dn(baseline: str, s2_cfg: dict[str, Any]) -> int:
    """DN offset for a Sentinel-2 processing baseline string such as "05.12"."""
    if float(baseline) >= float(s2_cfg["offset_baseline"]):
        return int(s2_cfg["offset_dn"])
    return 0


def s2_baseline_class(baseline: str, s2_cfg: dict[str, Any]) -> str:
    """ "ge04" when the offset applies, else "lt04" (metrics are reported by this class)."""
    return "ge04" if s2_offset_dn(baseline, s2_cfg) != 0 else "lt04"


def dn_to_stored(
    dn: np.ndarray, dn_nodata: int, offset_dn: int, refl_cfg: dict[str, Any]
) -> np.ndarray:
    """Convert DN (rho = 1e-4 * (DN + offset_dn)) to stored reflectance.

    A value that the stored type cannot hold (rho above 3.2767) becomes nodata. It is not
    clamped, because a clamped value would look like a measurement.
    """
    dtype = np.dtype(refl_cfg["dtype"])
    nodata = int(refl_cfg["nodata"])
    info = np.iinfo(dtype)
    value = np.asarray(dn).astype(np.int64) + int(offset_dn)
    bad = (np.asarray(dn) == dn_nodata) | (value > info.max) | (value <= nodata)
    out = np.where(bad, nodata, value).astype(dtype)
    return out


def reflectance_to_stored(rho: np.ndarray, refl_cfg: dict[str, Any]) -> np.ndarray:
    """round(rho / scale) as the stored type; NaN becomes nodata. No clamp at zero."""
    dtype = np.dtype(refl_cfg["dtype"])
    nodata = int(refl_cfg["nodata"])
    info = np.iinfo(dtype)
    rho = np.asarray(rho, dtype=np.float64)
    value = np.rint(rho / float(refl_cfg["scale"]))
    bad = ~np.isfinite(value) | (value > info.max) | (value <= nodata)
    return np.where(bad, nodata, value).astype(dtype)


def stored_to_reflectance(stored: np.ndarray, refl_cfg: dict[str, Any]) -> np.ndarray:
    """Stored reflectance to float32 rho; nodata becomes NaN."""
    rho = stored.astype(np.float32) * np.float32(refl_cfg["scale"])
    rho[stored == int(refl_cfg["nodata"])] = np.nan
    return rho


def mask_any_band_nodata(stored: np.ndarray, refl_cfg: dict[str, Any]) -> np.ndarray:
    """Set a pixel to nodata in every band when any band is nodata. Shape (bands, H, W)."""
    nodata = int(refl_cfg["nodata"])
    bad = (stored == nodata).any(axis=0)
    out = stored.copy()
    out[:, bad] = nodata
    return out


def valid_mask(stored: np.ndarray, refl_cfg: dict[str, Any]) -> np.ndarray:
    """True where every band holds data. Shape (H, W)."""
    return (stored != int(refl_cfg["nodata"])).all(axis=0)


_HLS_TILE = re.compile(r"^T?(\d{2})[A-Z]{3}$")


def hls_epsg_from_tile(tile_id: str, epsg_base: int) -> int:
    """EPSG of an HLS tile from its MGRS ID ("T13SBD" -> 32613).

    HLS always uses WGS 84 / UTM north. This overrides `proj:epsg`, which is wrong on some
    `hls2-l30` items.
    """
    match = _HLS_TILE.match(tile_id)
    if match is None:
        raise ValueError(f"not an MGRS tile ID: {tile_id!r}")
    zone = int(match.group(1))
    if not 1 <= zone <= 60:
        raise ValueError(f"UTM zone out of range in tile ID {tile_id!r}")
    return epsg_base + zone
