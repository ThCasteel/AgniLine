"""Shared data types of the imagery package."""

import datetime as dt
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class ItemInfo:
    """The STAC item fields that scene selection needs. `datetime` is UTC."""

    id: str
    datetime: dt.datetime
    collection: str
    tile: str
    baseline: str | None = None
    cloud_cover: float | None = None
    epsg: int | None = None
    datatake: str | None = None


@dataclass
class DayImage:
    """One single-date image on a fire grid.

    `stored` is reflectance as int16 = round(1e4 * rho), shape (6, H, W), band order blue,
    green, red, nir, swir16, swir22. Every hard-invalid pixel is nodata in all six bands.
    `qa` is the uint8 QA flag raster (bits: `burnmap.imagery.masks`). `valid` is True where
    `stored` is data.
    `skipped` lists the candidates of the role that the selection skipped because an asset is
    missing (`select.RoleOutcome.skipped`).
    """

    stored: np.ndarray
    qa: np.ndarray
    valid: np.ndarray
    day: dt.date
    tier: str
    item_ids: list[str] = field(default_factory=list)
    baselines: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    source: str = "stac"
    skipped: list[str] = field(default_factory=list)
