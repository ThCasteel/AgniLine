"""Training and validation data from the cache.

The core is numpy only; torch is imported only by `make_train_loader` and `make_fire_loader`.
Arrays come from `cache.Cache` memory-mapped, and only the pixels of one crop or one whole
fire are copied into memory.

Training crop (one item; the default collate stacks the items of a batch):

- "x": float32 (12, S, S): the first date (6 bands), then the second date, each band
  standardized with the `mean` and `sd` of `norm_stats_v1.json` (reflectance); nodata 0.
- "y": uint8 (S, S): the pair label, 255 = ignore.
- "fuel": int64 (S, S): fuel group 0 to K - 1, or `aux.fuel.ignore_index` (255) where a date
  is nodata, where the fuel layer has no value, and everywhere when the event has no fuel file.
- "fuel_on": bool (2,): slot s is true when the event has a fuel layer and the image in slot s
  (`fuel_slot_on`) is dated after the `disturbance_end` of the layer's LANDFIRE version and in
  a later year than the version (the version must be older than the image, or the fuel
  label can already show the change), and, for a fire, before its t0 (a post-fire image shows
  the burn, not the fuel). The rule holds for every pair type; a control image is a year
  before the fire and is often too early for the version chosen by the fire's ignition year.
- "bdist" (only with `loss.boundary.enabled`, run R8): float32 (S, S), the signed distance to
  the label boundary in pixels, negative inside the burn, clipped to +-`loss.boundary.clip_px`
  and divided by it.

The pair label is the base label, then 255 wherever either date is nodata or the second
date has the water bit (`labels.pair_label`). The base label is `label.npy` for a real pair
and a no-fire scene (0 everywhere), `label_ctrl.npy` (0, with 255 where another burn can show
in the control window) for a control pair, and `null_label.npy` (0, with 255 on the
other-burn mask) for a null or swap pair, so the target's boundary band is not applied there.

Crop rules: fire crops draw the pair, then the crop type (the shares of
`sampling.crop_type` for every pair type; a control pair is on the fire grid and takes the
rule of null pairs), then the window; a window with fewer than
`crop.min_labelled_frac` labelled pixels is drawn again (same crop type), at most
`crop.max_redraws` times, and the last draw is kept. An interior crop of a fire without a
label-1 pixel, and a boundary crop of a fire without a perimeter, become exterior crops.
No-fire crops use the pair `sampling.negatives.pair` and a window uniform in the AOI.
"""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy import ndimage

from burnmap.data.labels import pair_label
from burnmap.data.pool import stable_int
from burnmap.imagery.radiometry import valid_mask
from burnmap.train import augment as aug
from burnmap.train import sampler
from burnmap.train.baselines import pair_baseline_class
from burnmap.train.cache import CONTROL_LABEL, FIRE, NEGATIVE, PAIR_KEYS, Cache

POS_WEIGHT_STREAM = "pos_weight"  # seed stream of the pos_weight crops
# Cached base label of each fire pair type.
BASE_LABEL = {
    sampler.REAL: "label",
    sampler.CONTROL: CONTROL_LABEL,
    sampler.NULL: "null_label",
    sampler.SWAP: "null_label",
}


def read_window(array: np.ndarray, top: int, left: int, size: int, fill: Any) -> np.ndarray:
    """Copy of the window [top, top + size) x [left, left + size) of the last two axes.

    Pixels outside the raster get `fill` (the window may start at a negative row or column).
    """
    height, width = array.shape[-2:]
    out = np.full((*array.shape[:-2], size, size), fill, dtype=array.dtype)
    r0, c0 = max(top, 0), max(left, 0)
    r1, c1 = min(top + size, height), min(left + size, width)
    if r1 > r0 and c1 > c0:
        out[..., r0 - top : r1 - top, c0 - left : c1 - left] = array[..., r0:r1, c0:c1]
    return out


def to_reflectance(
    stored: np.ndarray, valid: np.ndarray, refl_cfg: Mapping[str, Any]
) -> np.ndarray:
    """Stored int16 (6, H, W) to float32 reflectance; NaN in every band where `valid` is False."""
    rho = stored.astype(np.float32) * np.float32(refl_cfg["scale"])
    rho[:, ~valid] = np.nan
    return rho


def standardize(rho: np.ndarray, norm: Mapping[str, Sequence[float]]) -> np.ndarray:
    """(dates, 6, H, W) reflectance with NaN for nodata to float32 (dates * 6, H, W):
    (rho - mean) / sd per band, the same statistics for both dates, then nodata = 0."""
    mean = np.asarray(norm["mean"], dtype=np.float32)[None, :, None, None]
    sd = np.asarray(norm["sd"], dtype=np.float32)[None, :, None, None]
    z = (rho - mean) / sd
    z[~np.isfinite(z)] = 0.0
    return np.ascontiguousarray(z.reshape(-1, *z.shape[-2:]), dtype=np.float32)


def signed_distance(base: np.ndarray, labels_cfg: Mapping[str, Any], clip_px: float) -> np.ndarray:
    """Scaled signed distance to the burn boundary, float32 (H, W) in [-1, 1].

    d = (distance to the nearest burned pixel) - (distance to the nearest unburned pixel), in
    pixels (pixel centres), so d < 0 inside the burn, d > 0 outside, and the 255 band in
    between gets values near 0. With no burned pixel d = +clip_px; with no unburned pixel
    d = -clip_px. Result: clip(d, -clip_px, clip_px) / clip_px.
    """
    burned = base == labels_cfg["burned"]
    unburned = base == labels_cfg["unburned"]
    inf = np.full(base.shape, np.inf, dtype=np.float64)
    to_burned = ndimage.distance_transform_edt(~burned) if burned.any() else inf
    to_unburned = ndimage.distance_transform_edt(~unburned) if unburned.any() else inf
    with np.errstate(invalid="ignore"):
        d = np.asarray(to_burned, dtype=np.float64) - np.asarray(to_unburned, dtype=np.float64)
    d = np.nan_to_num(d, nan=0.0, posinf=clip_px, neginf=-clip_px)
    return (np.clip(d, -clip_px, clip_px) / clip_px).astype(np.float32)


def fuel_slot_on(day: str, t0: str | None, version: Mapping[str, Any] | None) -> bool:
    """True when an image dated `day` (ISO date) may train the fuel head.

    `version` is the `fuel_version` of the cache entry ({"year", "disturbance_end"}), None
    when the event has no fuel layer. The image must be dated after `disturbance_end` and in a
    year after the version year; for a fire (`t0` given) also before t0. For a no-fire scene
    `t0` is None.
    """
    if not version:
        return False
    day = str(day)[:10]
    if t0 is not None and not day < str(t0)[:10]:
        return False
    return day > str(version["disturbance_end"])[:10] and int(day[:4]) > int(version["year"])


def boundary_settings(train_cfg: Mapping[str, Any]) -> float | None:
    """`loss.boundary.clip_px` when the boundary loss is on (run R8), else None."""
    boundary = train_cfg["loss"]["boundary"]
    if not bool(boundary.get("enabled", False)):
        return None
    if "clip_px" not in boundary:
        raise KeyError("loss.boundary.enabled needs loss.boundary.clip_px")
    return float(boundary["clip_px"])


class CropSource:
    """Training crops of one run, from the cache (numpy only).

    `fire_ids` are the training fires and `neg_ids` the training no-fire scenes (neg_dev,
    folds other than the run's fold); both must be in the cache. `norm` holds `mean` and `sd`
    (reflectance). `seed` is the run seed. `crops_per_fire` overrides
    `sampling.crops_per_fire` (overfit run). `augment=False` skips the augmentation (the
    pos_weight estimate).
    """

    def __init__(
        self,
        cache: Cache,
        train_cfg: Mapping[str, Any],
        data_cfg: Mapping[str, Any],
        fire_ids: Sequence[str],
        neg_ids: Sequence[str],
        norm: Mapping[str, Sequence[float]],
        seed: int,
        crops_per_fire: int | None = None,
        augment: bool = True,
    ) -> None:
        self.cache = cache
        self.train_cfg, self.data_cfg = train_cfg, data_cfg
        self.fire_ids = sorted(str(i) for i in fire_ids)
        self.neg_ids = sorted(str(i) for i in neg_ids)
        for event_id, kind in [(i, FIRE) for i in self.fire_ids] + [
            (i, NEGATIVE) for i in self.neg_ids
        ]:
            if event_id not in cache.events or cache.entry(event_id)["kind"] != kind:
                raise ValueError(f"{event_id} is not a cached {kind}")
        self.norm = norm
        self.seed = int(seed)
        self.crops_per_fire = crops_per_fire
        self.augment = augment
        self.size = int(train_cfg["crop"]["size_px"])
        self.clip_px = boundary_settings(train_cfg)
        self._plans: dict[int, list[sampler.Draw]] = {}
        self.scenes = {i: str(cache.entry(i)["scene_group"]) for i in self.neg_ids}

    def plan(self, epoch: int) -> list[sampler.Draw]:
        """The crops of `epoch` (kept for the last epoch asked)."""
        epoch = int(epoch)
        if epoch not in self._plans:
            self._plans = {
                epoch: sampler.epoch_plan(
                    self.fire_ids,
                    self.scenes,
                    self.train_cfg["sampling"],
                    self.seed,
                    epoch,
                    self.crops_per_fire,
                )
            }
        return self._plans[epoch]

    def __len__(self) -> int:
        return len(self.plan(0))  # the same count in every epoch

    def sample(self, epoch: int, i: int) -> dict[str, Any]:
        """Crop `i` of `epoch`."""
        draw = self.plan(epoch)[int(i)]
        rng = sampler.crop_rng(self.seed, epoch, draw.event_id, draw.k)
        return self.crop(draw.event_id, draw.kind, rng)

    def crop(self, event_id: str, kind: str, rng: np.random.Generator) -> dict[str, Any]:
        """One training item of an event (see the module docstring)."""
        raw = self.raw_crop(event_id, kind, rng)
        return self.finish(raw, rng)

    def raw_crop(self, event_id: str, kind: str, rng: np.random.Generator) -> dict[str, Any]:
        """The crop before augmentation: rho (2, 6, S, S), y, fuel, fuel_on, bdist, and the
        draws (pair type, roles, crop type, window, attempts)."""
        cache, sampling_cfg = self.cache, self.train_cfg["sampling"]
        entry = cache.entry(event_id)
        shape = (int(entry["shape"][0]), int(entry["shape"][1]))
        roles = list(entry["roles"])
        days_of = {r: str(v["day"])[:10] for r, v in entry["roles"].items()}
        if kind == FIRE:
            control = entry.get("control")
            control_pair = tuple(control["pair"]) if control else None
            if control:
                days_of |= {r: str(v["day"])[:10] for r, v in control["roles"].items()}
            pair_type, first, second = sampler.draw_pair(rng, roles, sampling_cfg, control_pair)
            crop_type = sampler.draw_crop_type(rng, sampling_cfg)
            if crop_type == sampler.INTERIOR and not entry.get("burned_px"):
                crop_type = sampler.EXTERIOR
            if crop_type == sampler.BOUNDARY and not entry.get("boundary_len_px"):
                crop_type = sampler.EXTERIOR
            base_name = BASE_LABEL[pair_type]
        else:
            first, second = (str(r) for r in sampling_cfg["negatives"]["pair"])
            pair_type, crop_type, base_name = sampler.REAL, sampler.EXTERIOR, "label"
            if first not in roles or second not in roles:
                raise ValueError(f"{event_id}: the no-fire pair {first, second} is not cached")

        extra: dict[str, np.ndarray] = {}
        if crop_type == sampler.BOUNDARY:
            extra["segments"] = np.asarray(cache.load(event_id, "boundary_segments"))
            extra["cumlen"] = np.asarray(cache.load(event_id, "boundary_cumlen"))
        elif crop_type == sampler.INTERIOR:
            extra["burned_idx"] = cache.load(event_id, "burned_idx")

        crop_cfg, labels_cfg = self.train_cfg["crop"], self.data_cfg["labels"]
        refl, ignore = self.data_cfg["conventions"]["reflectance"], labels_cfg["ignore"]
        nodata = int(refl["nodata"])
        arrays = {
            "first": cache.load(event_id, first),
            "second": cache.load(event_id, second),
            "second_qa": cache.load(event_id, f"{second}_qa"),
            "base": cache.load(event_id, base_name),
        }
        attempts = 0
        while attempts <= int(crop_cfg["max_redraws"]):
            attempts += 1
            top, left = sampler.crop_origin(rng, crop_type, self.size, shape, sampling_cfg, **extra)
            pre = read_window(arrays["first"], top, left, self.size, nodata)
            post = read_window(arrays["second"], top, left, self.size, nodata)
            qa = read_window(arrays["second_qa"], top, left, self.size, 0)
            base = read_window(arrays["base"], top, left, self.size, ignore)
            pre_valid, post_valid = valid_mask(pre, refl), valid_mask(post, refl)
            y = pair_label(base, pre_valid, post_valid, qa, self.data_cfg)
            if (y != ignore).mean() >= float(crop_cfg["min_labelled_frac"]):
                break

        fuel_cfg = self.train_cfg["aux"]["fuel"]
        fuel_ignore = int(fuel_cfg["ignore_index"])
        has_fuel = bool(entry.get("fuel"))
        if has_fuel:
            fuel = read_window(cache.load(event_id, "fuel"), top, left, self.size, fuel_ignore)
            fuel[~(pre_valid & post_valid)] = fuel_ignore
        else:
            fuel = np.full((self.size, self.size), fuel_ignore, dtype=np.uint8)
        t0 = None if kind == NEGATIVE else str(entry["t0"])[:10]
        version = entry.get("fuel_version") if has_fuel else None
        if has_fuel and not version:
            raise ValueError(
                f"{event_id}: a fuel layer without fuel_version; build the cache again"
            )
        fuel_on = np.array([fuel_slot_on(days_of[r], t0, version) for r in (first, second)])

        out: dict[str, Any] = {
            "rho": np.stack(
                [to_reflectance(pre, pre_valid, refl), to_reflectance(post, post_valid, refl)]
            ),
            "y": y,
            "fuel": fuel,
            "fuel_on": fuel_on,
            "event_id": event_id,
            "kind": kind,
            "pair_type": pair_type,
            "roles": (first, second),
            "crop_type": crop_type,
            "window": (top, left),
            "attempts": attempts,
        }
        if self.clip_px is not None:
            margin = int(np.ceil(self.clip_px))
            wide = read_window(
                arrays["base"], top - margin, left - margin, self.size + 2 * margin, ignore
            )
            dist = signed_distance(wide, labels_cfg, self.clip_px)
            out["bdist"] = dist[margin : margin + self.size, margin : margin + self.size].copy()
        return out

    def finish(self, raw: Mapping[str, Any], rng: np.random.Generator) -> dict[str, Any]:
        """Augment (unless switched off) and standardize a raw crop into a training item."""
        spatial = {k: raw[k] for k in ("rho", "y", "fuel", "bdist") if k in raw}
        if self.augment:
            fuel_ignore = int(self.train_cfg["aux"]["fuel"]["ignore_index"])
            spatial, _ = aug.augment(
                spatial,
                rng,
                self.train_cfg["augment"],
                int(self.data_cfg["labels"]["ignore"]),
                fuel_ignore,
            )
        item: dict[str, Any] = {
            "x": standardize(spatial["rho"], self.norm),
            "y": np.ascontiguousarray(spatial["y"], dtype=np.uint8),
            "fuel": np.ascontiguousarray(spatial["fuel"], dtype=np.int64),
            "fuel_on": np.asarray(raw["fuel_on"], dtype=bool),
        }
        if "bdist" in spatial:
            item["bdist"] = np.ascontiguousarray(spatial["bdist"], dtype=np.float32)
        return item


def estimate_pos_weight(source: CropSource, n_crops: int, clip: Sequence[float]) -> dict[str, Any]:
    """`pos_weight` = unburned / burned pixels over `n_crops` training crops of fires.

    No-fire crops never enter. Fires are drawn uniformly with
    default_rng([seed, stable_int("pos_weight")]), each crop with its own generator
    default_rng([seed, stable_int("pos_weight"), j]); the crops follow the pair and crop rules
    of training, without augmentation (D4 does not change the counts; the nodata rectangle
    only adds ignored pixels). The ratio is clipped to [clip[0], clip[1]]; with no burned
    pixel it is clip[1]. Returns the value and the pixel counts.
    """
    lo, hi = (float(v) for v in clip)
    labels_cfg = source.data_cfg["labels"]
    stream = stable_int(POS_WEIGHT_STREAM)
    pick = np.random.default_rng([source.seed, stream])
    burned = unburned = 0
    for j in range(int(n_crops)):
        fire = source.fire_ids[int(pick.integers(len(source.fire_ids)))]
        rng = np.random.default_rng([source.seed, stream, j])
        y = source.raw_crop(fire, FIRE, rng)["y"]
        burned += int((y == labels_cfg["burned"]).sum())
        unburned += int((y == labels_cfg["unburned"]).sum())
    ratio = unburned / burned if burned else float("inf")
    return {
        "pos_weight": float(min(max(ratio, lo), hi)),
        "ratio": ratio,
        "burned_px": burned,
        "unburned_px": unburned,
        "crops": int(n_crops),
    }


def pair_roles(train_cfg: Mapping[str, Any], pair: str) -> tuple[str, str]:
    """(first role, second role) of the pair name "canonical" or "delay" (`evaluator`)."""
    if pair not in PAIR_KEYS:
        raise ValueError(f"pair must be one of {list(PAIR_KEYS)}, got {pair!r}")
    first, second = train_cfg["evaluator"][PAIR_KEYS[pair]]
    return str(first), str(second)


def whole_item(
    cache: Cache,
    event_id: str,
    pair: str,
    norm: Mapping[str, Sequence[float]],
    train_cfg: Mapping[str, Any],
    data_cfg: Mapping[str, Any],
) -> dict[str, Any]:
    """Validation item of one whole event and pair: "event_id", "x" (float32 (12, H, W),
    standardized, nodata 0), "observable" (bool (H, W)) and "label" (uint8 (H, W), the pair
    label), all on the event grid (EPSG:326zz, 30 m pixels)."""
    if pair not in cache.entry(event_id)["pairs"]:
        raise ValueError(f"{event_id}: the pair {pair!r} is not cached")
    refl = data_cfg["conventions"]["reflectance"]
    rhos = []
    for role in pair_roles(train_cfg, pair):
        stored = np.asarray(cache.load(event_id, role))
        rhos.append(to_reflectance(stored, valid_mask(stored, refl), refl))
        del stored
    return {
        "event_id": event_id,
        "x": standardize(np.stack(rhos), norm),
        "observable": np.asarray(cache.load(event_id, f"pair_{pair}_observable"), dtype=bool),
        "label": np.asarray(cache.load(event_id, f"pair_{pair}_label"), dtype=np.uint8),
    }


def heldout_fire(
    cache: Cache,
    event_id: str,
    pair: str,
    fold_row: Mapping[str, Any],
    norm: Mapping[str, Sequence[float]],
    train_cfg: Mapping[str, Any],
    data_cfg: Mapping[str, Any],
) -> dict[str, Any]:
    """Held-out fire dict for `loop.score_heldout` (keys `loop.HELDOUT_FIRE_KEYS`).

    `fold_row` is the fire's row of the folds table (`cluster`, `unit`, `split_group`, `year`,
    `fold`). The reference is the cached perimeter in the fire UTM CRS (metres); the baseline
    class is that of the evaluated pair only.
    """
    entry = cache.entry(event_id)
    item = whole_item(cache, event_id, pair, norm, train_cfg, data_cfg)
    meta = {"roles": entry["roles"]}
    return item | {
        "cluster": fold_row["cluster"],
        "unit": fold_row["unit"],
        "split_group": fold_row["split_group"],
        "year": int(fold_row["year"]),
        "tier": str(entry["tier"]),
        "baseline_class": pair_baseline_class(meta, pair_roles(train_cfg, pair), data_cfg["s2l2a"]),
        "fold": int(fold_row["fold"]),
        "pair": pair,
        "reference": cache.reference(event_id),
        "grid": cache.grid(event_id),
    }


class EpochIndex:
    """Data-loader sampler: yields (epoch, i) for every crop of the epoch, in order.

    Lightning calls `set_epoch` before each training epoch, also after a resume, so the
    crops of an epoch do not depend on the session. The crop order is already shuffled by
    `sampler.epoch_plan`.
    """

    def __init__(self, length: int, epoch: int = 0) -> None:
        self.length, self.epoch = int(length), int(epoch)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.length

    def __iter__(self):
        epoch = self.epoch
        return iter([(epoch, i) for i in range(self.length)])


class CropDataset:
    """Map-style dataset over (epoch, i) keys of `EpochIndex`."""

    def __init__(self, source: CropSource) -> None:
        self.source = source

    def __len__(self) -> int:
        return len(self.source)

    def __getitem__(self, key: tuple[int, int]) -> dict[str, Any]:
        epoch, i = key
        return self.source.sample(int(epoch), int(i))


class FireDataset:
    """Map-style dataset of whole events (validation): item i is `whole_item` of ids[i]."""

    def __init__(
        self,
        cache: Cache,
        ids: Sequence[str],
        pair: str,
        norm: Mapping[str, Sequence[float]],
        train_cfg: Mapping[str, Any],
        data_cfg: Mapping[str, Any],
    ) -> None:
        self.cache, self.ids, self.pair = cache, list(ids), pair
        self.norm, self.train_cfg, self.data_cfg = norm, train_cfg, data_cfg

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int) -> dict[str, Any]:
        return whole_item(
            self.cache, self.ids[i], self.pair, self.norm, self.train_cfg, self.data_cfg
        )


def make_train_loader(source: CropSource, batch: int, workers: int, drop_last: bool = True) -> Any:
    """torch DataLoader of the training crops: batch `batch`, `workers` processes. The last
    incomplete batch is dropped (a batch of 1 breaks BatchNorm), unless `drop_last` is False
    (a fast dev run on fewer crops than one batch)."""
    from torch.utils.data import DataLoader

    return DataLoader(
        CropDataset(source),
        batch_size=int(batch),
        sampler=EpochIndex(len(source)),
        num_workers=int(workers),
        persistent_workers=int(workers) > 0,
        pin_memory=True,
        drop_last=bool(drop_last),
    )


def make_fire_loader(dataset: FireDataset, workers: int, collate_fn: Any) -> Any:
    """torch DataLoader of whole events, one per batch, numpy on the CPU (`collate_fn`)."""
    from torch.utils.data import DataLoader

    return DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=int(workers),
        collate_fn=collate_fn,
    )
