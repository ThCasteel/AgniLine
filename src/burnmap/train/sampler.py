"""Training-crop sampling. No torch.

One epoch is a list of `Draw`s: `sampling.crops_per_fire` crops of every training fire, plus
no-fire crops so that they are `sampling.negatives.share` of the epoch. A no-fire crop first
draws a scene group (weight 1, or the weight in `sampling.negatives.group_weights`), then a
scene of that group with equal chance, so the number of scenes in a group does not change
the share of the group. The order is shuffled.

Every random draw is seeded. The epoch plan uses
`default_rng([seed, epoch])` over the sorted IDs. The crop `k` of an event in an epoch uses
`crop_rng(seed, epoch, Event_ID, k)` = `default_rng([seed, epoch, stable_int(Event_ID), k])`, so
a crop depends only on the run seed, the epoch and the event, never on the order in which
data-loader workers ask for it.

Positions are in pixels of the event grid (row 0 = north edge, column 0 = west edge). A crop
window is (top, left, size); it is always inside the raster when the raster is at least
`size` pixels in each direction, and starts at row or column 0 otherwise.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from burnmap.data.pool import stable_int

REAL, CONTROL, NULL, SWAP = "real", "control", "null", "swap"
PAIR_TYPES = (REAL, CONTROL, NULL, SWAP)
FORWARD, REVERSE = "forward", "reverse"
NULL_ORDERS = (FORWARD, REVERSE)
BOUNDARY, INTERIOR, EXTERIOR = "boundary", "interior", "exterior"
CROP_TYPES = (BOUNDARY, INTERIOR, EXTERIOR)
FIRE, NEGATIVE = "fire", "negative"
# Fixed role names of the staged images: a null pair is pre_prev -> pre_near (forward) or
# pre_near -> pre_prev (reverse), and a swap pair is post_early -> pre_near. A missing
# optional role falls back to the required one. The control roles come from
# configs/controls_v1.yaml (`roles`) and are passed in by the caller.
PRE_NEAR, PRE_PREV, POST_EARLY, POST_LATE = "pre_near", "pre_prev", "post_early", "post_late"
FALLBACK = {PRE_PREV: PRE_NEAR, POST_LATE: POST_EARLY}
NULL_PAIRS = {FORWARD: (PRE_PREV, PRE_NEAR), REVERSE: (PRE_NEAR, PRE_PREV)}


@dataclass(frozen=True)
class Draw:
    """One crop of an epoch: the event, its kind and its crop number in this epoch."""

    event_id: str
    kind: str  # FIRE or NEGATIVE
    k: int


def crop_rng(seed: int, epoch: int, event_id: str, k: int) -> np.random.Generator:
    """The generator of crop `k` of `event_id` in `epoch`: default_rng([seed, epoch,
    stable_int(event_id), k]). Seed and epoch must be non-negative integers."""
    return np.random.default_rng([int(seed), int(epoch), stable_int(str(event_id)), int(k)])


def _choice(rng: np.random.Generator, weights: Mapping[str, float]) -> str:
    """One key of `weights`, with probability proportional to its weight (keys in order)."""
    names = list(weights)
    p = np.asarray([float(weights[n]) for n in names], dtype=np.float64)
    if p.size == 0 or (p < 0).any() or not np.isfinite(p).all() or p.sum() <= 0:
        raise ValueError(f"weights must be finite, non-negative and not all 0: {dict(weights)}")
    return names[int(rng.choice(len(names), p=p / p.sum()))]


def negative_count(n_fire_crops: int, share: float) -> int:
    """No-fire crops so that they are `share` of the epoch: round(n * share / (1 - share))."""
    share = float(share)
    if not 0.0 <= share < 1.0:
        raise ValueError(f"sampling.negatives.share must be in [0, 1), got {share}")
    return int(round(n_fire_crops * share / (1.0 - share)))


def group_weights(groups: Sequence[str], neg_cfg: Mapping[str, Any]) -> dict[str, float]:
    """Weight of each scene group: 1, or the value in `group_weights`.

    `groups` are the groups that have training scenes. A weight for a group that is not in
    `groups` is ignored; the result is sorted by group name.
    """
    if neg_cfg.get("balance") != "scene_group":
        raise ValueError(f"sampling.negatives.balance must be 'scene_group': {neg_cfg}")
    weights = {str(g): 1.0 for g in sorted(set(groups))}
    for name, value in (neg_cfg.get("group_weights") or {}).items():
        if str(name) in weights:
            weights[str(name)] = float(value)
    return weights


def epoch_plan(
    fire_ids: Sequence[str],
    scenes: Mapping[str, str],
    sampling_cfg: Mapping[str, Any],
    seed: int,
    epoch: int,
    crops_per_fire: int | None = None,
) -> list[Draw]:
    """The crops of one epoch, shuffled.

    `fire_ids` are the training fires of the run and `scenes` maps the training no-fire scene
    IDs (neg_dev, folds other than the run's fold) to their scene group. `crops_per_fire`
    overrides `sampling.crops_per_fire` (the overfit run). With no scene, the epoch has no
    no-fire crop. IDs are sorted before any draw.
    """
    per_fire = int(sampling_cfg["crops_per_fire"] if crops_per_fire is None else crops_per_fire)
    fires = sorted({str(i) for i in fire_ids})
    if len(fires) != len(fire_ids):
        raise ValueError("fire_ids are not unique")
    if per_fire < 1 or not fires:
        raise ValueError(f"an epoch needs training fires and crops_per_fire >= 1: {per_fire}")
    rng = np.random.default_rng([int(seed), int(epoch)])
    draws = [Draw(f, FIRE, k) for f in fires for k in range(per_fire)]

    neg_cfg = sampling_cfg["negatives"]
    if scenes:
        by_group: dict[str, list[str]] = {}
        for scene in sorted(scenes):
            by_group.setdefault(str(scenes[scene]), []).append(str(scene))
        weights = group_weights(list(by_group), neg_cfg)
        count = negative_count(len(draws), float(neg_cfg["share"]))
        names = list(weights)
        p = np.asarray([weights[n] for n in names], dtype=np.float64)
        picks = rng.choice(len(names), size=count, p=p / p.sum())
        seen: dict[str, int] = {}
        for g in picks:
            members = by_group[names[int(g)]]
            scene = members[int(rng.integers(len(members)))]
            draws.append(Draw(scene, NEGATIVE, seen.get(scene, 0)))
            seen[scene] = seen.get(scene, 0) + 1
    order = rng.permutation(len(draws))
    return [draws[int(i)] for i in order]


def draw_pair(
    rng: np.random.Generator,
    roles: Sequence[str],
    sampling_cfg: Mapping[str, Any],
    control: tuple[str, str] | None = None,
) -> tuple[str, str, str]:
    """(pair type, first-date role, second-date role) of one fire crop.

    `roles` are the roles staged for the fire and `control` the (pre, post) roles of its
    control pair, or None when the fire has none. The pair type has the shares of
    `sampling.pair`. Real: pre `real_pre`, post `real_post`; a missing optional role falls
    back to the required one. Control: the control pair; without one the pair is null. Null:
    pre_prev -> pre_near or pre_near -> pre_prev with the shares of `sampling.null_order`;
    without pre_prev the pair is real. Swap: post_early -> pre_near.
    """
    have = set(roles)
    if PRE_NEAR not in have or POST_EARLY not in have:
        raise ValueError(f"the required roles are missing: {sorted(have)}")
    kind = _choice(rng, sampling_cfg["pair"])
    if kind not in PAIR_TYPES:
        raise ValueError(f"unknown pair type {kind!r} in sampling.pair")
    if kind == CONTROL:
        if control is not None:
            return CONTROL, str(control[0]), str(control[1])
        kind = NULL
    if kind == NULL and PRE_PREV not in have:
        kind = REAL
    if kind == NULL:
        order = _choice(rng, sampling_cfg["null_order"])
        if order not in NULL_PAIRS:
            raise ValueError(f"unknown null order {order!r} in sampling.null_order")
        return NULL, *NULL_PAIRS[order]
    if kind == SWAP:
        return SWAP, POST_EARLY, PRE_NEAR
    pre = _choice(rng, sampling_cfg["real_pre"])
    post = _choice(rng, sampling_cfg["real_post"])
    pre = pre if pre in have else FALLBACK.get(pre, pre)
    post = post if post in have else FALLBACK.get(post, post)
    return REAL, pre, post


def clip_origin(centre: float, size: int, n: int) -> int:
    """Window start on one axis: a `size`-pixel window around `centre`, kept in [0, n - size]."""
    start = int(math.floor(float(centre) - size / 2.0 + 0.5))
    return int(min(max(start, 0), max(n - size, 0)))


def uniform_origin(rng: np.random.Generator, size: int, shape: tuple[int, int]) -> tuple[int, int]:
    """Window (top, left) uniform over every window inside a raster of `shape` (H, W)."""
    height, width = shape
    top = int(rng.integers(0, max(height - size, 0) + 1))
    left = int(rng.integers(0, max(width - size, 0) + 1))
    return top, left


def boundary_point(
    rng: np.random.Generator, segments: np.ndarray, cumlen: np.ndarray
) -> tuple[float, float]:
    """A point uniform along the perimeter arc length, as (row, column) in pixels.

    `segments` (S, 4) holds (row0, column0, row1, column1) and `cumlen` (S,) the running
    length (both from the cache).
    """
    if len(segments) == 0 or len(cumlen) != len(segments):
        raise ValueError("the fire has no boundary segments")
    u = float(rng.uniform(0.0, float(cumlen[-1])))
    i = min(int(np.searchsorted(cumlen, u, side="right")), len(cumlen) - 1)
    start = float(cumlen[i - 1]) if i else 0.0
    length = float(cumlen[i]) - start
    t = (u - start) / length if length > 0 else 0.0
    r0, c0, r1, c1 = (float(v) for v in segments[i])
    return r0 + t * (r1 - r0), c0 + t * (c1 - c0)


def crop_origin(
    rng: np.random.Generator,
    crop_type: str,
    size: int,
    shape: tuple[int, int],
    sampling_cfg: Mapping[str, Any],
    *,
    segments: np.ndarray | None = None,
    cumlen: np.ndarray | None = None,
    burned_idx: np.ndarray | None = None,
) -> tuple[int, int]:
    """Window (top, left) of one crop type.

    Boundary: anchor uniform along the arc length, offset uniform in +-`boundary_offset_px`
    per axis. Interior: centre on a label-1 pixel (`burned_idx`, flat indices). Exterior:
    uniform in the AOI. The window is moved inside the raster.
    """
    height, width = shape
    if crop_type == EXTERIOR:
        return uniform_origin(rng, size, shape)
    if crop_type == BOUNDARY:
        if segments is None or cumlen is None:
            raise ValueError("a boundary crop needs the boundary segments")
        row, col = boundary_point(rng, segments, cumlen)
        offset = float(sampling_cfg["boundary_offset_px"])
        row += float(rng.uniform(-offset, offset))
        col += float(rng.uniform(-offset, offset))
    elif crop_type == INTERIOR:
        if burned_idx is None or len(burned_idx) == 0:
            raise ValueError("an interior crop needs a label-1 pixel")
        flat = int(burned_idx[int(rng.integers(len(burned_idx)))])
        row, col = flat // width + 0.5, flat % width + 0.5
    else:
        raise ValueError(f"unknown crop type {crop_type!r}")
    return clip_origin(row, size, height), clip_origin(col, size, width)


def draw_crop_type(rng: np.random.Generator, sampling_cfg: Mapping[str, Any]) -> str:
    """One crop type with the shares of `sampling.crop_type`."""
    kind = _choice(rng, sampling_cfg["crop_type"])
    if kind not in CROP_TYPES:
        raise ValueError(f"unknown crop type {kind!r} in sampling.crop_type")
    return kind
