"""Scene selection.

A role (`pre_near`, `pre_prev`, `post_early`, `post_late`) takes one single-date image: all
tiles of one overpass on one solar day. There is no compositing and no gap-filling.

A candidate is one (solar day, collection) pair. The `s2l2a` tier has one collection, so a
candidate is a day. In the `hls` tier `hls2-l30` and `hls2-s30` are pooled, and on one day the
collections are tried in the order of `hls.collections` (L30 before S30). The `max_days` limit
counts candidates.

This module has no network code. The caller gives `search` and `valid_core` functions, so the
rules can run offline.

A candidate with an asset that the store does not have (HTTP 404, `AssetMissing`) is not
usable. The selection skips it and goes on with the next candidate in order. Other read errors
stop the selection.
"""

import datetime as dt
from collections.abc import Callable, Hashable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from burnmap.imagery.types import ItemInfo

FLAG_F06 = "F06"
NO_ITEMS = "R04"
NOT_ENOUGH_VALID = "R05"

Candidate = tuple[dt.date, str]  # (solar day, collection)


MISSING_REASON = "asset missing, HTTP 404"


class AssetMissing(Exception):
    """An asset of a candidate is not in the store (HTTP 404). This error is permanent.

    The message is `MISSING_REASON` with the asset keys and item IDs, never a URL.
    """


def tier_collections(tier: str, cfg: dict[str, Any]) -> list[str]:
    """STAC collections of a tier in candidate order: `s2l2a.collection` or `hls.collections`."""
    section = cfg[tier]
    if "collections" in section:
        return list(section["collections"])
    return [section["collection"]]


def solar_day(when_utc: dt.datetime, lon_deg: float) -> dt.date:
    """Calendar day of an acquisition in local solar time at longitude `lon_deg` (degrees east)."""
    offset = dt.timedelta(seconds=int(lon_deg * 240.0))  # 86,400 s per 360 degrees
    return (when_utc + offset).date()


def dedup_items(items: Iterable[ItemInfo]) -> list[ItemInfo]:
    """Per collection, MGRS tile and sensing datetime keep the highest baseline, then the id.

    HLS items have no baseline. Their tile comes from the HLS tile ID (`stac.item_info`), so the
    tiles of one overpass stay apart.
    """
    best: dict[tuple[str, str, dt.datetime], ItemInfo] = {}
    for item in items:
        key = (item.collection, item.tile, item.datetime)
        rank = (float(item.baseline) if item.baseline else -1.0, item.id)
        other = best.get(key)
        if other is None or rank > (float(other.baseline) if other.baseline else -1.0, other.id):
            best[key] = item
    return sorted(best.values(), key=lambda i: (i.datetime, i.id))


def group_by_solar_day(items: Iterable[ItemInfo], lon_deg: float) -> dict[dt.date, list[ItemInfo]]:
    days: dict[dt.date, list[ItemInfo]] = {}
    for item in items:
        days.setdefault(solar_day(item.datetime, lon_deg), []).append(item)
    return dict(sorted(days.items()))


def role_window(
    role: str,
    roles_cfg: dict[str, Any],
    t0: dt.date,
    t1: dt.date,
    chosen: dict[str, dt.date],
) -> tuple[dt.date, dt.date] | None:
    """First and last day (inclusive) of a role's search window, or None when it is empty.

    `chosen` holds the accepted day of earlier roles. `pre_prev` ends 10 d before the
    `pre_near` day; `post_late` starts at least 10 d after the `post_early` day.
    """
    cfg = roles_cfg[role]
    anchor = t0 if cfg["anchor"] == "t0" else t1
    lo, hi = cfg["window_d"]
    start = anchor + dt.timedelta(days=lo) if lo is not None else None
    end = anchor + dt.timedelta(days=hi) if hi is not None else None
    after = cfg.get("after")
    if after is not None:
        if after not in chosen:
            return None
        gap = dt.timedelta(days=int(cfg["gap_d"]))
        if cfg["order"] == "latest":
            limit = chosen[after] - gap
            end = limit if end is None else min(end, limit)
        else:
            limit = chosen[after] + gap
            start = limit if start is None else max(start, limit)
    if start is None or end is None or start > end:
        return None
    return start, end


def group_candidates(
    items: Iterable[ItemInfo], lon_deg: float, collections: Sequence[str]
) -> dict[Candidate, list[ItemInfo]]:
    """Group items by (solar day, collection). Raises on a collection outside the tier."""
    groups: dict[Candidate, list[ItemInfo]] = {}
    for item in items:
        if item.collection not in collections:
            raise ValueError(f"{item.id}: collection {item.collection!r} is not in {collections}")
        groups.setdefault((solar_day(item.datetime, lon_deg), item.collection), []).append(item)
    return dict(sorted(groups.items()))


def order_candidates(
    groups: dict[Candidate, list[ItemInfo]],
    order: str,
    sel_cfg: dict[str, Any],
    collections: Sequence[str],
) -> list[Candidate]:
    """Drop candidates whose mean tile cloud cover is above the limit; keep the first in order.

    Order: by day (latest or earliest first, as the role says), then by the position of the
    collection in `collections`. At most `max_days` candidates are kept.
    """
    kept = []
    for key, items in groups.items():
        covers = [i.cloud_cover for i in items if i.cloud_cover is not None]
        mean_cover = sum(covers) / len(covers) if covers else 0.0
        if mean_cover <= float(sel_cfg["max_cloud_cover"]):
            kept.append(key)
    sign = -1 if order == "latest" else 1
    kept.sort(key=lambda key: (sign * key[0].toordinal(), list(collections).index(key[1])))
    return kept[: int(sel_cfg["max_days"])]


def candidate_days(
    days: dict[dt.date, list[ItemInfo]], order: str, sel_cfg: dict[str, Any]
) -> list[dt.date]:
    """Candidates of a tier with one collection: days in order (see `order_candidates`)."""
    keyed = {(day, ""): items for day, items in days.items()}
    return [day for day, _ in order_candidates(keyed, order, sel_cfg, [""])]


@dataclass(frozen=True)
class DayChoice:
    day: dt.date
    valid_core: float
    f06: bool


def choose_candidate[K: Hashable](
    candidates: Sequence[K],
    valid_core: Callable[[K], float],
    sel_cfg: dict[str, Any],
    load: Callable[[K], object] | None = None,
    skipped: dict[K, str] | None = None,
) -> tuple[K, float, bool] | None:
    """Accept the first candidate with enough valid core pixels; else the best above the floor.

    `valid_core(candidate)` returns the valid fraction over the core zone. Candidates after the
    first accepted one are not probed. `load(candidate)`, when given, loads the image of a
    candidate before it is returned. When `valid_core` or `load` raises `AssetMissing`, the
    candidate is not usable: it is not accepted and not taken as the best, and its reason goes
    into `skipped`. A skipped candidate still counts against the `max_days` limit: the caller
    cuts the list to `max_days` before any probe, and no candidate is added in its place. Any
    other error is raised. Returns (candidate, valid fraction, flag F06) or None.
    """
    accept = float(sel_cfg["accept_valid_core"])
    floor = float(sel_cfg["min_valid_core"])
    skipped = {} if skipped is None else skipped
    below: list[tuple[K, float]] = []  # probed candidates under `accept`, in order
    for key in candidates:
        try:
            fraction = float(valid_core(key))
            if fraction >= accept:
                if load is not None:
                    load(key)
                return key, fraction, False
        except AssetMissing as error:
            skipped[key] = str(error)
            continue
        below.append((key, fraction))
    # Best fraction first; on a tie the earlier candidate (the sort is stable).
    for key, fraction in sorted(below, key=lambda pair: -pair[1]):
        if fraction < floor:
            break
        try:
            if load is not None:
                load(key)
        except AssetMissing as error:
            skipped[key] = str(error)
            continue
        return key, fraction, True
    return None


def choose_day(
    candidates: Sequence[dt.date],
    valid_core: Callable[[dt.date], float],
    sel_cfg: dict[str, Any],
) -> DayChoice | None:
    """`choose_candidate` for candidates that are days."""
    choice = choose_candidate(candidates, valid_core, sel_cfg)
    if choice is None:
        return None
    day, fraction, f06 = choice
    return DayChoice(day=day, valid_core=fraction, f06=f06)


@dataclass
class RoleSelection:
    """The accepted candidate (solar day and collection) of one role in one tier."""

    role: str
    tier: str
    day: dt.date
    items: list[ItemInfo]
    valid_core: float
    flags: list[str] = field(default_factory=list)
    collection: str = ""


@dataclass
class RoleOutcome:
    """Selection result. `code` is None on success, else R04 (no items) or R05 (too few valid).

    `skipped` lists the candidates left out because an asset is missing, as
    "<solar day> <collection>: <reason>".
    """

    selection: RoleSelection | None
    code: str | None
    skipped: list[str] = field(default_factory=list)


def skipped_lines(skipped: dict[Candidate, str]) -> list[str]:
    """The `RoleOutcome.skipped` text of each skipped candidate, in the order tried."""
    return [f"{day.isoformat()} {collection}: {why}" for (day, collection), why in skipped.items()]


def select_role(
    role: str,
    tier: str,
    cfg: dict[str, Any],
    t0: dt.date,
    t1: dt.date,
    chosen: dict[str, dt.date],
    lon_deg: float,
    search: Callable[[dt.date, dt.date], Iterable[ItemInfo]],
    valid_core: Callable[[list[ItemInfo]], float],
    load: Callable[[list[ItemInfo]], object] | None = None,
) -> RoleOutcome:
    """Run the scene selection for one role and one tier.

    `search(start, end)` returns the items of the tier that intersect the AOI in the window.
    `valid_core(items_of_one_candidate)` loads only the QA layer and returns the valid core
    fraction. `load(items_of_one_candidate)`, when given, loads the image of the candidate that
    is about to be accepted. A candidate is one (solar day, collection); the accepted image
    takes all its items from that candidate. A candidate with a missing asset is skipped
    (`choose_candidate`).
    """
    window = role_window(role, cfg["roles"], t0, t1, chosen)
    if window is None:
        return RoleOutcome(None, NO_ITEMS)
    start, end = window
    collections = tier_collections(tier, cfg)
    items = dedup_items(search(start, end))
    groups = {
        key: key_items
        for key, key_items in group_candidates(items, lon_deg, collections).items()
        if start <= key[0] <= end
    }
    if not groups:
        return RoleOutcome(None, NO_ITEMS)
    candidates = order_candidates(
        groups, cfg["roles"][role]["order"], cfg["selection"], collections
    )
    skipped: dict[Candidate, str] = {}
    choice = choose_candidate(
        candidates,
        lambda key: valid_core(groups[key]),
        cfg["selection"],
        None if load is None else lambda key: load(groups[key]),
        skipped,
    )
    if choice is None:
        return RoleOutcome(None, NOT_ENOUGH_VALID, skipped_lines(skipped))
    (day, collection), fraction, f06 = choice
    selection = RoleSelection(
        role=role,
        tier=tier,
        day=day,
        items=groups[(day, collection)],
        valid_core=fraction,
        flags=[FLAG_F06] if f06 else [],
        collection=collection,
    )
    return RoleOutcome(selection, None, skipped_lines(skipped))


def items_of_day(items: Iterable[ItemInfo], day: dt.date, lon_deg: float) -> list[ItemInfo]:
    """Explicit-day form: the deduplicated items of one solar day."""
    return group_by_solar_day(dedup_items(items), lon_deg).get(day, [])


def expand_supplied(
    supplied: Sequence[ItemInfo],
    overpass_mates: Callable[[ItemInfo], Iterable[ItemInfo]],
    strict: bool,
) -> tuple[list[ItemInfo], list[str]]:
    """Supplied-image form: the supplied items, plus the other tiles of the same overpass.

    With `strict` nothing is added. Returns the items to load and
    the IDs that were added, which go to the run metadata. The supplied items come first.
    """
    out = list(supplied)
    added: list[str] = []
    if strict:
        return out, added
    seen = {item.id for item in out}
    for item in supplied:
        for mate in dedup_items(overpass_mates(item)):
            if mate.id not in seen:
                seen.add(mate.id)
                out.append(mate)
                added.append(mate.id)
    return out, added
