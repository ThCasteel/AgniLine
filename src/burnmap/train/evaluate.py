"""Gate evaluator. Whole fires, fire UTM metres. No torch.

Steps for one fire and one method:

1. prediction = (p >= threshold) and observable;
2. 3 x 3 majority filter (at least 5 of 9);
3. remove burned components smaller than 45 px and fill holes smaller than 45 px (4 ha at
   30 m), with 4-connectivity;
4. polygonize; simplify with Douglas-Peucker (15 m).

Metrics per fire: IoU on the raster without label 255; ASSD and HD95 between exterior rings,
from points sampled every 10 m; omission and commission area fractions; empty-prediction
flag. Confidence intervals: paired bootstrap over fires.
"""

from typing import Any

import numpy as np
import shapely
from rasterio import features
from scipy import ndimage
from shapely.geometry import MultiPolygon, Polygon, shape
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from burnmap.data.grids import Grid

_FOUR = ndimage.generate_binary_structure(2, 1)
_EIGHT = ndimage.generate_binary_structure(2, 2)


def _structure(connectivity: int) -> np.ndarray:
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")
    return _FOUR if connectivity == 4 else _EIGHT


def majority(mask: np.ndarray, ev_cfg: dict[str, Any]) -> np.ndarray:
    """Majority filter: True where at least `majority_min` pixels of the window are True.

    Pixels outside the raster count as False.
    """
    size = int(ev_cfg["majority_window_px"])
    count = ndimage.convolve(
        mask.astype(np.uint8), np.ones((size, size), np.uint8), mode="constant"
    )
    return count >= int(ev_cfg["majority_min"])


def remove_small_components(mask: np.ndarray, min_px: int, connectivity: int) -> np.ndarray:
    """Remove True components with fewer than `min_px` pixels."""
    labelled, count = ndimage.label(mask, structure=_structure(connectivity))
    if count == 0:
        return mask.copy()
    sizes = np.bincount(labelled.ravel())
    keep = sizes >= min_px
    keep[0] = False
    return keep[labelled]


def fill_small_holes(mask: np.ndarray, min_px: int, connectivity: int) -> np.ndarray:
    """Fill holes (False components that do not touch the raster edge) under `min_px` pixels."""
    labelled, count = ndimage.label(~mask, structure=_structure(connectivity))
    if count == 0:
        return mask.copy()
    sizes = np.bincount(labelled.ravel())
    edge = np.unique(np.concatenate([labelled[0], labelled[-1], labelled[:, 0], labelled[:, -1]]))
    fill = sizes < min_px
    fill[edge] = False
    fill[0] = False
    return mask | fill[labelled]


def postprocess(pred: np.ndarray, observable: np.ndarray, ev_cfg: dict[str, Any]) -> np.ndarray:
    """Steps 1 to 3: observable, majority, small components removed, small holes filled."""
    mask = majority(pred & observable, ev_cfg)
    min_px, conn = int(ev_cfg["min_component_px"]), int(ev_cfg["connectivity"])
    return fill_small_holes(remove_small_components(mask, min_px, conn), min_px, conn)


def polygonize(mask: np.ndarray, grid: Grid, ev_cfg: dict[str, Any]) -> BaseGeometry:
    """Polygons of the True pixels in the fire UTM CRS, simplified with Douglas-Peucker."""
    shapes = features.shapes(
        mask.astype(np.uint8),
        mask=mask,
        connectivity=int(ev_cfg["connectivity"]),
        transform=grid.transform,
    )
    polygons = [shape(geometry) for geometry, value in shapes if value == 1]
    if not polygons:
        return MultiPolygon()
    merged = unary_union(polygons)
    return merged.simplify(float(ev_cfg["simplify_m"]), preserve_topology=True)


def _polygons(geom: BaseGeometry) -> list[Polygon]:
    if geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom]
    return [part for part in getattr(geom, "geoms", []) if isinstance(part, Polygon)]


def exterior_points(geom: BaseGeometry, spacing_m: float) -> np.ndarray:
    """Points every `spacing_m` metres along every exterior ring. Shape (N, 2), metres."""
    points = []
    for polygon in _polygons(geom):
        ring = polygon.exterior
        distances = np.arange(0.0, ring.length, spacing_m)
        points.append(shapely.get_coordinates(shapely.line_interpolate_point(ring, distances)))
    return np.concatenate(points) if points else np.empty((0, 2))


def exterior_rings(geom: BaseGeometry) -> BaseGeometry:
    return shapely.multilinestrings([polygon.exterior for polygon in _polygons(geom)])


def exterior_segments(geom: BaseGeometry) -> np.ndarray:
    """The segments of every exterior ring: one 2-point LineString for each pair of neighbour
    coordinates, in ring order (fire UTM, metres). Shape (M,); empty for an empty geometry."""
    coords = [shapely.get_coordinates(polygon.exterior) for polygon in _polygons(geom)]
    if not coords:
        return np.empty(0, dtype=object)
    starts = np.concatenate([c[:-1] for c in coords])
    ends = np.concatenate([c[1:] for c in coords])
    return shapely.linestrings(np.stack([starts, ends], axis=1))


def distances_to_rings(points: np.ndarray, geom: BaseGeometry) -> np.ndarray:
    """Exact distance in metres from each point (N, 2) to the exterior rings of `geom`.

    The distance of a point is its distance to the nearest segment of the rings
    (`exterior_segments`), found with an STRtree. This is the distance to the rings as a whole,
    without a comparison of every point with every segment. Raises RuntimeError when a point
    gets no nearest segment or more than one result.
    """
    segments = exterior_segments(geom)
    if len(segments) == 0:
        raise ValueError("the geometry has no exterior ring")
    tree = shapely.STRtree(segments)
    index, distance = tree.query_nearest(
        shapely.points(points), return_distance=True, all_matches=False
    )
    count = np.bincount(index[0], minlength=len(points))
    if len(count) != len(points) or (count != 1).any():
        raise RuntimeError(
            f"STRtree.query_nearest gave {int((count == 0).sum())} points no segment and "
            f"{int((count > 1).sum())} points more than one"
        )
    out = np.empty(len(points), dtype=np.float64)
    out[index[0]] = distance  # results in the order of the input points
    return out


def boundary_distances(
    predicted: BaseGeometry, reference: BaseGeometry, ev_cfg: dict[str, Any]
) -> tuple[float, float]:
    """(ASSD, HD95) in metres between the exterior rings of two geometries.

    Points are sampled on each set of rings; each point's distance is the exact distance to the
    other set of rings (`distances_to_rings`). ASSD is the mean over the points of both
    directions. HD95 is the larger of the two directed 95th percentiles. Both are NaN when a
    geometry is empty.
    """
    spacing = float(ev_cfg["ring_sample_m"])
    points_p, points_r = exterior_points(predicted, spacing), exterior_points(reference, spacing)
    if len(points_p) == 0 or len(points_r) == 0:
        return float("nan"), float("nan")
    to_reference = distances_to_rings(points_p, reference)
    to_predicted = distances_to_rings(points_r, predicted)
    assd = float(np.concatenate([to_reference, to_predicted]).mean())
    pct = float(ev_cfg["hd_percentile"])
    hd = float(max(np.percentile(to_reference, pct), np.percentile(to_predicted, pct)))
    return assd, hd


def raster_metrics(
    mask: np.ndarray, label: np.ndarray, labels_cfg: dict[str, Any]
) -> dict[str, Any]:
    """IoU, omission and commission over the pixels whose label is not 255.

    omission = missed reference area / reference area; commission = false predicted area /
    predicted area. A fraction with a zero denominator is NaN. IoU is 1 when neither the
    prediction nor the reference has a burned pixel.
    """
    scored = label != labels_cfg["ignore"]
    reference = (label == labels_cfg["burned"]) & scored
    predicted = mask & scored
    tp = int((predicted & reference).sum())
    fp = int((predicted & ~reference).sum())
    fn = int((~predicted & reference).sum())
    union = tp + fp + fn
    return {
        "iou": tp / union if union else 1.0,
        "omission": fn / (tp + fn) if (tp + fn) else float("nan"),
        "commission": fp / (tp + fp) if (tp + fp) else float("nan"),
        "tp_px": tp,
        "fp_px": fp,
        "fn_px": fn,
    }


def evaluate_fire(
    pred: np.ndarray,
    observable: np.ndarray,
    label: np.ndarray | None,
    reference: BaseGeometry | None,
    grid: Grid,
    train_cfg: dict[str, Any],
    labels_cfg: dict[str, Any],
) -> tuple[dict[str, Any], BaseGeometry, np.ndarray]:
    """Evaluate one binary prediction. Returns (metrics row, predicted polygons, final mask).

    `pred` is the thresholded prediction (p >= 0.5). `label` and `reference` (the reference
    perimeter in the fire UTM CRS) may be None for a fire without a reference; then only the
    prediction area and the empty flag are reported.
    """
    ev_cfg = train_cfg["evaluator"]
    mask = postprocess(pred, observable, ev_cfg)
    polygons = polygonize(mask, grid, ev_cfg)
    row: dict[str, Any] = {
        "empty": bool(not mask.any()),
        "pred_px": int(mask.sum()),
        "pred_area_m2": float(polygons.area),
        "observable_frac": float(observable.mean()),
    }
    if label is not None:
        row.update(raster_metrics(mask, label, labels_cfg))
    if reference is not None:
        row["assd_m"], row["hd95_m"] = boundary_distances(polygons, reference, ev_cfg)
    return row, polygons, mask


def paired_bootstrap(a: np.ndarray, b: np.ndarray, ev_cfg: dict[str, Any]) -> dict[str, float]:
    """Mean of a - b over fires with a percentile confidence interval (paired bootstrap).

    `a` and `b` hold one value per fire in the same order. The caller sorts the fires by
    `Event_ID` first: the interval depends on the order of the fires. Fires where a value is NaN
    (for example an empty prediction, which has no boundary distance) are left out and counted.
    """
    boot = ev_cfg["bootstrap"]
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    keep = np.isfinite(a) & np.isfinite(b)
    diff = a[keep] - b[keep]
    if diff.size == 0:
        return {"n": 0, "dropped": int((~keep).sum()), "mean": float("nan")} | {
            "ci_low": float("nan"),
            "ci_high": float("nan"),
        }
    rng = np.random.default_rng(int(boot["seed"]))
    draws = rng.integers(0, diff.size, size=(int(boot["n"]), diff.size))
    means = diff[draws].mean(axis=1)
    alpha = (1.0 - float(boot["ci"])) / 2.0
    low, high = np.percentile(means, [100.0 * alpha, 100.0 * (1.0 - alpha)])
    return {
        "n": int(diff.size),
        "dropped": int((~keep).sum()),
        "mean": float(diff.mean()),
        "ci_low": float(low),
        "ci_high": float(high),
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Means over fires. Empty predictions are counted; NaN metrics are not averaged."""
    out: dict[str, Any] = {"fires": len(rows), "empty": sum(bool(r.get("empty")) for r in rows)}
    for key in ("iou", "assd_m", "hd95_m", "omission", "commission"):
        values = np.array([r.get(key, np.nan) for r in rows], dtype=np.float64)
        finite = values[np.isfinite(values)]
        out[f"mean_{key}"] = float(finite.mean()) if finite.size else float("nan")
        out[f"n_{key}"] = int(finite.size)
    return out
