"""CLAHE candidate selection from tests/Connected_Components_Comparison.ipynb.

The intensity-aware flood fill is intentional: ordinary binary connected
components would also connect neighbors with incompatible grayscale values.
CLAHE is used only to choose tiles; the U-Net still receives raw grayscale.
"""

from __future__ import annotations

import math
from collections import deque

import cv2
import numpy as np

from pipeline.inference_settings import component_selection_settings

DEFAULT_COMPONENT_FILTER = {
    "intensity_tolerance": 8,
    "max_span": 300,
    "top_percent": 2.0,
    "clahe_clip_limit": 2.5,
    "clahe_grid_size": (8, 8),
    "local_background_sigma": 18.0,
    "dark_response_percentile": 98.0,
    "min_area_fraction": 2e-6,
}


def largest_solar_disk(gray: np.ndarray, *, fallback_full_image: bool = True) -> np.ndarray:
    """Largest Otsu region eroded at the limb, optionally rejecting ambiguous uniform frames."""
    smooth = cv2.GaussianBlur(gray, (0, 0), sigmaX=5.0, sigmaY=5.0)
    _, non_black = cv2.threshold(smooth, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    non_black = cv2.morphologyEx(
        non_black, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)),
    )
    count, labels, stats, _ = cv2.connectedComponentsWithStats(non_black, connectivity=8)
    if count <= 1:
        return np.full(gray.shape, fallback_full_image, dtype=bool)
    if not fallback_full_image and non_black.all():
        return np.zeros_like(gray, dtype=bool)
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    disk = (labels == largest).astype(np.uint8)
    radius = max(3, int(round(min(gray.shape) * 0.02)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    return cv2.erode(disk, kernel, iterations=1).astype(bool)


def intensity_connected_labels(candidate: np.ndarray, gray: np.ndarray,
                               intensity_tolerance: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """8-neighbor flood fill; return labels, areas and max(x span, y span).

    Spans are coordinate differences (max - min), as in the comparison notebook,
    rather than Euclidean lengths or inclusive bounding-box pixel counts.
    """
    height, width = gray.shape
    candidate_flat = candidate.ravel().astype(bool)
    gray_flat = gray.ravel()
    visited = np.zeros(gray.size, dtype=bool)
    labels_flat = np.zeros(gray.size, dtype=np.int32)
    areas, spans = [], []
    for seed in np.flatnonzero(candidate_flat):
        if visited[seed]:
            continue
        label = len(areas) + 1
        visited[seed] = True
        labels_flat[seed] = label
        queue = deque([int(seed)])
        area = 0
        left, right, top, bottom = width, -1, height, -1
        while queue:
            current = queue.popleft()
            area += 1
            row, col = divmod(current, width)
            left, right = min(left, col), max(right, col)
            top, bottom = min(top, row), max(bottom, row)
            intensity = int(gray_flat[current])
            for dr in (-1, 0, 1):
                nr = row + dr
                if not 0 <= nr < height:
                    continue
                for dc in (-1, 0, 1):
                    nc = col + dc
                    if (dr == 0 and dc == 0) or not 0 <= nc < width:
                        continue
                    neighbor = nr * width + nc
                    if visited[neighbor] or not candidate_flat[neighbor]:
                        continue
                    if abs(int(gray_flat[neighbor]) - intensity) <= intensity_tolerance:
                        visited[neighbor] = True
                        labels_flat[neighbor] = label
                        queue.append(neighbor)
        areas.append(area)
        spans.append(max(right - left, bottom - top))
    return (labels_flat.reshape(gray.shape), np.asarray(areas, dtype=np.int64),
            np.asarray(spans, dtype=np.int64))


def largest_component_ids(areas, spans, minimum_area=8, max_span=300, top_percent=2.0):
    """Largest ceil(2% * eligible count) by area, after area/span rejection."""
    if max_span < 0 or not 0 < top_percent <= 100:
        raise ValueError("max_span must be >= 0 and top_percent must be in (0, 100]")
    areas, spans = np.asarray(areas), np.asarray(spans)
    eligible = np.flatnonzero((areas >= minimum_area) & (spans <= max_span))
    keep_count = int(math.ceil(len(eligible) * top_percent / 100.0))
    order = np.argsort(-areas[eligible], kind="stable")
    return (eligible[order[:keep_count]] + 1).astype(np.int32)


def select_component_mask(image: np.ndarray, **overrides) -> np.ndarray:
    """Pixels of the largest 2% of eligible components detected after CLAHE.

    Components spanning more than 300 px along either axis are rejected before
    ranking. An empty disk, response or eligible set produces an all-false mask.
    """
    config = {**DEFAULT_COMPONENT_FILTER, **overrides}
    if image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError("component selection requires a 2-D uint8 grayscale image")
    tolerance = config["intensity_tolerance"]
    if not 0 <= tolerance <= 255:
        raise ValueError("intensity_tolerance must be in [0, 255]")
    gray = cv2.createCLAHE(
        clipLimit=float(config["clahe_clip_limit"]),
        tileGridSize=tuple(config["clahe_grid_size"]),
    ).apply(image)
    disk = largest_solar_disk(gray)
    if not disk.any():
        return np.zeros_like(image, dtype=bool)
    sigma = float(config["local_background_sigma"])
    background = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma, sigmaY=sigma)
    response = cv2.subtract(background, gray)
    values = response[disk].reshape(-1, 1)
    otsu, _ = cv2.threshold(values, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    threshold = max(float(otsu), float(np.percentile(values, config["dark_response_percentile"])))
    # Unlike >= 0 alone, the response > 0 guard keeps a featureless image empty.
    candidate = (response >= threshold) & (response > 0) & disk
    labels, areas, spans = intensity_connected_labels(candidate, gray, int(tolerance))
    minimum_area = max(8, int(round(gray.size * config["min_area_fraction"])))
    keep_ids = largest_component_ids(areas, spans, minimum_area, config["max_span"], config["top_percent"])
    return np.isin(labels, keep_ids)


def seed_regions(image):
    """High-contrast seeds reconstruct their weaker connected dark body.

    No top-percent ranking, maximum-span rejection, or fixed limb erosion.
    The raw uint8 image still reaches the model unchanged except for /255.
    Components determine windows, never the final segmentation mask.
    """
    gray = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(image)
    smooth = cv2.GaussianBlur(image, (0, 0), 5)
    _, disk = cv2.threshold(smooth, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(disk, connectivity=8)
    if n <= 1:
        return np.zeros_like(image, bool), np.zeros_like(image, bool), []
    disk = lab == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    disk = cv2.morphologyEx(disk.astype('uint8'), cv2.MORPH_CLOSE,
                           cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))).astype(bool)
    response = cv2.subtract(cv2.GaussianBlur(gray, (0, 0), 18), gray)
    values = response[disk]
    otsu, _ = cv2.threshold(values.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    high = max(float(otsu), float(np.percentile(values, 98)))
    low = min(high, max(float(otsu) * .5, float(np.percentile(values, 90))))
    strong = (response >= high) & (response > 0) & disk
    weak = (response >= low) & (response > 0) & disk
    n, labels, stats, _ = cv2.connectedComponentsWithStats(strong.astype('uint8'), connectivity=8)
    ids = np.flatnonzero(stats[:, cv2.CC_STAT_AREA] >= 12)
    strong &= np.isin(labels, ids[ids != 0])
    n, labels, stats, _ = cv2.connectedComponentsWithStats(weak.astype('uint8'), connectivity=8)
    keep = np.unique(labels[strong]); keep = keep[keep != 0]
    support = weak & np.isin(labels, keep)
    groups = []
    for ident in keep:
        x, y, w, h, area = map(int, stats[ident])
        patch = labels[y:y+h, x:x+w] == ident
        yy, xx = np.nonzero(patch & strong[y:y+h, x:x+w])
        # Center on actual seeds rather than the center of a potentially long box.
        groups.append(dict(y=y, x=x, h=h, w=w, area=area,
                           centers=list(zip((yy+y).tolist(), (xx+x).tolist())),
                           strength=float(response[y:y+h, x:x+w][patch].sum())))
    return strong, support, sorted(groups, key=lambda g: -g['strength'])


def centered_seed_coords(shape, groups, known=(), budget=32, tile=256):
    """Bounded native 256 crops with 64px halo around seed/body locations.

    First cover distinct groups, then long-group seeds. Avoid wasting requests
    when an existing view already contains the point in its central 128 square.
    """
    if budget < 0 or tile < 4 or min(shape) < tile:
        raise ValueError("budget must be nonnegative and image sides must fit the tile")
    if budget == 0:
        return []
    margin = tile//4
    selected = []; known = set(known)
    queues = []
    for g in groups:
        points = np.asarray(g['centers'])
        # Deterministic spatial order, bounded work even for huge regions.
        points = points[np.lexsort((points[:, 1], points[:, 0]))]
        indices = np.unique(np.linspace(0, len(points)-1, min(16, len(points))).astype(int))
        median = points[len(points)//2]
        queues.append([median.tolist()] + points[indices].tolist())
    for depth in range(17):
        for points in queues:
            if depth >= len(points):
                continue
            y, x = points[depth]
            if any(yy+margin <= y < yy+tile-margin and xx+margin <= x < xx+tile-margin for yy, xx in known | set(selected)):
                continue
            coord = (int(np.clip(y-tile//2, 0, shape[0]-tile)), int(np.clip(x-tile//2, 0, shape[1]-tile)))
            if coord not in known and coord not in selected:
                selected.append(coord)
                if len(selected) >= budget:
                    return selected
    return selected


def filter_small_components(mask, min_area=100, neighbor_gap=12):
    """Keep large components and small ones near another selected component.

    Eight-connected component areas and Euclidean foreground-center distances
    are measured at native resolution. Proximity is checked against the original
    mask, so a pair of small components can preserve each other. No dilation or
    connecting pixels are added. neighbor_gap=0 is the hard area-cutoff control.
    """
    if min_area < 1 or neighbor_gap < 0:
        raise ValueError('min_area must be positive and neighbor_gap nonnegative')
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype('uint8'), connectivity=8)
    keep = stats[:, 4] >= min_area
    keep[0] = False
    for ident in range(1, count):
        if keep[ident] or not neighbor_gap:
            continue
        x, y, w, h, _ = stats[ident]
        x0, y0 = max(0, x-neighbor_gap), max(0, y-neighbor_gap)
        x1, y1 = min(mask.shape[1], x+w+neighbor_gap), min(mask.shape[0], y+h+neighbor_gap)
        patch = labels[y0:y1, x0:x1]
        other = (patch != 0) & (patch != ident)
        if other.any():
            distances = cv2.distanceTransform((~other).astype('uint8'), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
            keep[ident] = distances[patch == ident].min() <= neighbor_gap
    return keep[labels], dict(components_before=count-1, components_after=int(keep.sum()),
                             pixels_before=int(mask.sum()), pixels_after=int(stats[keep, 4].sum()))


def restrict_groups(groups, retained_seeds):
    """Preserve original body-group ordering, but only center retained seeds."""
    result = []
    for group in groups:
        centers = [(y, x) for y, x in group['centers'] if retained_seeds[y, x]]
        if centers:
            result.append({**group, 'centers': centers})
    return result


def select_inference_mask(image, component_filter=None, component_selection=None):
    """Base crop mask with the same configurable cleanup used by submission."""
    config = component_selection_settings(component_selection)
    mask = select_component_mask(image, **(component_filter or {}))
    if config['enabled']:
        mask, _ = filter_small_components(mask, config['min_area'], config['neighbor_gap'])
    return mask
