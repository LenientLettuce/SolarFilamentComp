"""Connect nearby high-confidence chunks with locally supported low-threshold paths."""
import heapq
import math

import cv2
import numpy as np

from pipeline.inference_settings import bridge_settings


def candidate_bridges(probability, threshold=.65, max_gap=24, seed_min_area=25):
    """Return pairs and their probability-weighted local paths, before area filtering.

    Distance is Euclidean between closest foreground pixel centers. A path stays
    within a local box around those endpoints (half the gap plus two pixels of
    margin), so it cannot wander along an unrelated low-confidence structure.
    """
    high = probability >= threshold
    count, labels, stats, _ = cv2.connectedComponentsWithStats(high.astype('uint8'), 8)
    ids = np.flatnonzero(stats[:, cv2.CC_STAT_AREA] >= seed_min_area)
    ids = ids[ids != 0]
    boundaries = {}
    for i in ids:
        x, y, w, h, _ = stats[i]
        mask = (labels[y:y+h, x:x+w] == i).astype('uint8')
        edge = mask & ~cv2.erode(mask, np.ones((3, 3), 'uint8'), borderType=cv2.BORDER_CONSTANT, borderValue=0)
        points = np.argwhere(edge).astype('float32')
        points += (y, x)
        boundaries[i] = points
    pairs = []
    for a, i in enumerate(ids):
        xi, yi, wi, hi, _ = stats[i]
        for j in ids[a+1:]:
            xj, yj, wj, hj, _ = stats[j]
            dx = max(0, xi-(xj+wj-1), xj-(xi+wi-1))
            dy = max(0, yi-(yj+hj-1), yj-(yi+hi-1))
            if dx*dx+dy*dy > max_gap*max_gap:
                continue
            distances, indices = cv2.batchDistance(boundaries[i], boundaries[j], cv2.CV_32F, normType=cv2.NORM_L2, K=1)
            k = int(distances.argmin())
            distance = float(distances[k, 0])
            if distance <= max_gap:
                pairs.append((distance, tuple(boundaries[i][k].astype(int)),
                              tuple(boundaries[j][indices[k, 0]].astype(int)),
                              min(int(stats[i, 4]), int(stats[j, 4]))))
    return high, pairs


def supported_path(probability, start, end, low_threshold, max_gap):
    """Dijkstra path, favouring high probabilities and forbidding subthreshold pixels."""
    margin = int(math.ceil(max_gap / 2)) + 2
    y0, x0 = np.maximum(np.minimum(start, end)-margin, 0)
    y1, x1 = np.minimum(np.maximum(start, end)+margin+1, probability.shape)
    patch = probability[y0:y1, x0:x1]
    start = (start[0]-y0, start[1]-x0)
    end = (end[0]-y0, end[1]-x0)
    costs = np.full(patch.shape, np.inf)
    costs[start] = 0
    previous = {}
    queue = [(0., start)]
    while queue:
        cost, point = heapq.heappop(queue)
        if cost != costs[point]:
            continue
        if point == end:
            path = [point]
            while point != start:
                point = previous[point]
                path.append(point)
            return np.array(path) + (y0, x0)
        y, x = point
        for dy, dx in ((-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)):
            yy, xx = y+dy, x+dx
            if not (0 <= yy < patch.shape[0] and 0 <= xx < patch.shape[1]):
                continue
            if patch[yy, xx] < low_threshold:
                continue
            new = cost + (math.sqrt(2) if dy and dx else 1) / max(float(patch[yy, xx]), .01)
            if new < costs[yy, xx]:
                costs[yy, xx] = new
                previous[(yy, xx)] = (y, x)
                heapq.heappush(queue, (new, (yy, xx)))
    return None


def add_bridges(probability, high, paths, low_threshold, radius=2):
    bridge = np.zeros(high.shape, 'uint8')
    for path in paths:
        if path is not None:
            bridge[path[:, 0], path[:, 1]] = 1
    if radius:
        bridge = cv2.dilate(bridge, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1, 2*radius+1)))
    # Only the supported bridge difference is added; original chunks stay intact.
    return high | (bridge.astype(bool) & (probability >= low_threshold))


def filtered_labels(binary, min_area=475):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary.astype('uint8'), 8)
    keep = stats[:, 4] >= min_area
    keep[0] = False
    mapping = np.zeros(count, 'int32')
    mapping[keep] = np.arange(1, int(keep.sum())+1)
    return mapping[labels], stats[keep, 4].astype('int64')


def probability_to_bridged_instances(probability, threshold=.65, min_area=475,
                                     low_threshold=.4, max_gap=24, seed_min_area=25,
                                     bridge_radius=2, path_box_margin=20):
    """Standalone inference entry point; uses no annotations or GT information.

    The margin default matches the experiment, whose path searches share a
    36-pixel search-gap setting (36/2+2 = 20 pixels of local margin).
    """
    config = dict(enabled=True, low_threshold=low_threshold, max_gap=max_gap,
                  seed_min_area=seed_min_area, bridge_radius=bridge_radius, path_box_margin=path_box_margin)
    binary = bridged_binary(probability, threshold, config)
    labels, areas = filtered_labels(binary, max(1, min_area))
    return [labels == j for j in range(1, len(areas)+1)]


def bridged_binary(probability, threshold, settings=None):
    """Add supported bridges before closing or final area filtering."""
    return next(bridge_variants(probability, threshold, [settings]))


def bridge_variants(probability, threshold, settings):
    """Yield masks while sharing pair detection and local paths during PQ tuning."""
    configs = [bridge_settings(config, threshold) for config in settings]
    active = [config for config in configs if config['enabled']]
    if active:
        high, pairs = candidate_bridges(probability, threshold, max(c['max_gap'] for c in active),
                                        min(c['seed_min_area'] for c in active))
    else:
        high, pairs = probability >= threshold, []
    cache = {}
    for config in configs:
        if not config['enabled']:
            yield high
            continue
        paths = []
        for i, pair in enumerate(pairs):
            if pair[0] > config['max_gap'] or pair[3] < config['seed_min_area']:
                continue
            key = (i, config['low_threshold'], config['path_box_margin'])
            if key not in cache:
                cache[key] = supported_path(probability, pair[1], pair[2], config['low_threshold'],
                                             2*(config['path_box_margin']-2))
            paths.append(cache[key])
        yield add_bridges(probability, high, paths, config['low_threshold'], config['bridge_radius'])
