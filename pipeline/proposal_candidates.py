"""Construct and rank filament-mask candidates for learned proposals."""

from dataclasses import dataclass

import cv2
import numpy as np
from pycocotools import mask as coco_mask

from pipeline.bridge_postprocessing import bridged_binary

BRIDGE = dict(enabled=True, low_threshold=.25, max_gap=24, seed_min_area=100,
              bridge_radius=2, path_box_margin=20)


def merged_view(baseline, centered, weight):
    # Downweight the edge of each newly processed crop.
    mix = np.minimum(weight, 1) * .65
    mix = np.where((baseline == 0) & (weight > 0), 1., mix)
    return (baseline + mix * (centered - baseline)).astype(np.float32)


FLOOR = 200


BASE_FEATURE_COUNT = 52


BASE_VARIANTS = (
    (.70, True, 0),
    (.50, False, 0),
    (.60, False, 0),
    (.70, False, 0),
    (.80, False, 0),
    (.90, False, 0),
    (.70, False, 2),
    (.70, False, -2),
    (.78, True, 0),
)


KERNEL3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


@dataclass
class Bank:
    rles: list
    areas: np.ndarray
    features: np.ndarray
    baseline: np.ndarray
    unrestricted: np.ndarray
    native: np.ndarray


def encode_region(mask, x, y, shape):
    """Encode a cropped binary mask in the full frame's COCO coordinate system."""
    columns, rows = np.nonzero(mask.T)
    pixels = (columns + x) * shape[0] + rows + y
    splits = np.flatnonzero(np.diff(pixels) != 1) + 1
    starts = pixels[np.r_[0, splits]]
    stops = pixels[np.r_[splits - 1, len(pixels) - 1]] + 1
    runs = np.empty(2 * len(starts) + 1, dtype=np.int64)
    runs[0] = starts[0]
    runs[1::2] = stops - starts
    runs[2:-1:2] = starts[1:] - stops[:-1]
    runs[-1] = shape[0] * shape[1] - stops[-1]
    return coco_mask.frPyObjects([{"size": list(shape), "counts": runs.tolist()}], *shape)[0]


def image_fields(image):
    gray = image.astype(np.float32)
    fine = cv2.GaussianBlur(gray, (0, 0), 2)
    middle = cv2.GaussianBlur(gray, (0, 0), 10)
    coarse = cv2.GaussianBlur(gray, (0, 0), 25)
    residual = middle - gray
    texture = np.sqrt(cv2.boxFilter(residual**2, -1, (75, 75)) + 4)
    return gray, (middle - fine) / texture, (coarse - middle) / texture, texture


def probabilities(values):
    if not len(values):
        return (0.,) * 6
    return (values.mean(), values.std(), values.max(), *np.quantile(values, [.1, .5, .9]))


def mask_features(mask, x, y, fields, maps, variant, source):
    row, col = np.nonzero(mask)
    area = len(row)
    h, w = mask.shape
    sy, sx = fields[0].shape
    cy, cx = (row.mean() + y - sy/2)/(sy/2), (col.mean() + x - sx/2)/(sx/2)
    xy = np.column_stack((row - row.mean(), col - col.mean()))
    short, long = np.sqrt(np.linalg.eigvalsh(xy.T @ xy / area) + 1)
    core = cv2.erode(mask.astype("uint8"), KERNEL3).astype(bool)
    edge = mask & ~core
    yy, xx = max(0, y-12), max(0, x-12)
    sl = np.s_[yy:min(sy, y+h+12), xx:min(sx, x+w+12)]
    padded = np.zeros(fields[0][sl].shape, dtype=np.uint8)
    padded[y-yy:y-yy+h, x-xx:x-xx+w] = mask
    ring = cv2.dilate(padded, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))).astype(bool)
    ring &= padded == 0
    distance = cv2.distanceTransform(padded, cv2.DIST_L2, 3)[padded > 0]
    threshold, bridge, morph = variant
    shape = [np.log(area), np.log1p(long), np.log1p(short), long/short, area/(h*w),
             edge.sum()/area, distance.mean(), distance.max(), cy, abs(cy), abs(cx), np.hypot(cy, cx),
             threshold, bridge, morph, source]
    gray, dark, dark_wide, texture = [field[sl] for field in fields]
    inside = padded > 0
    level = gray[inside]
    brightness = [*np.quantile(level, [.05, .25, .5, .9]), level.std(),
                  dark[inside].mean(), *np.quantile(dark[inside], [.25, .75]),
                  dark_wide[inside].mean(), texture[inside].mean(),
                  float(gray[ring].mean() - level.mean()) if ring.any() else 0.,
                  float(dark[inside].mean() - dark[ring].mean()) if ring.any() else 0.]
    native, other, weight = [field[sl] for field in maps]
    support = weight[inside] >= .10
    native_in, other_in = native[inside], other[inside]
    context = []
    for probability in (native, other):
        patch = probability[y-yy:y-yy+h, x-xx:x-xx+w]
        context.extend((*probabilities(probability[inside]),
                        float(patch[core].mean()) if core.any() else 0.,
                        float(patch[edge].mean()) if edge.any() else 0.,
                        float(probability[ring].mean()) if ring.any() else 0.,
                        float((probability[ring] > .4).mean()) if ring.any() else 0.))
    agreement = [support.mean(), weight[inside].mean(),
                 float(np.abs(native_in[support]-other_in[support]).mean()) if support.any() else 0.,
                 float((other_in[support] >= .6).mean()) if support.any() else 0.]
    return shape + brightness + context + agreement


def build_bank(image, baseline, centered, weight):
    fields = image_fields(image)
    maps = baseline, centered, weight
    rles, areas, features, sources = [], [], [], []
    flags = {"baseline": [], "unrestricted": []}
    seen = set()
    branches = [(baseline, BASE_VARIANTS)]
    for source, (probability, variants) in enumerate(branches):
        for variant in variants:
            threshold, bridge, morph = variant
            binary = bridged_binary(probability, threshold, BRIDGE if bridge else None).astype("uint8")
            if morph:
                k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*abs(morph)+1,)*2)
                binary = cv2.dilate(binary, k) if morph > 0 else cv2.erode(binary, k)
            _, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
            for ident in np.flatnonzero(stats[1:, 4] >= FLOOR) + 1:
                x, y, w, h, area = map(int, stats[ident])
                mask = labels[y:y+h, x:x+w] == ident
                rle = encode_region(mask, x, y, image.shape)
                key = rle["counts"]
                if key in seen:
                    continue
                seen.add(key)
                is_base = source == 0 and variant == BASE_VARIANTS[0]
                flags["baseline"].append(is_base and area >= 475)
                flags["unrestricted"].append(is_base)
                rles.append(rle)
                areas.append(area)
                features.append(mask_features(mask, x, y, fields, maps, variant, source))
                sources.append(source)
    return Bank(rles, np.asarray(areas, dtype=int), np.asarray(features, dtype=np.float32).reshape(-1, BASE_FEATURE_COUNT),
                np.asarray(flags["baseline"], dtype=bool), np.asarray(flags["unrestricted"], dtype=bool),
                np.asarray(sources) == 0)


def pairwise_containment(bank):
    """Fraction of the smaller hypothesis shared by each pair."""
    if not bank.rles:
        return np.zeros((0, 0), np.float32)
    iou = coco_mask.iou(bank.rles, bank.rles, [0] * len(bank.rles))
    area = bank.areas.astype(np.float32)
    intersection = np.rint(iou * (area[:, None] + area[None, :]) / (1 + iou))
    return (intersection / np.minimum(area[:, None], area[None, :])).astype(np.float32)


LOW, HIGH = 500, 3000


FEATURE_COUNT = 80


DETECTOR_FEATURE_COUNT = 12


EXTRA_BRIDGE = dict(BRIDGE, max_gap=36, low_threshold=.16, seed_min_area=120, path_box_margin=20)


@dataclass
class MidBank:
    bank: Bank
    features: np.ndarray
    original: int
    containment: np.ndarray
    sources: np.ndarray


def blend_supported(*maps):
    total = np.sum(maps, axis=0)
    support = np.sum([prob > 0 for prob in maps], axis=0)
    return np.divide(total, support, out=total, where=support > 0)


def cross_view_features(mask, x, y, maps, dark):
    h, w = mask.shape
    y0, x0 = max(0, y-12), max(0, x-12)
    sl = np.s_[y0:y+h+12, x0:x+w+12]
    local = np.zeros(dark[sl].shape, np.uint8)
    local[y-y0:y-y0+h, x-x0:x-x0+w] = mask
    ring = cv2.dilate(local, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))) > local
    inside = local > 0
    values = []
    for probability in maps:
        patch = probability[sl]
        fore, back = patch[inside], patch[ring]
        values.extend([fore.mean(), np.quantile(fore, .15), fore.max(), (fore > .5).mean(),
                       (fore > .75).mean(), back.mean() if len(back) else 0.])
    trough = dark[sl][inside]
    values.extend([np.quantile(trough, .10), trough.std(), (trough > .7).mean(), (trough > 1.4).mean()])
    return values


def detector_features(mask, x, y, proposals):
    if not len(proposals):
        return [0.] * DETECTOR_FEATURE_COUNT
    py, px, score, pw, ph = proposals.T
    h, w = mask.shape
    x0, y0 = px - pw/2, py - ph/2
    x1, y1 = px + pw/2, py + ph/2
    intersection = np.maximum(0, np.minimum(x+w, x1)-np.maximum(x, x0)) * np.maximum(0, np.minimum(y+h, y1)-np.maximum(y, y0))
    box_iou = intersection / np.maximum(w*h + pw*ph - intersection, 1)
    distance = np.hypot(np.maximum(0, np.maximum(x-px, px-x-w)),
                        np.maximum(0, np.maximum(y-py, py-y-h)))
    local = distance <= 24
    inside_box = (px >= x) & (px < x+w) & (py >= y) & (py < y+h)
    inside_mask = np.zeros(len(score), dtype=bool)
    indices = np.flatnonzero(inside_box)
    inside_mask[indices] = mask[(py[indices]-y).astype(int), (px[indices]-x).astype(int)] > 0
    best = np.argmax(score * np.exp(-distance**2/1400))
    size_ratio = np.log((pw[best]*ph[best]+1)/(w*h+1))
    return [score[inside_mask].max(initial=0), score[inside_box].max(initial=0),
            score[local].max(initial=0), np.sum(score[local] > .10), np.sum(score[local] > .04),
            box_iou.max(initial=0), np.max(box_iou*score), score[best], box_iou[best], distance[best]/64,
            size_ratio, float(inside_mask[best])]


def detector_embedding(mask, x, y, embedding):
    h, w = mask.shape
    y0, x0 = max(0, y-18), max(0, x-18)
    y1, x1 = min(y+h+18, embedding.shape[1]*8), min(x+w+18, embedding.shape[2]*8)
    patch = np.zeros((y1-y0, x1-x0), np.uint8)
    patch[y-y0:y-y0+h, x-x0:x-x0+w] = mask
    ring = cv2.dilate(patch, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))) > patch

    def average(binary):
        rows, cols = np.nonzero(binary)
        if not len(rows):
            return np.zeros(embedding.shape[0], dtype=np.float32)
        keys = ((rows+y0)//8) * embedding.shape[2] + (cols+x0)//8
        cells, weights = np.unique(keys, return_counts=True)
        return np.average(embedding.reshape(embedding.shape[0], -1)[:, cells], axis=1, weights=weights)

    foreground = average(patch)
    background = average(ring)
    return [*foreground, *(foreground-background)]


def split_probability(probability, detections):
    """Propose a split only when two separated detector centers lie in one component."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats((probability >= .48).astype(np.uint8))
    output = probability.copy()
    seeds = detections[detections[:, 2] >= .13]
    for ident in np.flatnonzero((stats[1:, 4] >= 1050) & (stats[1:, 4] <= 7600)) + 1:
        x, y, w, h, _ = map(int, stats[ident])
        use = seeds[(seeds[:, 0] >= y) & (seeds[:, 0] < y+h)
                    & (seeds[:, 1] >= x) & (seeds[:, 1] < x+w)]
        centers = []
        for row, col, score, width, height in use:
            if labels[int(row), int(col)] != ident:
                continue
            if any(np.hypot(row-r, col-c) < max(28, .26*max(width, height, a, b))
                   for r, c, a, b in centers):
                continue
            centers.append((row, col, width, height))
        if len(centers) < 2:
            continue
        yy, xx = np.ogrid[y:y+h, x:x+w]
        distances = np.stack([(yy-row)**2 + (xx-col)**2 for row, col, _, _ in centers])
        assigned = (distances.argmin(axis=0)+1).astype(np.uint8)
        edge = cv2.dilate(assigned, np.ones((3, 3), np.uint8)) != cv2.erode(assigned, np.ones((3, 3), np.uint8))
        region = output[y:y+h, x:x+w]
        region[edge & (labels[y:y+h, x:x+w] == ident)] = 0
    return output


def build_mid_bank(image, native, centered, weight, wide, contrast, detection):
    base = build_bank(image, native, centered, weight)
    original = len(base.areas)
    fields = image_fields(image)
    native_maps = native, centered, weight
    fused = blend_supported(merged_view(native, centered, weight), wide, contrast)
    cross_maps = native, wide, contrast, fused
    sources = [0] * original
    features = []
    for i, rle in enumerate(base.rles):
        x, y, w, h = map(int, coco_mask.toBbox(rle))
        mask = coco_mask.decode(rle)[y:y+h, x:x+w]
        values = list(base.features[i]) + cross_view_features(mask, x, y, cross_maps, fields[1])
        values += detector_features(mask, x, y, detection[0])
        values += detector_embedding(mask, x, y, detection[2])
        features.append(values)
    rles, areas = list(base.rles), base.areas.tolist()
    seen = {rle["counts"] for rle in rles}
    variants = (
        (native, ((.40, 0, 0), (.55, 2, 0), (.70, 2, 0), (.65, 0, 3), (.75, 0, -3))),
        (fused, ((.45, 0, 0), (.60, 0, 0), (.72, 0, 0), (.84, 0, 0),
                 (.62, 2, 0), (.75, 2, 0), (.65, 0, 3), (.75, 0, -3))),
        (wide, ((.46, 0, 0), (.59, 0, 0), (.72, 0, 0), (.85, 0, 0), (.63, 2, 0))),
        (contrast, ((.50, 0, 0), (.65, 0, 0), (.78, 0, 0), (.68, 2, 0))),
        (merged_view(native, centered, weight), ((.48, 0, 0), (.63, 0, 0), (.76, 0, 0), (.68, 2, 0))),
    )
    partition = split_probability(blend_supported(fused, detection[1]), detection[0])
    variants += (
        (detection[1], ((.44, 0, 0), (.57, 0, 0), (.70, 0, 0), (.83, 0, 0), (.67, 2, 0))),
        (partition, ((.54, 0, 0), (.66, 0, 0), (.78, 0, 0))),
    )
    for source, (probability, params) in enumerate(variants, 1):
        for cutoff, bridge, morph in params:
            binary = bridged_binary(probability, cutoff, EXTRA_BRIDGE if bridge else None).astype(np.uint8)
            if morph:
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*abs(morph)+1,)*2)
                binary = cv2.dilate(binary, kernel) if morph > 0 else cv2.erode(binary, kernel)
            _, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
            for ident in np.flatnonzero((stats[1:, 4] >= LOW) & (stats[1:, 4] <= HIGH)) + 1:
                x, y, w, h, area = map(int, stats[ident])
                mask = labels[y:y+h, x:x+w] == ident
                rle = encode_region(mask, x, y, image.shape)
                if source >= 6:
                    py, px = detection[0][:40, :2].T
                    if not np.any((py >= y-24) & (py < y+h+24) & (px >= x-24) & (px < x+w+24)):
                        continue
                if rle["counts"] in seen:
                    continue
                seen.add(rle["counts"])
                sources.append(source)
                rles.append(rle)
                areas.append(area)
                values = mask_features(mask, x, y, fields, native_maps, (cutoff, bool(bridge), morph), source)
                values += cross_view_features(mask, x, y, cross_maps, fields[1])
                values += detector_features(mask, x, y, detection[0])
                values += detector_embedding(mask, x, y, detection[2])
                features.append(values)
    count = FEATURE_COUNT + DETECTOR_FEATURE_COUNT + 2 * detection[2].shape[0]
    features = np.asarray(features, dtype=np.float32).reshape(-1, count)
    added = len(areas) - original
    bank = Bank(rles, np.asarray(areas), features, np.pad(base.baseline, (0, added)),
                np.pad(base.unrestricted, (0, added)), np.asarray(sources) == 0)
    return MidBank(bank, features, original, pairwise_containment(bank), np.asarray(sources))


def eligible_mid(areas):
    return (areas >= LOW) & (areas <= HIGH)


def graph_features(areas, containment, sources):
    intersection = containment * np.minimum(areas[:, None], areas[None, :])
    iou = intersection / (areas[:, None] + areas[None, :] - intersection)
    np.fill_diagonal(iou, 0)
    by_source = []
    for i in range(7):
        overlaps = iou[:, sources == i]
        by_source.extend((overlaps.max(axis=1, initial=0), np.log1p((overlaps > .5).sum(axis=1))))
    return np.column_stack([*by_source, (iou > .6).sum(axis=1),
                            np.log1p((iou > .30).sum(axis=1))]).astype(np.float32)


class Anchors:
    def __init__(self, areas, containment, sources, incumbent):
        self.areas = areas
        self.incumbent = incumbent
        self.mid = eligible_mid(areas)
        self.protected = incumbent & ~self.mid
        self.original_mid = np.flatnonzero(incumbent & self.mid)
        self.conflict = containment >= .42
        self.native = sources <= 1
        self.candidates = self.mid & ~incumbent & ~self.conflict[self.protected].any(axis=0)


def edit(anchors, quality, rule):
    keep = anchors.incumbent.copy()
    if not rule["extra"]:
        choices = anchors.candidates & anchors.native
    else:
        choices = anchors.candidates
    original_mid = anchors.original_mid
    if floor := rule.get("guard_below", 0):
        protected = anchors.incumbent & (anchors.areas < floor)
        choices = choices & ~anchors.conflict[protected].any(axis=0)
        original_mid = original_mid[anchors.areas[original_mid] >= floor]
    add = np.where(anchors.areas < 1000, rule["add"], rule.get("add_large", rule["add"]))
    drop = np.where(anchors.areas < 1000, rule["drop"], rule.get("drop_large", rule["drop"]))
    indexes = np.flatnonzero(choices & (quality >= np.minimum(add, rule["swap_floor"])))
    indexes = indexes[np.argsort(-quality[indexes], kind="stable")]
    # A replacement can repair the contour or combine overlapping fragments.
    for index in indexes[quality[indexes] >= rule["swap_floor"]]:
        conflicts = keep & anchors.conflict[index]
        if not conflicts.any() or np.any(conflicts & ~anchors.incumbent):
            continue
        other = quality[conflicts]
        gain = quality[index] - np.maximum(other - .17, .025).sum() - .17
        if gain >= rule["margin"]:
            keep[conflicts] = False
            keep[index] = True
    # Drop the weakest original proposals before admitting new instances.
    keep[original_mid] &= quality[original_mid] >= drop[original_mid]
    suppressed = anchors.conflict[keep].any(axis=0)
    for index in indexes[quality[indexes] >= add[indexes]]:
        if not suppressed[index]:
            keep[index] = True
            suppressed |= anchors.conflict[index]
    return keep
