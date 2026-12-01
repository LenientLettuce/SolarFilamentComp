"""Mid-size proposals and cross-view evidence from the frozen model."""

from dataclasses import dataclass

import cv2
import numpy as np
from pycocotools import mask as coco_mask

from inference_round2.candidates import (
    Bank, build_bank, encode_region, image_fields, mask_features, pairwise_containment,
)
from inference_round2.views import merged_view
from inference_study.study import BRIDGE
from pipeline.bridge_postprocessing import bridged_binary


LOW, HIGH = 500, 3000
FEATURE_COUNT = 80
PROBE_FEATURE_COUNT = 214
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


def probe_features(mask, x, y, probe):
    from inference_round3.embeddings import STEP

    probability, embeddings, support = probe
    row, col = np.nonzero(mask)
    active = probability[y + row, x + col]
    h, w = mask.shape
    y0, x0 = max(y-12, 0), max(x-12, 0)
    local = np.zeros(probability[y0:y+h+12, x0:x+w+12].shape, dtype=np.uint8)
    local[y-y0:y-y0+h, x-x0:x-x0+w] = mask
    ring = cv2.dilate(local, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))) > local
    r, c = np.nonzero(ring)

    def average(ys, xs):
        ys, xs = ys//STEP, xs//STEP
        keep = support[ys, xs] > .12
        if not keep.any():
            return np.zeros(embeddings.shape[0], dtype=np.float32)
        cells, counts = np.unique(ys[keep] * support.shape[1] + xs[keep], return_counts=True)
        vectors = embeddings.reshape(embeddings.shape[0], -1)[:, cells]
        return np.average(vectors, axis=1, weights=counts)

    inside = average(y+row, x+col)
    outside = average(y0+r, x0+c)
    stats = [active.mean(), np.quantile(active, .15), active.max(), (active > .5).mean(),
             (active > .75).mean(), (active > 0).mean()]
    return [*stats, *inside, *(inside-outside)]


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


def build_mid_bank(image, native, centered, weight, wide, contrast, probe=None, detection=None,
                   adaptive_detector=False):
    base = build_bank(image, native, centered, weight, use_extra=False)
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
        if probe is not None:
            values += probe_features(mask, x, y, probe)
        if detection is not None:
            values += detector_features(mask, x, y, detection[0])
            if len(detection) == 3:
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
    if probe is not None:
        variants += ((probe[0], ((.45, 0, 0), (.59, 0, 0), (.72, 0, 0), (.86, 0, 0), (.68, 2, 0))),)
    if detection is not None:
        variants += ((detection[1], ((.44, 0, 0), (.57, 0, 0), (.70, 0, 0), (.83, 0, 0), (.67, 2, 0))),)
    if adaptive_detector and detection is not None:
        partition = split_probability(blend_supported(fused, detection[1]), detection[0])
        variants += ((partition, ((.54, 0, 0), (.66, 0, 0), (.78, 0, 0))),)
    first_detector_source = 7 if probe is not None else 6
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
                if detection is not None and source >= first_detector_source:
                    py, px = detection[0][:40 if adaptive_detector else 28, :2].T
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
                if probe is not None:
                    values += probe_features(mask, x, y, probe)
                if detection is not None:
                    values += detector_features(mask, x, y, detection[0])
                    if len(detection) == 3:
                        values += detector_embedding(mask, x, y, detection[2])
                features.append(values)
    count = FEATURE_COUNT if probe is None else PROBE_FEATURE_COUNT
    if detection is not None:
        count += DETECTOR_FEATURE_COUNT
        if len(detection) == 3:
            count += 2 * detection[2].shape[0]
    features = np.asarray(features, dtype=np.float32).reshape(-1, count)
    flags = np.zeros(len(areas), dtype=bool)
    bank = Bank(rles, np.asarray(areas), features, flags, flags, np.asarray(sources) == 0)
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
