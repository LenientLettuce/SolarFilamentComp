"""Generate whole-filament hypotheses from the three MOAB probability maps."""

from dataclasses import dataclass

import cv2
import numpy as np
from pycocotools import mask as rle
import torch

from MOAB.ensemble import as_instances, member_logits, selected_indices, three_view_probabilities
from MOAB.routing import COORDS, STRIDE, crop
from pipeline.data import TILE_SIZE
from pipeline.evaluate import overlap_ious, rle_areas
from pipeline.predict import blend_window


MEMBERS = ("base", "small", "large")
MODES = ("original", "extend", "trim")
MIN_CANDIDATE_AREA = 100


@dataclass
class Candidate:
    mask: dict
    features: np.ndarray
    anchor: int
    primary: int
    supplement: int
    mode: str


@torch.inference_mode()
def predict_members(image, router, cutoff, models, device, batch_size):
    """Run TTA and Hann blending independently for each member."""
    coords = [COORDS[index] for index in selected_indices(router, cutoff, image, device)]
    total = np.zeros((len(models), *image.shape), dtype=np.float32)
    weights = np.zeros(image.shape, dtype=np.float32)
    window = blend_window(TILE_SIZE, STRIDE)
    for offset in range(0, len(coords), batch_size):
        chunk = coords[offset:offset + batch_size]
        patches = np.stack([crop(image, coord) for coord in chunk])
        _, logits = member_logits(models, patches, device)
        mean = three_view_probabilities(models, patches, device, logits.sigmoid()).cpu().numpy()
        for coord, probability in zip(chunk, mean, strict=True):
            crop(total, coord)[:] += probability * window
            crop(weights, coord)[:] += window
    np.divide(total, weights, out=total, where=weights > 0)
    return total


def intersections(left, right, left_areas, right_areas):
    if not left or not right:
        return np.zeros((len(left), len(right)), dtype=np.float64)
    iou = rle.iou(left, right, [0] * len(right))
    return np.rint(iou * (left_areas[:, None] + right_areas[None, :]) / (1 + iou))


def mask_features(mask, area, maps, image):
    """Summarize mask shape, contrast and each model's support inside the mask."""
    x, y, width, height = rle.toBbox(mask).astype(int)
    left, top = max(0, x - 3), max(0, y - 3)
    region = np.s_[top:y + height + 3, left:x + width + 3]
    binary = rle.decode(mask)[region].astype(bool)
    ring = cv2.dilate(binary.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & ~binary
    pixels = image[region]
    brightness = pixels[binary].mean() / 255
    surroundings = pixels[ring].mean() / 255 if ring.any() else brightness
    vals = maps[(slice(None), *region)][:, binary]
    radial = np.hypot((x + width / 2) / image.shape[1] - .5, (y + height / 2) / image.shape[0] - .5)
    return np.r_[
        np.log1p([area, max(width, height), min(width, height)]),
        area / (width * height), radial, brightness, surroundings - brightness,
        vals.mean(axis=1), vals.std(axis=1), (vals >= .55).mean(axis=1),
    ]


def build_candidates(maps, image, postprocess):
    masks = []
    sources = []
    for index, probability in enumerate(maps):
        predicted = as_instances(probability, postprocess["threshold"], MIN_CANDIDATE_AREA)
        masks.extend(predicted)
        sources.extend([index] * len(predicted))
    if not masks:
        return []
    sources = np.asarray(sources)
    areas = rle_areas(masks)
    inter = intersections(masks, masks, areas, areas)
    overlaps = overlap_ious(inter, areas, areas)
    same_source = sources[:, None] == sources[None, :]
    overlaps[same_source] = 0
    support = np.column_stack([overlaps[:, sources == index].max(axis=1, initial=0)
                               for index in range(len(MEMBERS))])
    descriptors = [mask_features(mask, area, maps, image) for mask, area in zip(masks, areas, strict=True)]
    candidates = []
    hot = np.eye(len(MEMBERS), dtype=np.float32)

    def candidate(anchor, peer, mode, mask, descriptor, area_change, overlap):
        primary = int(sources[anchor])
        supplement = int(sources[peer]) if peer is not None else -1
        features = np.r_[descriptors[anchor], descriptor, support[anchor], hot[primary],
                         hot[supplement] if peer is not None else np.zeros(len(MEMBERS)),
                         MODE_FEATURES[mode], area_change, overlap]
        return Candidate(mask, features.astype(np.float32), anchor, primary, supplement, mode)

    for index, original in enumerate(masks):
        candidates.append(candidate(index, None, "original", original, descriptors[index], 0, 0))
        for source in range(len(MEMBERS)):
            matches = np.flatnonzero((sources == source) & (overlaps[index] >= .25))
            if not len(matches):
                continue
            peer = int(matches[overlaps[index, matches].argmax()])
            overlap = inter[index, peer]
            extension = areas[peer] - overlap
            trim = areas[index] - overlap
            operations = []
            if 0.03 * areas[index] <= extension <= .60 * areas[index]:
                operations.append(("extend", False))
            if overlap >= MIN_CANDIDATE_AREA and 0.03 * areas[index] <= trim <= .35 * areas[index]:
                operations.append(("trim", True))
            for mode, intersect in operations:
                mask = rle.merge([original, masks[peer]], intersect=intersect)
                area = int(rle.area(mask))
                candidates.append(candidate(index, peer, mode, mask, mask_features(mask, area, maps, image),
                                            np.log(area / areas[index]), overlaps[index, peer]))
    return candidates


MODE_FEATURES = dict(zip(MODES, np.eye(len(MODES), dtype=np.float32), strict=True))


def match_targets(candidates, drawings):
    """Return match probability and conditional overlap across annotator drawings."""
    from pipeline.evaluate import IOU_THRESHOLD

    masks = [candidate.mask for candidate in candidates]
    if not masks:
        return np.empty((0, 2), dtype=np.float32)
    areas = rle_areas(masks)
    iou_sum = np.zeros(len(masks))
    matches = np.zeros(len(masks))
    count = 0
    for drawing in drawings:
        if not drawing:
            continue
        truth_areas = rle_areas(drawing)
        inter = intersections(masks, drawing, areas, truth_areas)
        best = overlap_ious(inter, areas, truth_areas).max(axis=1)
        hit = best > IOU_THRESHOLD
        iou_sum += best * hit
        matches += hit
        count += 1
    return np.column_stack((matches / max(count, 1),
                            np.divide(iou_sum, np.maximum(matches, 1)))).astype(np.float32)
