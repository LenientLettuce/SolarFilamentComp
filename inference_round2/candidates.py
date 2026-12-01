"""Build mask hypotheses and measure their evidence without annotations."""

from dataclasses import dataclass

import cv2
import numpy as np
from pycocotools import mask as coco_mask

from inference_study.study import BRIDGE
from pipeline.bridge_postprocessing import bridged_binary
from inference_round2.views import merged_view


FLOOR = 200
FEATURE_COUNT = 52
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
CENTER_VARIANTS = (
    (.55, False, 0),
    (.68, False, 0),
    (.80, False, 0),
    (.90, False, 0),
    (.70, True, 0),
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


def build_bank(image, baseline, centered, weight, use_extra=True):
    fields = image_fields(image)
    maps = baseline, centered, weight
    rles, areas, features, sources = [], [], [], []
    flags = {"baseline": [], "unrestricted": []}
    seen = set()
    branches = [(baseline, BASE_VARIANTS)]
    if use_extra:
        branches.append((merged_view(baseline, centered, weight), CENTER_VARIANTS))
        branches.append((np.where(weight >= .20, centered, 0), ((.64, False, 0), (.78, False, 0))))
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
    return Bank(rles, np.asarray(areas, dtype=int), np.asarray(features, dtype=np.float32).reshape(-1, FEATURE_COUNT),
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

