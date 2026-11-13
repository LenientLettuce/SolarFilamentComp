"""Split checks, training examples, and evaluation counts for proposals."""

from dataclasses import dataclass
from hashlib import sha256

import numpy as np
from pycocotools import mask as coco

from pipeline.data import TRAIN_IMAGES
from pipeline.evaluate import overlap_ious


@dataclass
class Frame:
    name: str
    areas: np.ndarray
    features: np.ndarray
    original: int
    containment: np.ndarray
    sources: np.ndarray
    iou: np.ndarray
    drawing_sizes: np.ndarray
    truth_areas: np.ndarray


def verify_split(checkpoint, cohorts):
    manifest = {}
    hashes = {}
    for name, names in {"checkpoint_train": checkpoint["split"]["train"], **cohorts}.items():
        digests = {sha256((TRAIN_IMAGES / image).read_bytes()).hexdigest() for image in names}
        for other, previous in hashes.items():
            if previous & digests:
                raise ValueError(f"Image content overlaps between {name} and {other}")
        hashes[name] = digests
        manifest[name] = dict(frames=len(names), dates=len({image[:8] for image in names}))
    return manifest


def overlaps(bank, drawings, *, include_empty=False):
    used = drawings if include_empty else [drawing for drawing in drawings if drawing]
    sizes = np.asarray([len(drawing) for drawing in used], dtype=int)
    masks = [rle for drawing in used for rle in drawing]
    # pycocotools.area has a uint8 counter, so keep its batches below 256.
    areas = np.asarray([int(coco.area(rle)) for rle in masks], dtype=int)
    if not bank.rles or not masks:
        return np.zeros((len(bank.rles), len(masks)), np.float32), sizes, areas
    iou = coco.iou(bank.rles, masks, [0] * len(masks))
    inter = np.rint(iou * (bank.areas[:, None] + areas[None, :]) / (1 + iou))
    return overlap_ious(inter, bank.areas, areas), sizes, areas


BANDS = (500, 1000, 2000, 3001)


def band_counts(iou, predicted, truth, drawings):
    result = np.zeros((len(BANDS) + 1, 4))
    truth_bands = np.searchsorted(BANDS, truth, side="right")
    pred_bands = np.searchsorted(BANDS, predicted, side="right")
    hit = iou > .5
    for band, row in enumerate(result):
        relevant = truth_bands == band
        row[0] = hit[:, relevant].sum()
        row[2] = (~hit.any(axis=0) & relevant).sum()
        row[3] = iou[:, relevant][hit[:, relevant]].sum(dtype=np.float64)
    for drawing in np.split(hit, np.cumsum(drawings)[:-1], axis=1):
        if drawing.shape[1]:
            result[:, 1] += np.bincount(pred_bands[~drawing.any(axis=1)], minlength=len(result))
    return result


def describe(rows):
    result = {}
    for name, values in zip(("under_500", "500_999", "1000_1999", "2000_3000", "over_3000",
                             "500_3000", "overall"),
                            [*rows, rows[1:4].sum(axis=0), rows.sum(axis=0)]):
        tp, fp, fn, quality = map(float, values)
        denominator = tp + .5 * (fp + fn)
        result[name] = dict(pq=quality / max(denominator, 1), tp=int(tp), fp=int(fp), fn=int(fn),
                            recall=tp / max(tp+fn, 1), precision=tp / max(tp+fp, 1), sq=quality/max(tp, 1))
    return result


def areas_of(rles):
    return np.array([int(coco.area(rle)) for rle in rles], dtype=int)
