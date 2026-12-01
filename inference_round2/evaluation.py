"""Day-disjoint experiment data and organizer metrics for hypothesis banks."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as coco_mask
import torch

from inference_round2.candidates import Bank, build_bank, pairwise_containment
from inference_round2.views import CACHE, OLD_MAPS, load_or_generate
from inference_study.study import (
    BINS, MODEL, PROTOCOL, TRAIN_IMAGES, ground_truth, load_coco,
    metrics, read, save, validation_cohorts,
)
from pipeline.evaluate import overlap_ious
from pipeline.models import load_checkpoint

DIR = Path(__file__).resolve().parent


@dataclass
class Frame:
    name: str
    bank: Bank
    containment: np.ndarray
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
    old_manifest = OLD_MAPS.parent / "manifest.json"
    if old_manifest.exists() and read(old_manifest) != read(PROTOCOL):
        raise ValueError("Baseline map cache uses a different protocol")
    return manifest


def overlaps(bank, drawings):
    nonempty = [drawing for drawing in drawings if drawing]
    sizes = np.asarray([len(drawing) for drawing in nonempty], dtype=int)
    masks = [rle for drawing in nonempty for rle in drawing]
    # pycocotools.area has a uint8 counter, so keep its batches below 256.
    areas = np.asarray([int(coco_mask.area(rle)) for rle in masks], dtype=int)
    if not bank.rles or not masks:
        return np.zeros((len(bank.rles), len(masks)), np.float32), sizes, areas
    iou = coco_mask.iou(bank.rles, masks, [0] * len(masks))
    inter = np.rint(iou * (bank.areas[:, None] + areas[None, :]) / (1 + iou))
    return overlap_ious(inter, bank.areas, areas), sizes, areas


def load_frame(name, model, device, cohort, truth):
    folder = CACHE / cohort / Path(name).stem
    cache = folder / "bank_v1.npz"
    if cache.exists():
        with np.load(cache) as data:
            # Fit and score only need precomputed pair overlaps, never raw RLEs.
            bank = Bank([], data["areas"], data["features"], data["baseline"],
                        data["unrestricted"], data["native"])
            return Frame(name, bank, data["containment"], data["iou"], data["drawing_sizes"], data["truth_areas"])
    image, baseline, centered, weight, *_ = load_or_generate(name, model, device, cohort)
    bank = build_bank(image, baseline, centered, weight)
    containment = pairwise_containment(bank)
    iou, drawing_sizes, truth_areas = overlaps(bank, truth[name])
    tmp = folder / "bank_v1.tmp.npz"
    np.savez_compressed(tmp, areas=bank.areas, features=bank.features, baseline=bank.baseline,
                        unrestricted=bank.unrestricted, native=bank.native, containment=containment,
                        iou=iou, drawing_sizes=drawing_sizes, truth_areas=truth_areas)
    tmp.replace(cache)
    return Frame(name, bank, containment, iou, drawing_sizes, truth_areas)


def counts(frame, keep):
    hits = frame.iou[keep] > .5
    match = hits.any(axis=0)
    fp = sum((~draw.any(axis=1)).sum()
             for draw in np.split(hits, frame.drawing_sizes.cumsum()[:-1], axis=1)
             if draw.shape[1])
    return np.r_[hits.sum(), fp, (~match).sum(), frame.iou[keep][hits].sum(dtype=np.float64),
                 np.bincount(np.searchsorted(BINS, frame.truth_areas[match], side="right"),
                             minlength=len(BINS)+1)]


def summarize(frames, rows):
    sizes = np.concatenate([frame.truth_areas for frame in frames])
    truth_bins = np.bincount(np.searchsorted(BINS, sizes, side="right"), minlength=len(BINS)+1)
    result = metrics(np.sum(rows, axis=0))
    result["truth_by_size"] = truth_bins.tolist()
    result["recall_by_size"] = (np.asarray(result["matches_by_size"]) / np.maximum(1, truth_bins)).tolist()
    return result


def load_cohort(cohort):
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, checkpoint = load_checkpoint(MODEL, device)
    cohorts = validation_cohorts(checkpoint)
    if cohort == "tune":
        save(CACHE / "split_audit.json", verify_split(checkpoint, cohorts))
    names = cohorts[cohort]
    truth = ground_truth(load_coco(), names)
    frames = []
    for i, name in enumerate(names, 1):
        frames.append(load_frame(name, model, device, cohort, truth))
        if i == 1 or i % 5 == 0 or i == len(names):
            print(f"{cohort} banks {i}/{len(names)}", flush=True)
    return frames


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    frames = load_cohort("tune")
    for field in ("baseline", "unrestricted"):
        print(field, summarize(frames, [counts(frame, getattr(frame.bank, field)) for frame in frames]))
