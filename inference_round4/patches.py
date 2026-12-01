"""Build local appearance examples for scoring frozen-checkpoint masks."""

import argparse
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as coco
import torch

from inference_round2.evaluation import overlaps, verify_split
from inference_round3.audit import CACHE as PREVIOUS_CACHE
from inference_round3.candidates import blend_supported
from inference_round3.detector_study import bank_for
from inference_round3.predict import load_preset
from inference_round4.data import CACHE
from inference_study.study import MODEL, TRAIN_IMAGES, ground_truth, load_coco, load_gray, read, save, validation_cohorts
from pipeline.models import load_checkpoint
from inference_round2.candidates import Bank, encode_region


SIDE = 48


def image_planes(image):
    intensity = image.astype(np.float32)
    background = cv2.GaussianBlur(intensity, (0, 0), 12)
    residual = background - intensity
    variation = np.sqrt(cv2.boxFilter(residual**2, -1, (69, 69)) + 4)
    contrast = np.clip(128 + 36*residual/variation, 0, 255).astype(np.uint8)
    return image, contrast


def crop_patch(planes, rle):
    x, y, w, h = map(int, coco.toBbox(rle))
    padx, pady = max(14, round(w*.42)), max(14, round(h*.42))
    height, width = planes[0].shape
    region = np.s_[max(0, y-pady):min(height, y+h+pady), max(0, x-padx):min(width, x+w+padx)]
    mask = coco.decode(rle)[region]
    channels = [cv2.resize(image[region], (SIDE, SIDE), interpolation=cv2.INTER_AREA) for image in planes]
    channels.append(cv2.resize(mask.astype(np.float32), (SIDE, SIDE), interpolation=cv2.INTER_AREA))
    channels[-1] = (channels[-1] * 255).astype(np.uint8)
    return np.stack(channels), (np.log1p(w), np.log1p(h), np.log1p(coco.area(rle)))


def target_scores(iou, drawing_sizes):
    if not len(drawing_sizes):
        return np.zeros((len(iou), 3), np.float32)
    best = np.stack([part.max(axis=1, initial=0)
                     for part in np.split(iou, drawing_sizes.cumsum()[:-1], axis=1)], axis=1)
    matched = best > .5
    return np.stack(((best*matched).mean(axis=1), matched.mean(axis=1), best.mean(axis=1)), axis=1).astype(np.float32)


def atomic_npz(path, **arrays):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


def write_examples(path, image, rles, iou, sizes, indexes):
    planes = image_planes(image)
    patches, geometry = zip(*(crop_patch(planes, rle) for rle in rles))
    atomic_npz(path, patches=np.stack(patches), geometry=np.asarray(geometry, np.float32),
               target=target_scores(iou, sizes), indexes=indexes)


def synthetic(drawings, rng):
    """Perturb contours as scoring examples, retaining the original image."""
    candidates = []
    for drawing in drawings:
        for rle in drawing:
            area = int(coco.area(rle))
            if not 400 <= area <= 4000:
                continue
            x, y, w, h = map(int, coco.toBbox(rle))
            ih, iw = rle["size"]
            px, py = max(x-22, 0), max(y-22, 0)
            roi = coco.decode(rle)[py:min(ih, y+h+22), px:min(iw, x+w+22)]
            candidates.append(rle)
            for i in range(4):
                width = int(rng.integers(1, 5))
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*width+1,)*2)
                mask = (cv2.erode if i in (0, 2) else cv2.dilate)(roi, kernel)
                if i > 1:
                    dy, dx = rng.integers(-18, 19, 2)
                    mask = cv2.warpAffine(mask, np.float32([[1, 0, dx], [0, 1, dy]]),
                                          (mask.shape[1], mask.shape[0]), flags=cv2.INTER_NEAREST)
                if 350 <= mask.sum() <= 4800:
                    candidates.append(encode_region(mask, px, py, (ih, iw)))
    return candidates


def frozen_candidates(name):
    path = PREVIOUS_CACHE / "source_views" / Path(name).stem / "context.npz"
    if not path.exists():
        return []
    candidates = []
    with np.load(path) as views:
        maps = [views[k].astype(np.float32) for k in ("wide", "contrast")]
    maps.append(blend_supported(*maps))
    for p in maps:
        for threshold in (.47, .64, .78):
            _, labels, stats, _ = cv2.connectedComponentsWithStats((p >= threshold).astype(np.uint8))
            for ident in np.flatnonzero((stats[1:,4] >= 400) & (stats[1:,4] <= 3500)) + 1:
                x, y, w, h, _ = map(int, stats[ident])
                candidates.append(encode_region(labels[y:y+h, x:x+w] == ident, x, y, p.shape))
    return candidates


def source_examples(checkpoint, cohorts, budget):
    audit = verify_split(checkpoint, cohorts)
    source = read(PREVIOUS_CACHE / "source" / "manifest.json")["files"]
    rng = np.random.default_rng(18492)
    training = set(checkpoint["split"]["train"])
    if not set(source) <= training:
        raise ValueError("Source frames fall outside the checkpoint training split")
    extra = rng.permutation(sorted(training - set(source)))[:max(0, budget-len(source))].tolist()
    names = source + extra
    truth = ground_truth(load_coco(), names)
    for i, name in enumerate(names, 1):
        path = CACHE / "patch_source" / (Path(name).stem + ".npz")
        if path.exists():
            continue
        gt = truth[name]
        rles = list({rle["counts"]:rle for rle in synthetic(gt, rng) + frozen_candidates(name)}.values())
        if not rles:
            continue
        areas = np.array([coco.area(rle) for rle in rles])
        bank = Bank(rles, areas, None, None, None, None)
        iou, sizes, _ = overlaps(bank, gt)
        write_examples(path, load_gray(TRAIN_IMAGES / name), rles, iou, sizes, np.arange(len(rles)))
        if i % 20 == 0 or i == len(names):
            print(f"source patches {i}/{len(names)}", flush=True)
    save(CACHE / "patch_source" / "manifest.json", dict(names=names, split_audit=audit))


def development_examples(model, device, cohorts):
    names = cohorts["tune"]
    truth = ground_truth(load_coco(), names)
    _, _, _, models = load_preset(device)
    for i, name in enumerate(names, 1):
        path = CACHE / "patch_tune" / (Path(name).stem + ".npz")
        if path.exists():
            continue
        mid = bank_for(name, model, models["proposal"], device, "tune", "wide")
        bank = mid.bank
        iou, sizes, _ = overlaps(bank, truth[name])
        use = np.flatnonzero((bank.areas >= 500) & (bank.areas <= 3000))
        if len(use):
            write_examples(path, load_gray(TRAIN_IMAGES / name), [bank.rles[j] for j in use], iou[use], sizes, use)
        if i % 5 == 0 or i == len(names):
            print(f"development patches {i}/{len(names)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=("source", "tune"))
    parser.add_argument("--source-budget", type=int, default=240)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, checkpoint = load_checkpoint(MODEL, device)
    cohorts = validation_cohorts(checkpoint)
    if args.part == "source":
        source_examples(checkpoint, cohorts, args.source_budget)
    else:
        development_examples(model, device, cohorts)


if __name__ == "__main__":
    main()
