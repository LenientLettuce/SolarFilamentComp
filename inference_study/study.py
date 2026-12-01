"""Paired crop and PQ study. Run as python -m inference_study.study."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from pycocotools import mask as coco_mask
import torch

from inference_study.proposals import disk_crops, ridge_crops
from pipeline.bridge_postprocessing import bridged_binary
from pipeline.data import PROJECT_ROOT, TRAIN_IMAGES, load_coco, load_gray
from pipeline.evaluate import ground_truth, overlap_ious
from pipeline.models import load_checkpoint
from pipeline.predict import (
    _accumulate_tiles, binary_to_labels, blend_window, component_means,
    inference_tile_coords, keep_components, predict_probability,
)

MODEL = PROJECT_ROOT / "New_Best_Model/best_model.zip"
PROTOCOL = Path(__file__).with_name("protocol.json")
OUTPUT = PROJECT_ROOT / "runs/ridge_proposals"
BRIDGE = dict(enabled=True, low_threshold=.25, max_gap=24, seed_min_area=100,
              bridge_radius=2, path_box_margin=20)
BASELINE = dict(mode="baseline", threshold=.70, min_area=475, small_area=475, confidence=1.)
BINS = (200, 400, 800, 5000)
MODES = ("baseline", "ridge24", "ridge48", "ridge_only48", "dense")


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


@torch.inference_mode()
def stack_views(model, image, device, coords):
    pixels = torch.tensor(image, dtype=torch.float32).div_(255.)
    window = blend_window(256, 128)
    total = np.zeros(image.shape, np.float32)
    weight = np.zeros_like(total)
    _accumulate_tiles(model, pixels, coords, torch.device(device), window, total, weight, 4, True)
    return np.divide(total, weight, out=total, where=weight > 0)


def inference(model, image, device, mode):
    start = perf_counter()
    if mode == "baseline":
        prob, coords = predict_probability(model, image, device, adaptive={}, return_coords=True)
    else:
        if mode == "dense":
            coords = disk_crops(image)
        elif mode == "ridge_only48":
            coords = ridge_crops(image, budget=48)
        else:
            base = inference_tile_coords(image)
            coords = base + ridge_crops(image, base, budget=int(mode.removeprefix("ridge")))
        prob = stack_views(model, image, device, coords)
    return prob, coords, perf_counter() - start


def unpack(drawings):
    return [[np.flatnonzero(coco_mask.decode(rle).ravel()) for rle in drawing]
            for drawing in drawings if drawing]


def coverage(shape, coords, drawings, margin=0):
    covered = np.zeros(shape, dtype=bool)
    for y, x in coords:
        covered[y+margin:y+256-margin, x+margin:x+256-margin] = True
    totals = np.zeros((2, len(BINS)+1), dtype=np.int64)
    for drawing in drawings:
        for pixels in drawing:
            if not pixels.size:
                continue
            index = np.searchsorted(BINS, pixels.size, side="right")
            totals[0, index] += 1
            totals[1, index] += covered.ravel()[pixels].mean() >= .9
    return totals.tolist()


def evaluate(prob, drawings, threshold, rules):
    binary = bridged_binary(prob, threshold, BRIDGE)
    labels, areas = binary_to_labels(binary, min(rule["small_area"] for rule in rules))
    means = component_means(prob, labels, areas)
    keep = np.asarray([keep_components(areas, rule["min_area"],
                                       dict(min_area=rule["small_area"], mean_confidence=rule["confidence"]),
                                       means) for rule in rules], dtype=np.float64)
    totals = np.zeros((len(rules), 4 + len(BINS)+1), dtype=np.float64)
    flat = labels.ravel()
    for drawing in drawings:
        sizes = np.asarray([pixels.size for pixels in drawing])
        intersection = np.stack([np.bincount(flat[pixels], minlength=len(areas)+1)[1:]
                                 for pixels in drawing], axis=1)
        iou = overlap_ious(intersection, areas, sizes)
        hit = iou > .5
        matched = keep @ hit > 0
        totals[:, 0] += keep @ hit.sum(axis=1)
        totals[:, 1] += keep @ ~hit.any(axis=1)
        totals[:, 2] += (~matched).sum(axis=1)
        totals[:, 3] += keep @ (iou * hit).sum(axis=1, dtype=np.float64)
        totals[:, 4:] += matched @ np.eye(len(BINS)+1)[np.searchsorted(BINS, sizes, side="right")]
    return totals


def metrics(values):
    tp, fp, fn = map(int, values[:3])
    den = tp + .5*(fp+fn)
    return dict(pq=float(values[3]/max(den, 1)), sq=float(values[3]/max(tp, 1)),
                rq=tp/max(den, 1), recall=tp/max(tp+fn, 1), precision=tp/max(tp+fp, 1),
                tp=tp, fp=fp, fn=fn, matches_by_size=values[4:].astype(int).tolist())


def tuning_grid():
    return [dict(mode=mode, threshold=threshold, min_area=area, small_area=small, confidence=confidence)
            for mode in MODES for threshold in (.60, .65, .70, .75, .80)
            for area, small, confidence in ((475, 475, 1.), (350, 350, 1.), (250, 250, 1.),
                                             (475, 150, .90), (475, 150, .95), (475, 150, .98))]


def validation_cohorts(checkpoint):
    protocol = read(PROTOCOL)
    digest = sha256(MODEL.read_bytes()).hexdigest()
    if digest != protocol["checkpoint_sha256"]:
        raise ValueError("Checkpoint differs from the paired baseline checkpoint")
    split = checkpoint["split"]
    cohorts = protocol["cohorts"]
    tune_dates, holdout_dates, train_dates = (
        {name[:8] for name in names} for names in (cohorts["tune"], cohorts["confirmation"], split["train"]))
    if (tune_dates & holdout_dates or (tune_dates | holdout_dates) & train_dates
            or not set(cohorts["tune"] + cohorts["confirmation"]) <= set(split["val"])):
        raise ValueError("Validation cohorts overlap or fall outside the checkpoint validation split")
    return cohorts


def run():
    OUTPUT.mkdir(exist_ok=True, parents=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, checkpoint = load_checkpoint(MODEL, device)
    cohorts = validation_cohorts(checkpoint)
    manifest = read(PROTOCOL)
    manifest_path = OUTPUT / "manifest.json"
    if manifest_path.exists() and read(manifest_path) != manifest:
        raise ValueError("The cached experiment manifest differs from the frozen protocol")
    save(manifest_path, manifest)
    configs = tuning_grid()
    names = cohorts["tune"]
    truth = ground_truth(load_coco(), names)
    totals = np.zeros((len(configs), 4 + len(BINS)+1))
    requested = defaultdict(lambda: defaultdict(list))
    for idx, rule in enumerate(configs):
        requested[rule["mode"]][rule["threshold"]].append(idx)
    per_file = {}
    for i, name in enumerate(names, 1):
        drawings = unpack(truth[name])
        folder = OUTPUT / "maps" / Path(name).stem
        folder.mkdir(parents=True, exist_ok=True)
        data = {}
        image = load_gray(TRAIN_IMAGES / name)
        scores = np.zeros_like(totals)
        for mode, thresholds in requested.items():
            marker = folder / f"{mode}.json"
            array = folder / f"{mode}.npy"
            if marker.is_file() and array.is_file():
                data[mode] = read(marker)
                prob = np.load(array)
            else:
                prob, coords, seconds = inference(model, image, device, mode)
                data[mode] = dict(crops=len(coords), seconds=seconds, coords=coords)
                np.save(array, prob)
                save(marker, data[mode])
            coords = data[mode]["coords"]
            data[mode]["coverage"] = coverage(image.shape, coords, drawings)
            data[mode]["central_coverage"] = coverage(image.shape, coords, drawings, margin=32)
            for threshold, indices in thresholds.items():
                scores[indices] = evaluate(prob, drawings, threshold, [configs[idx] for idx in indices])
        totals += scores
        per_file[name] = dict(modes=data, scores=scores.tolist())
        if i == 1 or i % 5 == 0 or i == len(names):
            best = max(range(len(configs)), key=lambda idx: metrics(totals[idx])["pq"])
            print(f"tune {i}/{len(names)} | {configs[best]} PQ={metrics(totals[best])['pq']:.4f}", flush=True)
    ranked = sorted(range(len(configs)), key=lambda idx: metrics(totals[idx])["pq"], reverse=True)
    save(OUTPUT / "tune_summary.json", [dict(config=configs[idx], **metrics(totals[idx])) for idx in ranked])
    save(OUTPUT / "tune_per_file.json", dict(configs=configs, files=per_file))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=("tune",))
    parser.parse_args()
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    run()
