"""Evaluate selectively accepting additional ridge-proposed instances."""
import argparse
import itertools
from pathlib import Path

import cv2
import numpy as np

from inference_study.study import (
    BASELINE, BINS, BRIDGE, OUTPUT, ground_truth, load_coco, metrics, read, save, unpack,
)
from pipeline.evaluate import overlap_ious
from pipeline.predict import component_means, probability_to_labels


def center_distances(labels, areas, coords, tile=256):
    if not coords:
        return np.full(len(areas), np.inf)
    ys, xs = np.nonzero(labels)
    ids = labels[ys, xs]
    count = len(areas) + 1
    cy = np.bincount(ids, weights=ys, minlength=count)[1:] / areas
    cx = np.bincount(ids, weights=xs, minlength=count)[1:] / areas
    centers = np.asarray(coords) + tile//2
    return np.hypot(cy[:, None]-centers[:, 0], cx[:, None]-centers[:, 1]).min(axis=1)


def novel_components(base, extra, count):
    """Reject candidates touching a baseline mask, including diagonal contacts."""
    buffered = cv2.dilate((base > 0).astype(np.uint8), np.ones((3, 3), np.uint8))
    overlap = np.bincount(extra[buffered > 0], minlength=count+1)
    return overlap[1:] == 0


def component_elongation(labels, areas):
    y, x = np.nonzero(labels)
    ids = labels[y, x]

    def mean(values):
        return np.bincount(ids, weights=values, minlength=len(areas)+1)[1:] / areas

    dx, dy = x-mean(x)[ids-1], y-mean(y)[ids-1]
    xx, yy, xy = mean(dx**2), mean(dy**2), mean(dx*dy)
    trace = (xx+yy)/2
    gap = np.hypot((xx-yy)/2, xy)
    return np.sqrt((trace+gap+1)/(np.maximum(trace-gap, 0)+1))


def paired_scores(labels, areas, keep, drawings):
    result = np.zeros((len(keep), 4+len(BINS)+1))
    flat = labels.ravel()
    keep = keep.astype(np.float64)
    for drawing in drawings:
        sizes = np.asarray([p.size for p in drawing])
        inter = np.stack([np.bincount(flat[p], minlength=len(areas)+1)[1:] for p in drawing], axis=1)
        iou = overlap_ious(inter, areas, sizes)
        hit = iou > .5
        matched = keep @ hit > 0
        result[:, 0] += keep @ hit.sum(axis=1)
        result[:, 1] += keep @ ~hit.any(axis=1)
        result[:, 2] += (~matched).sum(axis=1)
        result[:, 3] += keep @ (iou * hit).sum(axis=1, dtype=np.float64)
        result[:, 4:] += matched @ np.eye(len(BINS)+1)[np.searchsorted(BINS, sizes, side="right")]
    return result


def rescue_candidates(base, ridge, coords, base_area, threshold, tile=256, geometry=False):
    base_labels, base_areas = probability_to_labels(base, BASELINE["threshold"], base_area, bridge=BRIDGE)
    extra, areas = probability_to_labels(ridge, threshold, 125, bridge=BRIDGE)
    evidence = dict(valid=novel_components(base_labels, extra, len(areas)),
                    distance=center_distances(extra, areas, coords, tile),
                    confidence=component_means(ridge, extra, areas),
                    native_confidence=component_means(base, extra, areas))
    if geometry:
        evidence["base_elongation"] = component_elongation(base_labels, base_areas)
        evidence["elongation"] = component_elongation(extra, areas)
    combined = np.where((extra > 0) & (base_labels == 0), extra + len(base_areas), base_labels)
    return combined, base_areas, areas, evidence


def keep_rescue(areas, evidence, config):
    keep = (evidence["valid"] & (evidence["distance"] <= config["radius"]) &
            (evidence["confidence"] >= config["confidence"]) & (areas >= config["area"]) &
            (areas <= config.get("max_area", np.inf)) &
            (evidence["native_confidence"] >= config.get("native_confidence", 0.)))
    if "elongation" in config:
        keep &= evidence["elongation"] >= config["elongation"]
    return keep


def keep_baseline(areas, evidence, config):
    if "screen_below" not in config:
        return np.ones(len(areas), dtype=bool)
    return (areas >= config["screen_below"]) | (evidence["base_elongation"] >= config["base_elongation"])


def score_rescue(base, ridge, coords, configs, drawings):
    totals = np.zeros((len(configs), 4+len(BINS)+1))
    geometry = any("elongation" in c or "screen_below" in c for c in configs)
    for base_area, threshold in sorted({(c["base_area"], c["threshold"]) for c in configs}):
        combined, base_areas, areas, evidence = rescue_candidates(
            base, ridge, coords, base_area, threshold, configs[0].get("tile", 256), geometry)
        indices = [i for i, c in enumerate(configs) if (c["base_area"], c["threshold"]) == (base_area, threshold)]
        keep_extra = np.asarray([keep_rescue(areas, evidence, configs[i]) for i in indices])
        keep = np.column_stack(([keep_baseline(base_areas, evidence, configs[i]) for i in indices], keep_extra))
        totals[indices] = paired_scores(combined, np.r_[base_areas, areas], keep, drawings)
    return totals


def configs_for_tune():
    return [dict(mode="rescue24", base_area=base, threshold=threshold, radius=radius,
                 confidence=confidence, area=area)
            for base, threshold, radius, confidence, area in itertools.product(
                (350, 475), (.65, .75), (48, 80), (.86, .91, .95, .98), (125, 250, 400))]


def run(geometry=False):
    family = "rescue_geometry" if geometry else "rescue"
    if not geometry:
        configs = configs_for_tune()
    else:
        configs = [dict(mode="rescue24", base_area=475, threshold=.75, radius=radius,
                        confidence=confidence, area=area, elongation=elongation,
                        base_elongation=base_elongation, screen_below=screen_below)
                   for (base_elongation, screen_below), radius, confidence, area, elongation in itertools.product(
                       ((1., 475), (2., 750), (2.8, 900)), (48, 80), (.94, .96, .98),
                       (125, 200, 300), (1.5, 2.25, 3.))]
    names = read(OUTPUT / "manifest.json")["cohorts"]["tune"]
    truth = ground_truth(load_coco(), names)
    totals = np.zeros((len(configs), 4+len(BINS)+1))
    per_file = {}
    for i, name in enumerate(names, 1):
        folder = OUTPUT / "maps" / Path(name).stem
        base = np.load(folder / "baseline.npy")
        ridge = np.load(folder / "ridge24.npy")
        base_coords = {tuple(c) for c in read(folder / "baseline.json")["coords"]}
        new = [c for c in read(folder / "ridge24.json")["coords"] if tuple(c) not in base_coords]
        scores = score_rescue(base, ridge, new, configs, unpack(truth[name]))
        totals += scores
        per_file[name] = scores.tolist()
        if i % 5 == 0:
            print(f"tune {i}/{len(names)}", flush=True)
    ranked = sorted(range(len(configs)), key=lambda i: metrics(totals[i])["pq"], reverse=True)
    summary = [dict(config=configs[i], **metrics(totals[i])) for i in ranked]
    print(len(per_file), summary[:3], flush=True)
    save(OUTPUT / f"{family}_tune_summary.json", summary)
    save(OUTPUT / f"{family}_tune_per_file.json", dict(configs=configs, files=per_file))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=("tune",))
    parser.add_argument("--geometry", action="store_true")
    cv2.setNumThreads(2)
    args = parser.parse_args()
    run(args.geometry)
