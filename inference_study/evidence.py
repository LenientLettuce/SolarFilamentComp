"""Screen model instances with local H-alpha contrast and ridge geometry."""
import argparse
from itertools import product
from pathlib import Path

import cv2
import numpy as np

from inference_study.proposals import ridge_response
from inference_study.rescue import component_elongation, paired_scores
from inference_study.study import (
    BINS, BRIDGE, OUTPUT, TRAIN_IMAGES, ground_truth, load_coco, load_gray,
    metrics, read, save, unpack,
)
from pipeline.predict import component_means, probability_to_labels


def image_evidence(image):
    gray = image.astype(np.float32)
    dark = cv2.GaussianBlur(gray, (0, 0), 14) - gray
    rms = cv2.boxFilter(dark**2, -1, (97, 97))
    return dark / np.sqrt(rms + 1), ridge_response(image)


def component_evidence(labels, areas, evidence):
    y, x = np.nonzero(labels)
    ids = labels[y, x]

    def mean(values):
        return np.bincount(ids, weights=values, minlength=len(areas)+1)[1:] / areas

    return dict(contrast=mean(evidence[0][y, x]), ridge=mean(evidence[1][y, x]))


def instance_features(prob, image, threshold, evidence=None, feature=None):
    labels, areas = probability_to_labels(prob, threshold, 100, bridge=BRIDGE)
    features = {}
    if feature != "elongation":
        features.update(component_evidence(labels, areas, image_evidence(image) if evidence is None else evidence))
    if feature in (None, "elongation"):
        features["elongation"] = component_elongation(labels, areas)
    features["confidence"] = component_means(prob, labels, areas)
    return labels, areas, features


def keep_with_evidence(areas, features, config):
    test = features[config["feature"]] >= config["level"]
    large = (areas >= config["area"]) & ((areas >= config["screen_below"]) | test)
    small = (areas >= config["small_area"]) & (features["confidence"] >= config["confidence"]) & test
    return large | small


def grid():
    cutoffs = dict(contrast=(.60, .90, 1.2, 1.5, 1.8, 2.1),
                   ridge=(.10, .20, .35, .55, .80),
                   elongation=(1.4, 1.8, 2.2, 2.8, 3.5))
    return [dict(mode=mode, threshold=threshold, feature=feature, level=level,
                 area=475, small_area=small, confidence=confidence, screen_below=screen)
            for mode, threshold in product(("baseline", "ridge24"), (.65, .70, .75))
            for feature, levels in cutoffs.items() for level in levels
            for small, confidence in ((100, .92), (200, .91), (200, .95), (350, .89), (475, 1.))
            for screen in (475, 900, 1500)]


def run():
    configs = grid()
    names = read(OUTPUT / "manifest.json")["cohorts"]["tune"]
    truth = ground_truth(load_coco(), names)
    totals = np.zeros((len(configs), 4+len(BINS)+1))
    per_file = {}
    for i, name in enumerate(names, 1):
        folder = OUTPUT / "maps" / Path(name).stem
        image = load_gray(TRAIN_IMAGES / name)
        evidence = image_evidence(image)
        drawings = unpack(truth[name])
        values = np.zeros_like(totals)
        for mode in ("baseline", "ridge24"):
            prob = np.load(folder / f"{mode}.npy")
            for threshold in (.65, .70, .75):
                selected = [j for j, c in enumerate(configs) if (c["mode"], c["threshold"]) == (mode, threshold)]
                labels, areas, features = instance_features(prob, image, threshold, evidence)
                keep = np.asarray([keep_with_evidence(areas, features, configs[j]) for j in selected])
                values[selected] = paired_scores(labels, areas, keep, drawings)
        totals += values
        per_file[name] = values.tolist()
        if i % 5 == 0:
            print(f"tune evidence {i}/{len(names)}", flush=True)
    ranked = sorted(range(len(configs)), key=lambda j: metrics(totals[j])["pq"], reverse=True)
    summary = [dict(config=configs[j], **metrics(totals[j])) for j in ranked]
    print(len(per_file), summary[:4], flush=True)
    save(OUTPUT / "evidence_tune_summary.json", summary)
    save(OUTPUT / "evidence_tune_per_file.json", dict(configs=configs, files=per_file))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    cv2.setNumThreads(2)
    run()
