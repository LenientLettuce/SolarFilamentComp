"""Measure annotation disagreement and cross-fit foreground targets on fitting images."""

from pathlib import Path
import json

import cv2
import numpy as np
import pandas as pd
from pycocotools import mask as mask_utils

from pipeline.annotation_policy import apply_policy, rle
from pipeline.data import ANNOTATION_PATH, SPLIT_PATH, annotations_by_drawing, drawings_by_file


OUT = Path(__file__).resolve().parent
axis = np.arange(-3, 4)
DISK_3PX = (axis[:, None] ** 2 + axis ** 2 <= 9).astype(np.uint8)


def masks_for_file(drawing_ids, annotations, height, width):
    masks = []
    for drawing_id in drawing_ids:
        instances = [rle(a, height, width) for a in annotations.get(drawing_id, [])]
        mask = (mask_utils.decode(mask_utils.merge(instances)) if instances
                else np.zeros((height, width), dtype=np.uint8))
        masks.append(mask)
    return np.stack(masks)


def disagreement(masks):
    votes = masks.sum(axis=0)
    foreground = np.count_nonzero(votes)
    disputed = np.count_nonzero((votes > 0) & (votes < len(masks)))
    return foreground, disputed


def third_drawing_counts(masks):
    """Use only the two input masks to define the strata for the third drawing."""
    expanded = [cv2.dilate(mask, DISK_3PX).astype(bool) for mask in masks]
    counts = dict.fromkeys(
        (f"{region}_{measure}" for region in ("both", "near", "far", "neither")
         for measure in ("pixels", "positive")), 0)
    for held in range(3):
        a, b = [i for i in range(3) if i != held]
        first, second, target = masks[[a, b, held]].astype(bool)
        disputed = first ^ second
        close_to_other = (first & expanded[b]) | (second & expanded[a])
        regions = {
            "both": first & second,
            "near": disputed & close_to_other,
            "far": disputed & ~close_to_other,
            "neither": ~first & ~second,
        }
        for region, pixels in regions.items():
            counts[f"{region}_pixels"] += np.count_nonzero(pixels)
            counts[f"{region}_positive"] += np.count_nonzero(pixels & target)
    assert sum(counts[f"{region}_positive"] for region in regions) == masks.sum()
    return counts


def crossfit(disputed):
    """Compare fixed 0.5 targets to probabilities estimated on other images."""
    rng = np.random.default_rng(42)
    folds = np.array_split(rng.permutation(len(disputed)), 5)
    results = disputed.copy()
    results["fold"] = -1
    for fold, test in enumerate(folds):
        fit = disputed.drop(index=test)
        results.loc[test, "fold"] = fold
        fit_total = fit["near_pixels"].sum() + fit["far_pixels"].sum()
        fit_positive = fit["near_positive"].sum() + fit["far_positive"].sum()
        probability = fit_positive / fit_total
        total = disputed.loc[test, "near_pixels"] + disputed.loc[test, "far_pixels"]
        positive = disputed.loc[test, "near_positive"] + disputed.loc[test, "far_positive"]
        results.loc[test, "constant_fit_probability"] = probability
        results.loc[test, "constant_brier_sum"] = (
            positive * (1 - probability) ** 2 + (total - positive) * probability ** 2)
        for region in ("near", "far"):
            total = disputed.loc[test, f"{region}_pixels"]
            positive = disputed.loc[test, f"{region}_positive"]
            probability = fit[f"{region}_positive"].sum() / fit[f"{region}_pixels"].sum()
            results.loc[test, f"{region}_fit_probability"] = probability
            results.loc[test, f"{region}_brier_sum"] = (
                positive * (1 - probability) ** 2 + (total - positive) * probability ** 2)
    return results


def main():
    coco = json.loads(ANNOTATION_PATH.read_text(encoding="utf-8"))
    split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    original = annotations_by_drawing(coco)
    by_file = drawings_by_file(coco)
    dimensions = {str(d["id"]): (d["height"], d["width"]) for d in coco["images"]}
    files = sorted(name for name in split["train"] if len(by_file[name]) > 1)
    assert not set(files) & set(split["val"])
    transformed, _ = apply_policy(coco, files)
    current = annotations_by_drawing(transformed)

    policy_rows, third_rows = [], []
    for name in files:
        drawings = by_file[name]
        shape = dimensions[drawings[0]]
        before = masks_for_file(drawings, original, *shape)
        after = masks_for_file(drawings, current, *shape)
        before_union, before_disputed = disagreement(before)
        after_union, after_disputed = disagreement(after)
        policy_rows.append(dict(file=name, drawings=len(drawings), before_union=before_union,
                                before_disputed=before_disputed, after_union=after_union,
                                after_disputed=after_disputed))
        if len(drawings) == 3:
            third_rows.append(dict(file=name, **third_drawing_counts(before)))

    pd.DataFrame(policy_rows).to_csv(OUT / "policy_disagreement_by_image.csv", index=False)
    results = crossfit(pd.DataFrame(third_rows))
    results.to_csv(OUT / "third_drawing_by_image.csv", index=False)


if __name__ == "__main__":
    main()
