"""Compare center localization across the short and long detector runs."""

from collections import defaultdict

import cv2
import numpy as np
import torch

from inference_round3.audit import CACHE
from inference_round3.detector import detect, point
from inference_round3.detector_study import load_detectors
from inference_study.study import MODEL, TRAIN_IMAGES, load_coco, load_gray, save, validation_cohorts


def assess(points, proposals, distance=26):
    if not len(points):
        return 0
    error = np.linalg.norm(proposals[:, None, :2] - points[None, :, :], axis=2)
    used = set()
    for row in error:
        for index in np.argsort(row):
            if row[index] > distance:
                break
            if index not in used:
                used.add(index)
                break
    return len(used)


def main():
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = torch.load(MODEL, map_location="cpu", weights_only=False)
    names = validation_cohorts(checkpoint)["tune"]
    coco = load_coco()
    drawings = defaultdict(list)
    annotations = defaultdict(list)
    for img in coco["images"]:
        drawings[img["file_name"]].append(img["id"])
    for ann in coco["annotations"]:
        if 500 <= ann["area"] <= 3000:
            x, y, _, _ = point(ann)
            annotations[ann["image_id"]].append((y*8, x*8))
    models = {variant: load_detectors(device, variant) for variant in ("short", "wide", "ensemble")}
    totals = {variant: np.zeros((4, 3), dtype=int) for variant in models}
    for name in names:
        image = load_gray(TRAIN_IMAGES / name)
        targets = [np.asarray(annotations[drawing], dtype=np.float32).reshape(-1, 2)
                   for drawing in drawings[name]]
        for variant, model in models.items():
            candidates = detect(model, image, device)
            for row, count in zip(totals[variant], (8, 12, 20, 28)):
                row += [sum(assess(target, candidates[:count]) for target in targets),
                        count*len(targets), sum(len(t) for t in targets)]
    result = {}
    for variant, rows in totals.items():
        result[variant] = {str(k): dict(matches=int(a), precision=float(a/b), recall=float(a/c))
                           for k, (a,b,c) in zip((8,12,20,28), rows)}
    save(CACHE / "detector_audit.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
