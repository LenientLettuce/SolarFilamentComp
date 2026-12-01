"""Context and contrast views from the original segmentation checkpoint."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from inference_round2.views import load_or_generate
from inference_round3.audit import CACHE
from inference_study.study import MODEL, validation_cohorts
from pipeline.models import load_checkpoint
from pipeline.predict import blend_window


def proposals(baseline, centered, weight):
    probability = np.maximum(baseline, np.where(weight > .20, centered, 0))
    seeds = []
    for cutoff in (.40, .72):
        _, _, stats, centers = cv2.connectedComponentsWithStats((probability >= cutoff).astype(np.uint8))
        for box, center in zip(stats[1:], centers[1:]):
            x, y, w, h, area = box
            if 220 <= area <= 9500:
                seeds.append((int(area), *center[::-1]))
    chosen = []
    for area, y, x in sorted(seeds, reverse=True):
        if any(abs(y-cy) < 58 and abs(x-cx) < 58 for cy, cx in chosen):
            continue
        chosen.append((round(y), round(x)))
        if len(chosen) == 42:
            break
    return chosen


@torch.inference_mode()
def context_view(model, image, device, centers, size, enhance):
    """Change the crop context or contrast and align three frozen-model passes."""
    device = torch.device(device)
    window = blend_window(size, size//2)
    h, w = image.shape
    coords = [(min(max(y-size//2, 0), h-size), min(max(x-size//2, 0), w-size)) for y, x in centers]
    coords = list(dict.fromkeys(coords))
    probs = np.zeros(image.shape, np.float32)
    weights = np.zeros_like(probs)
    if enhance:
        clahe = cv2.createCLAHE(clipLimit=2., tileGridSize=(16, 16)).apply(image)
        image = cv2.addWeighted(image, .60, clahe, .40, 0)
    for start in range(0, len(coords), 4):
        chunk = coords[start:start+4]
        patches = [image[y:y+size, x:x+size] for y, x in chunk]
        if size != 256:
            interpolation = cv2.INTER_AREA if size > 256 else cv2.INTER_LINEAR
            patches = [cv2.resize(patch, (256, 256), interpolation=interpolation) for patch in patches]
        batch = torch.from_numpy(np.stack(patches)).to(device, dtype=torch.float32).div_(255).unsqueeze(1)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            output = torch.sigmoid(model(batch).float())
            output += torch.sigmoid(model(batch.flip(-1)).float()).flip(-1)
            output += torch.sigmoid(model(batch.flip(-2)).float()).flip(-2)
            output /= 3
        for (y, x), prediction in zip(chunk, output[:, 0].cpu().numpy()):
            if size != 256:
                prediction = cv2.resize(prediction, (size, size), interpolation=cv2.INTER_LINEAR)
            probs[y:y+size, x:x+size] += window * prediction
            weights[y:y+size, x:x+size] += window
    np.divide(probs, weights, out=probs, where=weights > 0)
    probs[weights < .12] = 0
    return probs


def compute_views(model, image, device, baseline, centered, weight):
    coords = proposals(baseline, centered, weight)
    wide = context_view(model, image, device, coords, 352, False)
    contrast = context_view(model, image, device, coords, 256, True)
    return wide, contrast


def cache_views(name, model, device, cohort, inputs):
    folder = CACHE / cohort / Path(name).stem
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "context.npz"
    if not path.exists():
        image, baseline, centered, weight = inputs
        wide, contrast = compute_views(model, image, device, baseline, centered, weight)
        tmp = folder / "context.tmp.npz"
        np.savez_compressed(tmp, wide=wide.astype(np.float16), contrast=contrast.astype(np.float16))
        tmp.replace(path)
    with np.load(path) as data:
        return tuple(data[k].astype(np.float32) for k in ("wide", "contrast"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, checkpoint = load_checkpoint(MODEL, device)
    names = validation_cohorts(checkpoint)["tune"]
    for index, name in enumerate(names, 1):
        inputs = load_or_generate(name, model, device, "tune")[:4]
        cache_views(name, model, device, "tune", inputs)
        print(f"context views {index}/{len(names)}", flush=True)


if __name__ == "__main__":
    main()
