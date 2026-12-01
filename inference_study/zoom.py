"""Small-instance rescue with ridge proposals viewed at higher magnification."""
import argparse
import itertools
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from inference_study.proposals import ridge_crops
from inference_study.rescue import score_rescue
from inference_study.study import (
    BINS, MODEL, OUTPUT, TRAIN_IMAGES, ground_truth, load_coco, load_gray,
    metrics, read, save, unpack,
)
from pipeline.models import load_checkpoint
from pipeline.predict import blend_window

NATIVE_TILE = 160
BUDGET = 48


@torch.inference_mode()
def zoom_probability(model, image, device):
    coords = ridge_crops(image, tile=NATIVE_TILE, margin=NATIVE_TILE//4, budget=BUDGET)
    total = np.zeros(image.shape, np.float32)
    weight = np.zeros_like(total)
    window = blend_window(NATIVE_TILE, NATIVE_TILE//2)
    for start in range(0, len(coords), 4):
        chunk = coords[start:start+4]
        enlarged = [cv2.resize(image[y:y+NATIVE_TILE, x:x+NATIVE_TILE], (256, 256), interpolation=cv2.INTER_LINEAR)
                    for y, x in chunk]
        batch = torch.from_numpy(np.stack(enlarged)).to(device=device, dtype=torch.float32).div_(255).unsqueeze(1)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            probs = torch.sigmoid(model(batch).float())
            probs += torch.sigmoid(model(batch.flip(-1)).float()).flip(-1)
            probs += torch.sigmoid(model(batch.flip(-2)).float()).flip(-2)
            probs /= 3
        for (y, x), prob in zip(chunk, probs[:, 0].cpu().numpy()):
            crop = np.s_[y:y+NATIVE_TILE, x:x+NATIVE_TILE]
            total[crop] += window * cv2.resize(prob, (NATIVE_TILE, NATIVE_TILE), interpolation=cv2.INTER_AREA)
            weight[crop] += window
    return np.divide(total, weight, out=total, where=weight > 0), coords


def run(consensus=False):
    mode = "zoom_consensus" if consensus else "zoom"
    configs = [dict(mode=mode, base_area=base, threshold=threshold, radius=radius,
                    confidence=confidence, area=area, max_area=800, tile=NATIVE_TILE,
                    native_confidence=native)
               for base, threshold, radius, confidence, area, native in itertools.product(
                   (350, 475), (.65, .75), (32, 56), (.86, .91, .95, .98), (125, 200, 350),
                   (.40, .60, .75) if consensus else (0.,))]
    names = read(OUTPUT / "manifest.json")["cohorts"]["tune"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_checkpoint(MODEL, device)
    truth = ground_truth(load_coco(), names)
    totals = np.zeros((len(configs), 4+len(BINS)+1))
    per_file = {}
    for i, name in enumerate(names, 1):
        folder = OUTPUT / "maps" / Path(name).stem
        folder.mkdir(parents=True, exist_ok=True)
        marker = folder / "zoom.json"
        array = folder / "zoom.npy"
        if not marker.is_file():
            start = perf_counter()
            prob, coords = zoom_probability(model, load_gray(TRAIN_IMAGES / name), device)
            np.save(array, prob)
            save(marker, dict(coords=coords, crops=len(coords), seconds=perf_counter()-start))
        scores = score_rescue(np.load(folder / "baseline.npy"), np.load(array),
                              read(marker)["coords"], configs, unpack(truth[name]))
        totals += scores
        per_file[name] = scores.tolist()
        if i % 5 == 0:
            print(f"tune zoom {i}/{len(names)}", flush=True)
    ranked = sorted(range(len(configs)), key=lambda i: metrics(totals[i])["pq"], reverse=True)
    summary = [dict(config=configs[i], **metrics(totals[i])) for i in ranked]
    print(summary[:3], flush=True)
    save(OUTPUT / f"{mode}_tune_summary.json", summary)
    save(OUTPUT / f"{mode}_tune_per_file.json", dict(configs=configs, files=per_file))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=("tune",))
    parser.add_argument("--consensus", action="store_true")
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    args = parser.parse_args()
    run(args.consensus)
