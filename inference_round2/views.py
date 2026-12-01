"""Frozen-checkpoint views used by the second inference study."""

from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from inference_study.proposals import ridge_crops
from inference_study.study import MODEL, inference, load_gray, save, validation_cohorts
from pipeline.data import PROJECT_ROOT, TRAIN_IMAGES
from pipeline.models import load_checkpoint
from pipeline.predict import blend_window

CACHE = PROJECT_ROOT / "runs/inference_round2"
OLD_MAPS = PROJECT_ROOT / "runs/ridge_proposals/maps"
TILE = 256


def centered_crops(image, baseline, base_coords):
    """Revisit weak and small responses, plus image ridges without centered coverage."""
    _, _, stats, centers = cv2.connectedComponentsWithStats((baseline >= .38).astype("uint8"))
    h, w = image.shape
    coords = []
    for idx in np.flatnonzero((stats[1:, 4] >= 110) & (stats[1:, 4] <= 3200)) + 1:
        x, y = centers[idx]
        left = min(max(round(x) - TILE//2, 0), w - TILE)
        top = min(max(round(y) - TILE//2, 0), h - TILE)
        coords.append((top, left))
    coords = list(dict.fromkeys(coords))
    coords += ridge_crops(image, [tuple(coord) for coord in base_coords] + coords, budget=16)
    return list(dict.fromkeys(coords))


@torch.inference_mode()
def centered_view(model, image, device, coords):
    """Average a centered native crop and its two quarter-turn views."""
    device = torch.device(device)
    total = np.zeros(image.shape, np.float32)
    weights = np.zeros_like(total)
    window = blend_window(TILE, TILE//2)
    window[:24] = window[-24:] = 0
    window[:, :24] = window[:, -24:] = 0
    for i in range(0, len(coords), 4):
        chunk = coords[i:i+4]
        patches = np.stack([image[y:y+TILE, x:x+TILE] for y, x in chunk])
        batch = torch.from_numpy(patches).to(device=device, dtype=torch.float32).div_(255).unsqueeze(1)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            probs = torch.sigmoid(model(batch).float())
            for turns in (1, 3):
                logits = model(batch.rot90(turns, (-2, -1)))
                probs += torch.sigmoid(logits.float()).rot90(-turns, (-2, -1))
        for (y, x), p in zip(chunk, (probs[:, 0] / 3).cpu().numpy()):
            crop = np.s_[y:y+TILE, x:x+TILE]
            total[crop] += p * window
            weights[crop] += window
    np.divide(total, weights, out=total, where=weights > 0)
    return total, weights


def quantize_view(centered, weight):
    return tuple(array.astype(np.float16).astype(np.float32) for array in (centered, weight))


def merged_view(baseline, centered, weight):
    # Downweight the edge of each newly processed crop.
    mix = np.minimum(weight, 1) * .65
    mix = np.where((baseline == 0) & (weight > 0), 1., mix)
    return (baseline + mix * (centered - baseline)).astype(np.float32)


def load_or_generate(name, model, device, cohort):
    from inference_study.study import read

    image = load_gray(TRAIN_IMAGES / name)
    folder = CACHE / cohort / Path(name).stem
    folder.mkdir(parents=True, exist_ok=True)
    old = OLD_MAPS / Path(name).stem
    start = perf_counter()
    if (folder / "baseline.json").is_file():
        baseline = np.load(folder / "baseline.npy")
        meta = read(folder / "baseline.json")
    elif cohort == "tune" and (old / "baseline.json").is_file():
        baseline = np.load(old / "baseline.npy")
        meta = read(old / "baseline.json")
    else:
        baseline, coords, seconds = inference(model, image, device, "baseline")
        np.save(folder / "baseline.npy", baseline)
        meta = dict(coords=coords, seconds=seconds)
        save(folder / "baseline.json", meta)
    if (folder / "centered.json").is_file():
        centered = np.load(folder / "centered.npy").astype(np.float32)
        weight = np.load(folder / "weight.npy").astype(np.float32)
        view_meta = read(folder / "centered.json")
    else:
        coords = centered_crops(image, baseline, meta["coords"])
        centered, weight = centered_view(model, image, device, coords)
        np.save(folder / "centered.npy", centered.astype(np.float16))
        np.save(folder / "weight.npy", weight.astype(np.float16))
        centered, weight = quantize_view(centered, weight)
        view_meta = dict(crops=len(coords), seconds=perf_counter() - start)
        save(folder / "centered.json", view_meta)
    return image, baseline, centered, weight, meta, view_meta


if __name__ == "__main__":
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, checkpoint = load_checkpoint(MODEL, device)
    names = validation_cohorts(checkpoint)["tune"]
    for index, name in enumerate(names, 1):
        *_, view_meta = load_or_generate(name, model, device, "tune")
        print(f"{index}/{len(names)} {name} {view_meta}", flush=True)

