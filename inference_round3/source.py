"""Prepare additional verifier fitting examples from the checkpoint's training split."""

from pathlib import Path

import cv2
import numpy as np
import torch

from inference_round2.evaluation import overlaps, verify_split
from inference_round2.views import centered_crops, centered_view, quantize_view
from inference_round3.audit import CACHE
from inference_round3.candidates import build_mid_bank
from inference_round3.evaluation import Frame
from inference_round3.views import cache_views
from inference_study.study import MODEL, TRAIN_IMAGES, ground_truth, inference, load_coco, load_gray, save, validation_cohorts
from pipeline.models import load_checkpoint


def source_frames():
    folder = CACHE / "source"
    return [Frame(path.stem + ".jpeg", **fields(path))
            for path in sorted(folder.glob("*.npz")) if not path.name.endswith(".tmp.npz")]


def fields(path):
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def main():
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, checkpoint = load_checkpoint(MODEL, device)
    cohorts = validation_cohorts(checkpoint)
    audit = verify_split(checkpoint, cohorts)
    # Uniform over training dates. A single observation from each selected date.
    rng = np.random.default_rng(202611093)
    shuffled = rng.permutation(sorted(checkpoint["split"]["train"]))
    candidates = list({name[:8]: name for name in shuffled}.values())
    names = [str(name) for name in candidates[:80]]
    folder = CACHE / "source"
    folder.mkdir(parents=True, exist_ok=True)
    save(folder / "manifest.json", dict(files=names, split_audit=audit))
    truth = ground_truth(load_coco(), names)
    for i, name in enumerate(names, 1):
        path = folder / (Path(name).stem + ".npz")
        if not path.exists():
            image = load_gray(TRAIN_IMAGES / name)
            native, coords, _ = inference(model, image, device, "baseline")
            centered, weights = quantize_view(*centered_view(model, image, device, centered_crops(image, native, coords)))
            inputs = image, native, centered, weights
            context = cache_views(name, model, device, "source_views", inputs)
            bank = build_mid_bank(*inputs, *context)
            iou, sizes, areas = overlaps(bank.bank, truth[name])
            temp = folder / (Path(name).stem + ".tmp.npz")
            np.savez_compressed(temp, areas=bank.bank.areas, features=bank.features, original=bank.original,
                                containment=bank.containment, sources=bank.sources, iou=iou,
                                drawing_sizes=sizes, truth_areas=areas)
            temp.replace(path)
        if i in (1, len(names)) or i % 5 == 0:
            print(f"source frames {i}/{len(names)}", flush=True)


if __name__ == "__main__":
    main()
