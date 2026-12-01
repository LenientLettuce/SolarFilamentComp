"""Cache mid-size hypothesis features and organizer overlaps on development data."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from inference_round2.evaluation import overlaps
from inference_round2.views import load_or_generate
from inference_round3.audit import CACHE
from inference_round3.candidates import build_mid_bank
from inference_round3.views import cache_views
from inference_study.study import MODEL, ground_truth, load_coco, validation_cohorts
from pipeline.models import load_checkpoint


@dataclass
class Frame:
    name: str
    areas: np.ndarray
    features: np.ndarray
    original: int
    containment: np.ndarray
    sources: np.ndarray
    iou: np.ndarray
    drawing_sizes: np.ndarray
    truth_areas: np.ndarray


def make_frame(name, model, device, cohort, drawings, use_probe=False):
    inputs = load_or_generate(name, model, device, cohort)[:4]
    context = cache_views(name, model, device, cohort, inputs)
    probe = None
    if use_probe:
        from inference_round3.embeddings import probe_cache
        probe = probe_cache(name, model, device, cohort, inputs)
    candidates = build_mid_bank(*inputs, *context, probe=probe)
    iou, sizes, truth = overlaps(candidates.bank, drawings)
    return Frame(name, candidates.bank.areas, candidates.features, candidates.original,
                 candidates.containment, candidates.sources, iou, sizes, truth)


def development(use_probe=False):
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, checkpoint = load_checkpoint(MODEL, device)
    names = validation_cohorts(checkpoint)["tune"]
    truth = ground_truth(load_coco(), names)
    frames = []
    for i, name in enumerate(names, 1):
        folder = CACHE / "tune" / Path(name).stem
        folder.mkdir(exist_ok=True, parents=True)
        stem = "mid_bank_probe_v1" if use_probe else "mid_bank_v1"
        path = folder / (stem + ".npz")
        if path.exists():
            with np.load(path) as data:
                frame = Frame(name, **{key: data[key] for key in data.files})
        else:
            frame = make_frame(name, model, device, "tune", truth[name], use_probe=use_probe)
            tmp = folder / (stem + ".tmp.npz")
            np.savez_compressed(tmp, **{k: v for k, v in vars(frame).items() if k != "name"})
            tmp.replace(path)
        frames.append(frame)
        if i in (1, len(names)) or i % 5 == 0:
            print(f"mid banks {i}/{len(names)}", flush=True)
    return frames


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", action="store_true")
    development(use_probe=parser.parse_args().probe)
