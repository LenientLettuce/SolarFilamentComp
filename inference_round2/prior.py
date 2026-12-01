"""Recompute the previous round's balanced reference on tuning data."""

from pathlib import Path

import numpy as np
import torch

from inference_round2.views import CACHE, load_or_generate
from inference_study.ranked_inference import combined_labels, locked_ranker, rank, rank_features
from inference_study.rescue import paired_scores
from inference_study.study import (
    MODEL, OUTPUT, ground_truth, load_coco, metrics, read, save, unpack, validation_cohorts,
)
from pipeline.models import load_checkpoint


PRESET = Path(__file__).resolve().parent.parent / "inference_study/balanced_preset.json"


def reference_counts(baseline, ranked, config, drawings):
    labels, keep = combined_labels(baseline, baseline, ranked, config)
    areas = np.bincount(labels.ravel(), minlength=len(keep)+1)[1:]
    return paired_scores(labels, areas, keep[None, :], unpack(drawings))[0]


def tune_baseline():
    path = CACHE / "old_rescue_tune.json"
    if path.exists():
        return read(path)
    preset = read(PRESET)
    ranker = locked_ranker(preset)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, checkpoint = load_checkpoint(MODEL, device)
    names = validation_cohorts(checkpoint)["tune"]
    truth = ground_truth(load_coco(), names)
    rows = []
    for name in names:
        image, baseline, *_ = load_or_generate(name, model, device, "tune")
        features = OUTPUT / "rank_features" / f"{Path(name).stem}.npz"
        if features.exists():
            with np.load(features) as data:
                ranked = rank_features(data["centers"], data["features"], ranker)
        else:
            ranked = rank(image, ranker)
        rows.append(reference_counts(baseline, ranked, preset["config"], truth[name]))
    result = metrics(np.sum(rows, axis=0))
    save(path, result)
    return result
