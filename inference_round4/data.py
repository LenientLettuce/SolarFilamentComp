"""Development data and round-three out-of-fold predictions."""

from pathlib import Path

import numpy as np

from inference_round3.advanced import augment, grouped_predictions
from inference_round3.detector_study import cohort_frames, mix_with_context, mode_for
from inference_round3.edits import Anchors
from inference_round3.guided import apply, support
from inference_round3.lock import PRESET
from inference_round3.tune import reference
from inference_study.study import read
from pipeline.data import PROJECT_ROOT


CACHE = PROJECT_ROOT / "runs/inference_round4"
DIR = Path(__file__).resolve().parent


def development():
    lock = read(PRESET)["selection"]
    frames = augment(cohort_frames(variant=lock["variant"]))
    base = reference(frames)
    q = grouped_predictions(frames, mode_for(lock["variant"]))
    q = mix_with_context(q, frames, lock["blend"]) if lock["blend"] else q
    detector = [support(frame.features) for frame in frames]
    previous = [
        apply(Anchors(f.areas, f.containment, f.sources, b), p[:, 0], d, lock["result"]["rule"])
        for f, b, p, d in zip(frames, base, q, detector, strict=True)
    ]
    return frames, q, detector, previous


def acceptable(row, reference, tolerance=.010):
    """Keep both outside bands within tolerance and improve both target rates."""
    return (row["under_500"]["pq"] >= reference["under_500"]["pq"] - tolerance
            and row["over_3000"]["pq"] >= reference["over_3000"]["pq"] - tolerance
            and row["500_3000"]["recall"] > reference["500_3000"]["recall"]
            and row["500_3000"]["precision"] > reference["500_3000"]["precision"])
