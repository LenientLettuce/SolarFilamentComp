"""Cross-fit the round-two verifier on the extended candidate bank."""

import numpy as np

from inference_round2.evaluation import load_cohort
from inference_round2.tune import split_folds
from inference_round2.verifier import fit, inputs, predict_score
from inference_round3.audit import CACHE


def old_scores(frames, variant):
    path = CACHE / f"anchor_oof_{variant}.npz"
    if path.exists():
        with np.load(path) as data:
            return [data[f"r{i}"] for i in range(len(frames))]
    old = load_cohort("tune")
    output = [None] * len(frames)
    for idx, days in enumerate(split_folds(old), 1):
        train = [f for f in old if f.name[:8] not in days]
        x, y, pairs = inputs(train, native_only=True, rank=True)
        model = fit(x, y, 1109+idx, "pairwise", pairs)
        for i, frame in enumerate(frames):
            if frame.name[:8] in days:
                output[i] = extend_old_score(model, frame.features)
    np.savez_compressed(path, **{f"r{i}": q for i, q in enumerate(output)})
    return output


def extend_old_score(model, features):
    # Round two was fitted on native proposals. Use its native evidence on each alternative.
    x = features[:, :52].copy()
    x[:, 15] = 0
    return predict_score(model, x)


def blend_scores(new, old, weight):
    output = new.copy()
    output[:, 0] = (1-weight) * new[:, 0] + weight * old
    return output
