"""Pixel metrics with explicit empty-mask and zero-denominator conventions."""
from __future__ import annotations

import numpy as np


def metrics_from_counts(tp, fp, fn, tn):
    """Empty prediction/target overlap is 1; undefined precision/recall/FPR is 0.

    FPR = FP / (FP + TN), using background pixels across the entire image.
    This differs from the false discovery rate, FP / (TP + FP).
    """
    tp, fp, fn, tn = (int(x) for x in (tp, fp, fn, tn))
    return dict(
        dice=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 1.0,
        iou=tp / (tp + fp + fn) if tp + fp + fn else 1.0,
        precision=tp / (tp + fp) if tp + fp else 0.0,
        recall=tp / (tp + fn) if tp + fn else 0.0,
        false_positive_rate=fp / (fp + tn) if fp + tn else 0.0,
        tp=tp, fp=fp, fn=fn, tn=tn,
    )


def pixel_metrics(prediction, target):
    prediction, target = np.asarray(prediction, dtype=bool), np.asarray(target, dtype=bool)
    if prediction.shape != target.shape:
        raise ValueError("prediction and target must have the same shape")
    tp = np.count_nonzero(prediction & target)
    fp = np.count_nonzero(prediction & ~target)
    fn = np.count_nonzero(~prediction & target)
    tn = prediction.size - tp - fp - fn
    return metrics_from_counts(tp, fp, fn, tn)
