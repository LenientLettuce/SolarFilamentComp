"""Audit which mid-size annotations the frozen model already proposes."""

import numpy as np

from inference_round2.evaluation import load_cohort
from inference_round2.predict import load_locked, PRESET
from inference_round2.tune import score_folds, split_folds
from inference_round2.verifier import select
from inference_study.study import MODEL, save
from pipeline.data import PROJECT_ROOT

CACHE = PROJECT_ROOT / "runs/inference_round3"
BANDS = (500, 1000, 2000, 3001)


def band_counts(iou, predicted, truth, drawings):
    result = np.zeros((len(BANDS) + 1, 4))
    truth_bands = np.searchsorted(BANDS, truth, side="right")
    pred_bands = np.searchsorted(BANDS, predicted, side="right")
    hit = iou > .5
    for band, row in enumerate(result):
        relevant = truth_bands == band
        row[0] = hit[:, relevant].sum()
        row[2] = (~hit.any(axis=0) & relevant).sum()
        row[3] = iou[:, relevant][hit[:, relevant]].sum(dtype=np.float64)
    for drawing in np.split(hit, np.cumsum(drawings)[:-1], axis=1):
        if drawing.shape[1]:
            result[:, 1] += np.bincount(pred_bands[~drawing.any(axis=1)], minlength=len(result))
    return result


def describe(rows):
    result = {}
    for name, values in zip(("under_500", "500_999", "1000_1999", "2000_3000", "over_3000",
                             "500_3000", "overall"),
                            [*rows, rows[1:4].sum(axis=0), rows.sum(axis=0)]):
        tp, fp, fn, quality = map(float, values)
        denominator = tp + .5 * (fp + fn)
        result[name] = dict(pq=quality / max(denominator, 1), tp=int(tp), fp=int(fp), fn=int(fn),
                            recall=tp / max(tp+fn, 1), precision=tp / max(tp+fp, 1), sq=quality/max(tp, 1))
    return result


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    frames = load_cohort("tune")
    preset, _ = load_locked(PRESET, MODEL)
    quality = score_folds(frames, split_folds(frames), "native")["pairwise"]
    totals = np.zeros((len(BANDS)+1, 4))
    misses = np.zeros((len(BANDS)+1, 4), dtype=int)
    for f, scores in zip(frames, quality):
        bank = f.bank
        keep = select(bank.areas, f.containment, scores, preset["selection"]["rule"], bank.native)
        totals += band_counts(f.iou[keep], bank.areas[keep], f.truth_areas, f.drawing_sizes)
        missed = f.iou[keep].max(axis=0, initial=0) <= .5
        bins = np.searchsorted(BANDS, f.truth_areas[missed], side="right")
        original = f.iou[bank.native].max(axis=0, initial=0)[missed]
        expanded = f.iou.max(axis=0, initial=0)[missed]
        reasons = np.select([original > .5, expanded > .5, expanded >= .25], [0, 1, 2], default=3)
        np.add.at(misses, (bins, reasons), 1)
    result = dict(round2=describe(totals), misses_by_band=misses.tolist(),
                  miss_columns=["native match", "centered match only", "best IoU at least 0.25", "best IoU below 0.25"])
    save(CACHE / "audit.json", result)
    print(result)


if __name__ == "__main__":
    main()
