"""Score one locked round-three configuration against the round-two reference."""

from collections import defaultdict

import cv2
import numpy as np
import torch

from inference_round2.evaluation import overlaps
from inference_round2.views import load_or_generate
from inference_round3.audit import BANDS, band_counts, describe
from inference_round3.candidates import build_mid_bank, eligible_mid
from inference_round3.detector_study import bank_for
from inference_round3.lock import DIR
from inference_round3.predict import load_preset, select_masks
from inference_round3.views import cache_views
from inference_study.study import MODEL, ground_truth, load_coco, read, save, validation_cohorts
from pipeline.evaluate import score_drawing
from pipeline.models import load_checkpoint


def values(x):
    tp, fp, fn, quality = np.moveaxis(x, -1, 0)
    return np.stack((quality / np.maximum(tp+.5*(fp+fn), 1),
                     tp / np.maximum(tp+fn, 1), tp / np.maximum(tp+fp, 1)), axis=-1)


def intervals(rows):
    dates = defaultdict(lambda: np.zeros((2, 5, 4)))
    for name, row in rows.items():
        dates[name[:8]] += row
    data = np.asarray(list(dates.values()))
    rng = np.random.default_rng(202611093)
    indices = rng.integers(len(data), size=(20000, len(data)))
    sample = data[indices].sum(axis=1)
    grouped = (sample.sum(axis=2), sample[:, :, 0], sample[:, :, 1:4].sum(axis=2), sample[:, :, 4])
    result = {}
    for name, group in zip(("overall", "under_500", "500_3000", "over_3000"), grouped):
        stats = values(group)
        bounds = np.quantile(stats[:, 1] - stats[:, 0], [.025, .975], axis=0)
        result[name] = dict(zip(("pq", "recall", "precision"), bounds.T.tolist()))
    return result


def main():
    output = DIR / "confirmation.json"
    if output.exists():
        raise FileExistsError("The locked preset has already been scored")
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    state = load_preset(device)
    preset, _, _, models = state
    model, checkpoint = load_checkpoint(MODEL, device)
    names = validation_cohorts(checkpoint)["confirmation"]
    if names != preset["confirmation"]:
        raise ValueError("Confirmation cohort differs from the lock")
    truth = ground_truth(load_coco(), names)
    prior = read(DIR.parent / "inference_round2/confirmation_per_frame.json")
    rows = {}
    outside = 0
    predicted_mid = np.zeros((2, 2), dtype=int)
    variant = preset["selection"]["variant"]
    for index, name in enumerate(names, 1):
        if variant is None:
            inputs = load_or_generate(name, model, device, "confirmation")[:4]
            context = cache_views(name, model, device, "confirmation", inputs)
            candidates = build_mid_bank(*inputs, *context)
        else:
            candidates = bank_for(name, model, models["proposal"], device, "confirmation", variant)
        baseline, keep = select_masks(candidates, *state)
        bank = candidates.bank
        guard = ~eligible_mid(bank.areas)
        np.testing.assert_array_equal(baseline[guard], keep[guard])
        outside += keep[guard].sum()
        iou, sizes, areas = overlaps(bank, truth[name])
        results = np.stack([band_counts(iou[k], bank.areas[k], areas, sizes) for k in (baseline, keep)])
        for row, k in zip(predicted_mid, (baseline, keep)):
            mid = k & ~guard
            hit = iou[mid] > .5
            matches = sum(part.any(axis=1).sum() for part in np.split(hit, sizes.cumsum()[:-1], axis=1))
            row += [matches, int(mid.sum())*len(sizes)]
        np.testing.assert_allclose(results[0].sum(axis=0), prior[name]["candidate"][:4], rtol=1e-7, atol=1e-7)
        if index in (1, len(names)):
            predictions = [bank.rles[i] for i in np.flatnonzero(keep)]
            expected = [score_drawing(drawing, predictions) for drawing in truth[name]]
            check = [sum(r[field] for r in expected) for field in ("tp", "fp", "fn")]
            check.append(sum(sum(r["ious"]) for r in expected))
            np.testing.assert_allclose(results[1].sum(axis=0), check, rtol=1e-7, atol=1e-7)
        rows[name] = results
        if index in (1, len(names)) or index % 5 == 0:
            print(f"round-three confirmation {index}/{len(names)}", flush=True)
    reference, candidate = [describe(result) for result in sum(rows.values())]
    goals = dict(pq_at_least_040=candidate["overall"]["pq"] >= .400,
                 mid_recall_improved=candidate["500_3000"]["recall"] > reference["500_3000"]["recall"],
                 mid_precision_improved=candidate["500_3000"]["precision"] > reference["500_3000"]["precision"],
                 outer_pq_within_one_point=all(candidate[k]["pq"] >= reference[k]["pq"]-.01
                                               for k in ("under_500", "over_3000")))
    precision_by_prediction = {name: dict(matched=int(row[0]), total=int(row[1]), precision=float(row[0]/max(row[1], 1)))
                               for name, row in zip(("round2", "round3"), predicted_mid)}
    result = dict(round2=reference, round3=candidate, goal_checks=goals, frames=len(names), bands=BANDS,
                  mid_precision_by_predicted_size=precision_by_prediction,
                  outside_masks_preserved=int(outside), paired_day_95=intervals(rows),
                  selection=preset["selection"])
    save(DIR / "confirmation_per_frame.json", {name: arr.tolist() for name, arr in rows.items()})
    save(output, result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
