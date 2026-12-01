"""Evaluate the frozen preset on confirmation frames and report paired intervals."""

from collections import defaultdict
from datetime import date
from time import perf_counter

import cv2
import numpy as np
import torch

from inference_round2.candidates import build_bank, pairwise_containment
from inference_round2.evaluation import DIR, Frame, counts, overlaps, summarize
from inference_round2.predict import PRESET, choose_masks, load_locked
from inference_round2.views import load_or_generate
from inference_round2.prior import PRESET as PRIOR_PRESET, reference_counts
from inference_study.ranked_inference import locked_ranker, rank
from inference_study.study import BINS, MODEL, OUTPUT, ground_truth, load_coco, read, save, validation_cohorts
from pipeline.evaluate import score_drawing
from pipeline.models import load_checkpoint


def intervals(files, reference, block_days=1):
    grouped = defaultdict(lambda: np.zeros((2, 9)))
    for name, rows in files.items():
        day = date(int(name[:4]), int(name[4:6]), int(name[6:8])).toordinal()
        grouped[day // block_days] += np.asarray([rows[reference], rows["candidate"]])
    groups = np.asarray(list(grouped.values()))
    rng = np.random.default_rng(20261109)
    samples = groups[rng.integers(len(groups), size=(20000, len(groups)))].sum(axis=1)
    denominator = samples[:, :, 0] + .5 * (samples[:, :, 1] + samples[:, :, 2])
    pq = samples[:, :, 3] / np.maximum(denominator, 1)
    delta = np.column_stack((pq[:, 1] - pq[:, 0],
                             samples[:, 1, 1] - samples[:, 0, 1],
                             samples[:, 1, 2] - samples[:, 0, 2],
                             samples[:, 1, 5] - samples[:, 0, 5],
                             (samples[:, 1, 4:7] - samples[:, 0, 4:7]).sum(axis=1)))
    return dict(groups=len(groups), **dict(zip(
        ("pq", "fp", "fn", "matches_200_399", "matches_under_800"),
        np.quantile(delta, [.025, .975], axis=0).T.tolist())))


def check_against_organizer(frame, keep, truth, result):
    masks = [frame.bank.rles[i] for i in np.flatnonzero(keep)]
    rows = [score_drawing(drawing, masks) for drawing in truth]
    expected = [sum(row[key] for row in rows) for key in ("tp", "fp", "fn")]
    expected.append(sum(sum(row["ious"]) for row in rows))
    np.testing.assert_allclose(result[:4], expected, rtol=1e-7)


def main():
    output = DIR / "confirmation.json"
    if output.exists():
        raise FileExistsError("Confirmation was already scored")
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    preset, verifiers = load_locked(PRESET, MODEL)
    model, checkpoint = load_checkpoint(MODEL, device)
    names = validation_cohorts(checkpoint)["confirmation"]
    truth = ground_truth(load_coco(), names)
    prior_preset = read(PRIOR_PRESET)
    prior_ranker = locked_ranker(prior_preset)
    prior_cache = OUTPUT / "ranked_rescue_confirmation_per_file.json"
    previous = read(prior_cache) if prior_cache.exists() else None
    if previous is not None and set(names) != set(previous):
        raise ValueError("The first-round comparison uses a different cohort")
    frames, emitted, matched_emitted, timing, files = [], [], [], [], {}
    for index, name in enumerate(names, 1):
        start = perf_counter()
        image, baseline, centered, weight, base_meta, view_meta = load_or_generate(name, model, device, "confirmation")
        selection = preset["selection"]
        bank = build_bank(image, baseline, centered, weight, use_extra=selection["scope"] == "full")
        containment = pairwise_containment(bank)
        keep = choose_masks(bank, containment, verifiers, selection)
        timing.append(dict(seconds=perf_counter()-start, baseline_seconds=base_meta["seconds"],
                           baseline_crops=len(base_meta["coords"]), extra_crops=view_meta["crops"]))
        iou, drawing_sizes, truth_areas = overlaps(bank, truth[name])
        frame = Frame(name, bank, containment, iou, drawing_sizes, truth_areas)
        baseline_count = counts(frame, bank.baseline)
        old_count = reference_counts(baseline, rank(image, prior_ranker), prior_preset["config"], truth[name])
        if previous is not None:
            np.testing.assert_allclose(baseline_count, previous[name]["baseline"], rtol=1e-7, atol=1e-7)
            np.testing.assert_allclose(old_count, previous[name]["same_gate_no_extra_views"], rtol=1e-7, atol=1e-7)
        candidate_count = counts(frame, keep)
        if index in (1, len(names)):
            check_against_organizer(frame, keep, truth[name], candidate_count)
        files[name] = dict(baseline=baseline_count.tolist(), cutoff_only=counts(frame, bank.unrestricted).tolist(),
                           candidate=candidate_count.tolist(),
                           first_round=old_count.tolist())
        frames.append(frame)
        emitted.extend(bank.areas[keep].tolist())
        matched_emitted.extend(bank.areas[keep & (iou > .5).any(axis=1)].tolist())
        if index == 1 or index % 5 == 0 or index == len(names):
            print(f"confirmation {index}/{len(names)}", flush=True)
    result = {key: summarize(frames, [row[key] for row in files.values()])
              for key in ("baseline", "cutoff_only", "candidate", "first_round")}
    result.update(
        selection=preset["selection"],
        frames=len(frames),
        size_bin_edges=list(BINS),
        paired_day_95={ref: intervals(files, ref) for ref in ("baseline", "first_round")},
        paired_27_day_95={ref: intervals(files, ref, block_days=27) for ref in ("baseline", "first_round")},
        predicted_masks=len(emitted),
        minimum_emitted_area=min(emitted, default=None),
        minimum_matched_prediction_area=min(matched_emitted, default=None),
        matched_predictions_under_400=sum(area < 400 for area in matched_emitted),
        emitted_by_size=np.bincount(np.searchsorted(BINS, emitted, side="right"), minlength=len(BINS)+1).tolist(),
        mean_timing={key: float(np.mean([row[key] for row in timing])) for key in timing[0]},
    )
    save(DIR / "confirmation_per_frame.json", files)
    save(output, result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
