"""Freeze a candidate from tuning scores and run paired held-out validation."""
import argparse
from collections import defaultdict
from time import perf_counter

import cv2
import numpy as np
import torch

from inference_study.predict import PRESET, evaluate_views, load_preset, probability_labels, rescue_labels
from inference_study import manual_heads, ranked_inference
from inference_study.rescue import paired_scores
from inference_study.study import (
    BASELINE, BINS, MODEL, OUTPUT, PROTOCOL, TRAIN_IMAGES, coverage, ground_truth,
    inference, load_coco, load_gray, metrics, read, save, unpack, validation_cohorts,
)
from pipeline.evaluate import encode, score_drawing
from pipeline.models import load_checkpoint


def freeze():
    if PRESET.exists():
        raise FileExistsError("The candidate has already been frozen")
    rows = read(OUTPUT / "tune_summary.json")
    baseline = next(row for row in rows if row["config"] == BASELINE)
    for family in ("rescue", "rescue_geometry", "evidence"):
        rows.extend(read(OUTPUT / f"{family}_tune_summary.json"))
    # Choose one variant before opening confirmation labels. Require both a
    # candidate-stage change and more matches under 800 native pixels.
    eligible = [row for row in rows if row["config"]["mode"] != "baseline"
                and sum(row["matches_by_size"][:3]) > sum(baseline["matches_by_size"][:3])
                and row["pq"] > baseline["pq"]]
    if not eligible:
        raise ValueError("No proposal variant improved tuning PQ and small-instance matches")
    winner = max(eligible, key=lambda row: (row["pq"], row["recall"]))
    save(PRESET, dict(checkpoint_sha256=read(PROTOCOL)["checkpoint_sha256"], config=winner["config"],
                      tune_metrics=winner, tune_baseline=baseline))
    print(winner)


def score_labels(labels, keep, drawings):
    areas = np.bincount(labels.ravel(), minlength=len(keep)+1)[1:]
    return paired_scores(labels, areas, keep[None, :], drawings)[0]


def verify_score(labels, keep, truth, counts):
    predictions = [encode(labels == ident) for ident in np.flatnonzero(keep)+1]
    refs = [score_drawing(drawing, predictions) for drawing in truth]
    expected = [sum(ref[field] for ref in refs) for field in ("tp", "fp", "fn")]
    expected.append(sum(sum(ref["ious"]) for ref in refs))
    np.testing.assert_allclose(counts[:4], expected, rtol=1e-7)


def paired_interval(per_file):
    by_day = defaultdict(lambda: np.zeros((2, 4)))
    for name, row in per_file.items():
        by_day[name[:8]] += np.asarray([row["baseline"], row["candidate"]])[:, :4]
    groups = np.asarray(list(by_day.values()))
    indices = np.random.default_rng(20261109).integers(len(groups), size=(10000, len(groups)))
    sample = groups[indices].sum(axis=1)
    den = sample[:, :, 0] + .5*(sample[:, :, 1]+sample[:, :, 2])
    scores = sample[:, :, 3] / np.maximum(den, 1)
    return np.quantile(scores[:, 1]-scores[:, 0], [.025, .975]).tolist()


def confirm(use_ranker=False, use_rescue=False, manual=False):
    preset_path = PRESET
    if use_ranker:
        preset_path = ranked_inference.RESCUE_PRESET if use_rescue else ranked_inference.PRESET
    if manual:
        preset_path = manual_heads.PRESET
    config = load_preset(preset_path)
    state = ranked_inference.locked_ranker(read(preset_path)) if use_ranker else None
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, checkpoint = load_checkpoint(MODEL, device)
    bank = manual_heads.HeadBank(model, (config["head"],)) if manual else None
    names = validation_cohorts(checkpoint)["confirmation"]
    truth = ground_truth(load_coco(), names)
    files = {}
    control_name = "same_settings_original_weights" if manual else "same_gate_no_extra_views"
    variants = ("baseline", "candidate", control_name)
    for i, name in enumerate(names, 1):
        image = load_gray(TRAIN_IMAGES / name)
        drawings = unpack(truth[name])
        start = perf_counter()
        baseline = inference(model, image, device, "baseline")
        prob, base_coords, _ = baseline
        labels, keep = probability_labels(prob, image, BASELINE)
        base_time = perf_counter() - start
        baseline_counts = score_labels(labels, keep, drawings)
        start = perf_counter()
        if manual:
            tuned = manual_heads.probability_maps(bank, image, torch.device(device), base_coords)[0]
            candidate, keep = probability_labels(tuned, image, config)
            coords, added = base_coords, []
        elif use_ranker:
            candidate, keep, ranked, added = ranked_inference.predict_ranked(
                model, image, device, state, config, baseline)
            coords = base_coords
        else:
            candidate, keep, _, coords, added = evaluate_views(model, image, device, config, baseline)
        shares_baseline = manual or use_ranker or config.get("mode") == "rescue24"
        candidate_time = perf_counter() - start + (baseline[2] if shares_baseline else 0.)
        candidate_counts = score_labels(candidate, keep, drawings)
        if i == 1:
            verify_score(candidate, keep, truth[name], candidate_counts)
        if manual:
            control, control_keep = probability_labels(prob, image, config)
            crop_count = 2*len(base_coords)
        elif use_ranker:
            control, control_keep = ranked_inference.combined_labels(prob, prob, ranked, config)
            crop_count = len(base_coords) + len(added)
        elif config["mode"] == "rescue24":
            control, control_keep = rescue_labels(prob, prob, added, config)
            crop_count = 2*len(base_coords) + len(added)
        else:
            control, control_keep = probability_labels(prob, image, config)
            crop_count = len(coords)
        files[name] = dict(baseline=baseline_counts.tolist(), candidate=candidate_counts.tolist(),
                           **{control_name: score_labels(control, control_keep, drawings).tolist()},
                           baseline_coverage=coverage(image.shape, base_coords, drawings),
                           candidate_coverage=coverage(image.shape, coords+added, drawings),
                           baseline_seconds=base_time, candidate_seconds=candidate_time,
                           baseline_crops=len(base_coords), candidate_crops=crop_count)
        if i == 1 or i % 5 == 0 or i == len(names):
            print(f"confirmation {i}/{len(names)}", flush=True)
    totals = {k: metrics(np.sum([f[k] for f in files.values()], axis=0)) for k in variants}
    for branch in ("baseline", "candidate"):
        cov = np.sum([f[f"{branch}_coverage"] for f in files.values()], axis=0)
        totals[branch].update(
            coverage=cov.tolist(), small_recall=sum(totals[branch]["matches_by_size"][:3])/max(1, int(cov[0, :3].sum())),
            mean_seconds=float(np.mean([f[f"{branch}_seconds"] for f in files.values()])),
            mean_crops=float(np.mean([f[f"{branch}_crops"] for f in files.values()])))
    result = dict(config=config, file_count=len(names), size_bin_edges=BINS, **totals,
                  pq_delta_95_percent_paired_bootstrap=paired_interval(files))
    stem = "ranked_confirmation" if use_ranker else "locked_confirmation"
    if use_rescue:
        stem = "ranked_rescue_confirmation"
    if manual:
        stem = "manual_head_confirmation"
    save(OUTPUT / f"{stem}_per_file.json", files)
    save(OUTPUT / f"{stem}.json", result)
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "confirm"))
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--ranked", action="store_true")
    variant.add_argument("--rescue", action="store_true")
    variant.add_argument("--manual", action="store_true")
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze()
    else:
        confirm(args.ranked or args.rescue, args.rescue, args.manual)
