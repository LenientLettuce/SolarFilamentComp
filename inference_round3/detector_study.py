"""Evaluate learned detector proposals and frozen-checkpoint mask verification."""

from pathlib import Path

import cv2
import numpy as np
import torch

from inference_round2.evaluation import overlaps
from inference_round2.views import load_or_generate
from inference_round3.advanced import augment, grouped_predictions, size_rules
from inference_round3.audit import CACHE, describe
from inference_round3.candidates import blend_supported, build_mid_bank
from inference_round3.detector import MODEL_FILE, WIDE_FILE, CenterDetector, detect
from inference_round3.edit_study import sweep
from inference_round3.evaluation import Frame
from inference_round3.tune import qualify, raw_counts, reference
from inference_round3.views import cache_views, context_view
from inference_study.study import MODEL, ground_truth, load_coco, read, save, validation_cohorts
from pipeline.models import load_checkpoint


def load_detector(device, weights=MODEL_FILE, wide=False):
    detector = CenterDetector(wide=wide).to(device)
    detector.load_state_dict(torch.load(weights, map_location=device, weights_only=True))
    return detector.eval()


def detector_view(detector, model, image, device, adaptive=False, native=None):
    result = detect(detector, image, device, return_features=adaptive)
    proposals, embedding = result if adaptive else (result, None)
    budget = 28
    if adaptive:
        primary = np.arange(24)
        y, x = proposals[:, :2].astype(int).T
        if native is not None:
            neighborhood = cv2.dilate(native, np.ones((35, 35), np.uint8))[y, x]
            novelty = proposals[:, 2] * (1.25-neighborhood)
        else:
            novelty = proposals[:, 2]
        extra = np.argsort(-novelty[24:], kind="stable")[:16] + 24
        extra = extra[proposals[extra, 2] >= .040]
        picked = np.r_[primary, extra]
        proposals = proposals[np.r_[picked, np.setdiff1d(np.arange(len(proposals)), picked)]]
        budget = len(picked)
    centers = [(int(y), int(x)) for y, x in proposals[:budget, :2]]
    if adaptive:
        groups = {192: [], 256: [], 384: []}
        for center, (_, _, _, width, height) in zip(centers, proposals, strict=False):
            length = np.hypot(width, height)
            groups[192 if length < 92 else 384 if length > 160 else 256].append(center)
        probability = blend_supported(*(context_view(model, image, device, group, size, False)
                                        for size, group in groups.items() if group))
        if budget > 24:
            enhanced = context_view(model, image, device, centers[24:], 256, True)
            probability = blend_supported(probability, enhanced)
    else:
        probability = context_view(model, image, device, centers, 256, False)
    result = (proposals, probability.astype(np.float16).astype(np.float32))
    return (*result, embedding.astype(np.float16).astype(np.float32)) if adaptive else result


def load_detectors(device, variant):
    if variant == "short":
        return load_detector(device)
    wide = load_detector(device, WIDE_FILE, wide=True)
    return wide if variant == "wide" else (load_detector(device), wide)


def bank_for(name, model, detector, device, cohort, variant):
    inputs = load_or_generate(name, model, device, cohort)[:4]
    context = cache_views(name, model, device, cohort, inputs)
    folder = CACHE / cohort / Path(name).stem
    path = folder / ("detector_view.npz" if variant == "short" else f"detector_view_{variant}.npz")
    if not path.exists():
        output = detector_view(detector, model, inputs[0], device, adaptive=variant != "short", native=inputs[1])
        proposals, probability = output[:2]
        cache_fields = dict(proposals=proposals, probability=probability.astype(np.float16))
        if len(output) == 3:
            cache_fields["embedding"] = output[2].astype(np.float16)
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **cache_fields)
        tmp.replace(path)
    with np.load(path) as cache:
        detection = cache["proposals"], cache["probability"].astype(np.float32)
        if "embedding" in cache.files:
            detection += (cache["embedding"].astype(np.float32),)
    return build_mid_bank(*inputs, *context, detection=detection, adaptive_detector=variant != "short")


def cohort_frames(cohort="tune", variant="short"):
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, checkpoint = load_checkpoint(MODEL, device)
    detector = load_detectors(device, variant)
    names = validation_cohorts(checkpoint)[cohort]
    truth = ground_truth(load_coco(), names)
    frames = []
    for i, name in enumerate(names, 1):
        folder = CACHE / cohort / Path(name).stem
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / ("mid_bank_detector_v1.npz" if variant == "short" else f"mid_bank_detector_{variant}_v1.npz")
        if path.exists():
            with np.load(path) as data:
                frame = Frame(name, **{key: data[key] for key in data.files})
        else:
            bank = bank_for(name, model, detector, device, cohort, variant)
            iou, sizes, areas = overlaps(bank.bank, truth[name])
            frame = Frame(name, bank.bank.areas, bank.features, bank.original, bank.containment,
                          bank.sources, iou, sizes, areas)
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, **{key: value for key, value in vars(frame).items() if key != "name"})
            tmp.replace(path)
        frames.append(frame)
        if i in (1, len(names)) or i % 5 == 0:
            print(f"detector bank {i}/{len(names)}", flush=True)
    return frames


def mode_for(variant):
    return "detector" if variant == "short" else f"detector_{variant}"


def mix_with_context(detector_scores, frames, weight):
    path = CACHE / "oof_transfer_v2.npz"
    with np.load(path) as saved:
        result = []
        for index, (f, q) in enumerate(zip(frames, detector_scores, strict=True)):
            use = f.sources <= 5
            old = saved[f"q{index}"]
            if len(old) != use.sum():
                raise ValueError("Context and detector banks disagree on common candidates")
            scores = q.copy()
            scores[use, 0] = scores[use, 0]*(1-weight) + old[:, 0]*weight
            result.append(scores)
    return result


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("short", "wide", "ensemble"), default="short")
    parser.add_argument("--mix", action="store_true")
    args = parser.parse_args()
    frames = augment(cohort_frames(variant=args.variant))
    baseline = reference(frames)
    ref = describe(np.sum([raw_counts(f, b) for f, b in zip(frames, baseline)], axis=0))
    scores = grouped_predictions(frames, mode_for(args.variant))
    if args.mix:
        scores = mix_with_context(scores, frames, .45)
    suffix = "_mix" if args.mix else ""
    path = CACHE / f"advanced_{mode_for(args.variant)}{suffix}.json"
    rows = read(path) if path.exists() else sweep(frames, baseline, scores, size_rules())
    save(path, rows)
    for desc, row in (("highest PQ", rows[0]), ("qualifying", next((r for r in rows if qualify(r, ref)), None))):
        print(desc, row, flush=True)
    oracle = np.zeros(3, dtype=int)
    for f in frames:
        mid = (f.truth_areas >= 500) & (f.truth_areas <= 3000)
        for i, subset in enumerate((f.sources == 0, f.sources <= 5, np.ones(len(f.areas), bool))):
            oracle[i] += (f.iou[subset][:, mid] > .5).any(axis=0).sum()
    print("mid oracle native, context, detector", oracle.tolist(), flush=True)


if __name__ == "__main__":
    main()
