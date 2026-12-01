"""Predict a competition CSV with the frozen ridge-proposal preset."""
import argparse
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm.auto import tqdm

from inference_study import manual_heads, ranked_inference
from inference_study.evidence import instance_features, keep_with_evidence
from inference_study.rescue import keep_baseline, keep_rescue, rescue_candidates
from inference_study.study import BRIDGE, MODEL, inference, read
from pipeline.data import TEST_IMAGES, list_images, load_gray
from pipeline.models import load_checkpoint
from pipeline.predict import probability_to_labels
from pipeline.submission import mask_to_counts, validate_submission, write_submission

PRESET = Path(__file__).with_name("preset.json")
DEFAULT_PRESET = Path(__file__).with_name("balanced_preset.json")


def rescue_labels(base, ridge, added, config):
    labels, base_areas, areas, evidence = rescue_candidates(
        base, ridge, added, config["base_area"], config["threshold"],
        geometry="elongation" in config or "screen_below" in config)
    keep = np.r_[keep_baseline(base_areas, evidence, config), keep_rescue(areas, evidence, config)]
    return labels, keep


def probability_labels(prob, image, config):
    if "feature" in config:
        labels, areas, evidence = instance_features(prob, image, config["threshold"], feature=config["feature"])
        return labels, keep_with_evidence(areas, evidence, config)
    small = dict(min_area=config["small_area"], mean_confidence=config["confidence"])
    labels, areas = probability_to_labels(prob, config["threshold"], config["min_area"],
                                          bridge=BRIDGE, small_mask=small)
    return labels, np.ones(len(areas), dtype=bool)


def evaluate_views(model, image, device, config, baseline_result=None):
    """Return labeled instances, raw branch timings, and crop coordinates."""
    mode = config["mode"]
    if mode == "rescue24":
        base, base_coords, base_time = baseline_result or inference(model, image, device, "baseline")
        ridge, ridge_coords, ridge_time = inference(model, image, device, "ridge24")
        base_set = set(base_coords)
        added = [coord for coord in ridge_coords if coord not in base_set]
        labels, keep = rescue_labels(base, ridge, added, config)
        return labels, keep, dict(baseline=base_time, ridge=ridge_time), base_coords, added

    if mode == "baseline" and baseline_result is not None:
        prob, coords, seconds = baseline_result
    else:
        prob, coords, seconds = inference(model, image, device, mode)
    labels, keep = probability_labels(prob, image, config)
    return labels, keep, {mode: seconds}, coords, []


def load_preset(path=DEFAULT_PRESET, checkpoint=MODEL):
    preset = read(path)
    if sha256(checkpoint.read_bytes()).hexdigest() != preset["checkpoint_sha256"]:
        raise ValueError("The checkpoint differs from the one used to lock the inference preset")
    if "head" in preset["config"]:
        name = preset["config"]["head"]
        if preset["edits"][name] != list(manual_heads.EDITS[name]):
            raise ValueError("The manual edit differs from the locked preset")
    return preset["config"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=MODEL)
    parser.add_argument("--images", type=Path, default=TEST_IMAGES)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--preset", type=Path, default=DEFAULT_PRESET)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f"Choose a fresh output path: {args.out}")
    paths = list_images(args.images)
    if not paths:
        raise ValueError(f"No JPEG images found in {args.images}")
    config = load_preset(args.preset, args.checkpoint)
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = load_checkpoint(args.checkpoint, device)
    use_ranker = config.get("mode") in ("ranked_crops", "ranked_rescue")
    bank = manual_heads.HeadBank(model, (config["head"],)) if "head" in config else None
    state = ranked_inference.locked_ranker(read(args.preset)) if use_ranker else None
    predictions = {}
    for path in tqdm(paths, desc="predict"):
        image = load_gray(path)
        if bank is not None:
            _, coords, _ = inference(model, image, device, "baseline")
            prob = manual_heads.probability_maps(bank, image, torch.device(device), coords)[0]
            labels, keep = probability_labels(prob, image, config)
        elif use_ranker:
            labels, keep, _, _ = ranked_inference.predict_ranked(model, image, device, state, config)
        else:
            labels, keep, _, _, _ = evaluate_views(model, image, device, config)
        predictions[path.stem] = [mask_to_counts(labels == ident) for ident in np.flatnonzero(keep)+1]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_submission(predictions, args.out)
    print(validate_submission(args.out, [path.stem for path in paths]))


if __name__ == "__main__":
    main()
