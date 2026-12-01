"""Run the locked mid-size edit on the frozen segmentation checkpoint."""

import argparse
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as coco_mask
import torch
from tqdm.auto import tqdm

from inference_round2.predict import PRESET as REFERENCE_PRESET, load_locked
from inference_round2.verifier import predict_score, select
from inference_round2.views import centered_crops, centered_view, quantize_view
from inference_round3.candidates import FEATURE_COUNT, build_mid_bank, graph_features
from inference_round3.detector_study import detector_view, load_detector
from inference_round3.edits import Anchors, edit
from inference_round3.guided import apply as guided_edit, support
from inference_round3.lock import PRESET
from inference_round3.verifier import MidVerifier, score
from inference_round3.views import compute_views
from inference_study.study import MODEL, inference, read
from pipeline.data import TEST_IMAGES, list_images, load_gray
from pipeline.models import load_checkpoint
from pipeline.submission import mask_to_counts, validate_submission, write_submission


def validate_hash(path, digest):
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Hash does not match the lock for {path.name}")
    return path


def load_preset(device, checkpoint=MODEL, path=PRESET):
    preset = read(path)
    validate_hash(checkpoint, preset["checkpoint_sha256"])
    validate_hash(REFERENCE_PRESET, preset["reference_preset_sha256"])
    previous, old = load_locked(REFERENCE_PRESET, checkpoint)
    loaded = {}
    for group, artifacts in preset["artifacts"].items():
        models = []
        for item in artifacts:
            file = validate_hash(path.with_name(item["file"]), item["sha256"])
            if group == "detectors":
                model = load_detector(device, file, wide=item["wide"])
            else:
                model = MidVerifier(item["feature_count"])
                model.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
                model.eval()
            models.append(model)
        loaded[group] = tuple(models)
    detector = loaded.get("detectors", ())
    loaded["proposal"] = detector[0] if len(detector) == 1 else detector or None
    return preset, previous["selection"]["rule"], old[0], loaded


def candidate_quality(candidates, preset, models):
    bank = candidates.bank
    x = candidates.features
    containment = candidates.containment
    selection = preset["selection"]
    mode, blend = selection["mode"], selection["blend"]
    use_context = candidates.sources <= 5
    q = np.zeros(len(bank.areas), np.float32)
    if mode != "transfer":
        graph = graph_features(bank.areas, containment, candidates.sources)
        inputs = np.column_stack((x, graph))
        q[:] = np.mean([score(model, inputs)[:, 0] for model in models["detector_verifiers"]], axis=0)
    if mode == "transfer" or blend:
        graph = graph_features(bank.areas[use_context], containment[np.ix_(use_context, use_context)],
                               candidates.sources[use_context])
        inputs = np.column_stack((x[use_context, :FEATURE_COUNT], graph))
        context_q = np.mean([score(model, inputs)[:, 0] for model in models["context"]], axis=0)
        q[use_context] = context_q if mode == "transfer" else (1-blend)*q[use_context] + blend*context_q
    return q


def select_masks(candidates, preset, old_rule, old_model, models, quality=None):
    bank = candidates.bank
    x = candidates.features
    original = bank.native
    containment = candidates.containment
    old_quality = np.zeros(len(bank.areas), np.float32)
    old_quality[original] = predict_score(old_model, x[original, :52].copy())
    baseline = select(bank.areas, containment, old_quality, old_rule, original)
    q = candidate_quality(candidates, preset, models) if quality is None else quality
    anchors = Anchors(bank.areas, containment, candidates.sources, baseline)
    selection = preset["selection"]
    rule = selection["result"]["rule"]
    keep = guided_edit(anchors, q, support(x), rule) if selection["mode"] == "guided" else edit(anchors, q, rule)
    return baseline, keep


def build_candidates(model, image, device, state):
    preset, _, _, models = state
    native, coords, _ = inference(model, image, device, "baseline")
    centered, weight = quantize_view(*centered_view(model, image, device, centered_crops(image, native, coords)))
    context = compute_views(model, image, device, native, centered, weight)
    context = tuple(p.astype(np.float16).astype(np.float32) for p in context)
    adaptive = preset["selection"]["variant"] not in (None, "short")
    detection = None if models["proposal"] is None else detector_view(models["proposal"], model, image, device,
                                                                       adaptive=adaptive, native=native)
    return build_mid_bank(image, native, centered, weight, *context, detection=detection,
                          adaptive_detector=adaptive)


def predict_instances(model, image, device, state):
    candidates = build_candidates(model, image, device, state)
    _, keep = select_masks(candidates, *state)
    return [candidates.bank.rles[i] for i in np.flatnonzero(keep)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=MODEL)
    parser.add_argument("--preset", type=Path, default=PRESET)
    parser.add_argument("--images", type=Path, default=TEST_IMAGES)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    paths = list_images(args.images)
    if not paths:
        raise ValueError(f"No images in {args.images}")
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    state = load_preset(device, args.checkpoint, args.preset)
    model, _ = load_checkpoint(args.checkpoint, device)
    predictions = {}
    for path in tqdm(paths):
        rles = predict_instances(model, load_gray(path), device, state)
        predictions[path.stem] = [mask_to_counts(coco_mask.decode(rle)) for rle in rles]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_submission(predictions, args.out)
    print(validate_submission(args.out, [path.stem for path in paths]))


if __name__ == "__main__":
    main()
