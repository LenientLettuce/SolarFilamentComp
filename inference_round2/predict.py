"""Run the locked second-round inference preset and write a competition CSV."""

import argparse
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as coco_mask
import torch
from tqdm.auto import tqdm

from inference_round2.candidates import FEATURE_COUNT, build_bank, pairwise_containment
from inference_round2.verifier import BLEND, Verifier, predict_score, select
from inference_round2.views import centered_crops, centered_view, quantize_view
from inference_study.study import MODEL, inference, read
from pipeline.data import TEST_IMAGES, list_images, load_gray
from pipeline.models import load_checkpoint
from pipeline.submission import mask_to_counts, validate_submission, write_submission

PRESET = Path(__file__).with_name("preset.json")


def load_locked(preset_path, checkpoint_path):
    preset = read(preset_path)
    if sha256(checkpoint_path.read_bytes()).hexdigest() != preset["checkpoint_sha256"]:
        raise ValueError("Checkpoint SHA-256 differs from the locked preset")
    kind = preset["selection"]["verifier"]
    models = []
    for member in BLEND if kind == "blend" else (kind,):
        name = f"verifier_{member}.pt"
        path = preset_path.with_name(name)
        if sha256(path.read_bytes()).hexdigest() != preset["artifacts"][name]:
            raise ValueError(f"{name} differs from the locked preset")
        verifier = Verifier(FEATURE_COUNT, member)
        verifier.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        models.append(verifier.eval())
    return preset, models


def choose_masks(bank, containment, models, selection):
    quality = np.mean([predict_score(model, bank.features) for model in models], axis=0)
    eligible = bank.native if selection["scope"] == "native" else np.ones(len(bank.areas), dtype=bool)
    return select(bank.areas, containment, quality, selection["rule"], eligible)


def predict_instances(model, image, device, models, selection):
    baseline, coords, _ = inference(model, image, device, "baseline")
    centered, weight = quantize_view(*centered_view(model, image, device, centered_crops(image, baseline, coords)))
    bank = build_bank(image, baseline, centered, weight, use_extra=selection["scope"] == "full")
    keep = choose_masks(bank, pairwise_containment(bank), models, selection)
    return [bank.rles[i] for i in np.flatnonzero(keep)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=MODEL)
    parser.add_argument("--preset", type=Path, default=PRESET)
    parser.add_argument("--images", type=Path, default=TEST_IMAGES)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f"Choose a fresh output path: {args.out}")
    paths = list_images(args.images)
    if not paths:
        raise ValueError(f"No JPEG images found in {args.images}")
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    preset, models = load_locked(args.preset, args.checkpoint)
    model, _ = load_checkpoint(args.checkpoint, device)
    predictions = {}
    for path in tqdm(paths, desc="predict"):
        rles = predict_instances(model, load_gray(path), device, models, preset["selection"])
        predictions[path.stem] = [mask_to_counts(coco_mask.decode(rle)) for rle in rles]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_submission(predictions, args.out)
    print(validate_submission(args.out, [path.stem for path in paths]))


if __name__ == "__main__":
    main()
