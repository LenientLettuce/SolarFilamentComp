"""Optional learned proposal inference for the frozen New_Best_Model checkpoint."""

from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from pycocotools import mask as coco_mask
from tqdm.auto import tqdm

from inference_round5.predict import PRESET, edit, load_locked, prediction_inputs
from pipeline.data import TRAIN_IMAGES, fraction_subset, load_coco, load_gray
from pipeline.submission import mask_to_counts


def digest(path):
    result = sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def trainable_components(state):
    _, (_, (_, _, _, models), _), center, _ = state
    return {"detector": (models["proposal"],),
            "mask": models["detector_verifiers"], "center": center}


def load_proposal_preset(device, checkpoint, preset):
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    state = load_locked(device, checkpoint)
    if preset == "locked":
        return state
    bundle = torch.load(Path(preset), map_location="cpu", weights_only=True)
    if (bundle.get("version") != 1 or bundle.get("preset_sha256") != digest(PRESET)
            or bundle.get("checkpoint_sha256") != state[0]["checkpoint_sha256"]):
        raise ValueError("Proposal weights require their original locked preset and checkpoint")
    components = trainable_components(state)
    weights = bundle["weights"]
    if set(weights) != set(components):
        raise ValueError("Proposal bundle is missing trained components")
    for name, models in components.items():
        for model, weight in zip(models, weights[name], strict=True):
            model.load_state_dict(weight, strict=True)
    return state


def predict_rles(model, image, device, state):
    info, probability, peaks, embedding = prediction_inputs(model, image, device, state)
    masks, _ = edit(info, image, probability, peaks, embedding, state)
    return masks


def predict_proposal_counts(model, paths, device, state):
    return {
        path.stem: [mask_to_counts(coco_mask.decode(rle))
                    for rle in predict_rles(model, load_gray(path), device, state)]
        for path in tqdm(paths, desc="learned proposals")
    }


def evaluate_proposals(checkpoint, preset, out_dir, fraction, seed, max_files):
    from inference_round2.candidates import Bank
    from inference_round2.evaluation import overlaps
    from inference_round3.audit import band_counts, describe
    from inference_round3.confirm import intervals
    from inference_round5.geometry import areas_of
    from pipeline.evaluate import ground_truth
    from pipeline.models import load_checkpoint

    device = "cuda" if torch.cuda.is_available() else "cpu"
    locked = load_proposal_preset(device, checkpoint, "locked")
    states = {"locked": locked}
    if preset != "locked":
        states["trained"] = load_proposal_preset(device, checkpoint, preset)
    names = fraction_subset(locked[0]["confirmation"], fraction, seed)[:max_files]
    if not names:
        raise ValueError("No confirmation frames selected")
    model, _ = load_checkpoint(checkpoint, device)
    truth = ground_truth(load_coco(), names)
    rows = {}
    sizes = {key: [] for key in states}
    small = {key: np.zeros(2, dtype=int) for key in states}
    for name in tqdm(names, desc="proposal confirmation"):
        image = load_gray(TRAIN_IMAGES / name)
        row = []
        for key, state in states.items():
            masks = predict_rles(model, image, device, state)
            areas = areas_of(masks)
            iou, drawings, actual = overlaps(Bank(masks, areas, None, None, None, None), truth[name])
            row.append(band_counts(iou, areas, actual, drawings))
            sizes[key].extend(areas.tolist())
            in_band = (actual >= 200) & (actual < 400)
            small[key] += [((iou > .5).any(axis=0) & in_band).sum(), in_band.sum()]
        rows[name] = np.stack(row)
    report = {
        "files": names,
        "preset": preset,
        "weights_sha256": None if preset == "locked" else digest(preset),
        "metrics": dict(zip(states, (describe(counts) for counts in sum(rows.values())), strict=True)),
        "annotations_200_399_px": {key: dict(matched=int(pair[0]), total=int(pair[1]))
                                   for key, pair in small.items()},
        "smallest_prediction_px": {key: min(areas, default=None) for key, areas in sizes.items()},
    }
    if len(states) == 2:
        report["trained_minus_locked_95"] = intervals(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "proposal_confirmation.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print({key: metrics["overall"] for key, metrics in report["metrics"].items()})
    print(f"Wrote {path}")
