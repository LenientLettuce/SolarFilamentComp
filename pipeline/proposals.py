"""Inference and evaluation for trained proposal models."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm.auto import tqdm

from pipeline.data import TRAIN_IMAGES, fraction_subset, load_coco, load_gray
from pipeline.proposal_candidates import Anchors, Bank, graph_features
from pipeline.proposal_candidates import edit as edit_anchors
from pipeline.proposal_detector import CenterDetector
from pipeline.proposal_inference import proposal_inputs
from pipeline.proposal_metrics import BANDS, areas_of, band_counts, describe, overlaps
from pipeline.proposal_scorers import Agreement, MidVerifier, assign_peak, features, predict, score
from pipeline.submission import disjoint_rles


@dataclass
class TrainedProposals:
    components: dict
    validation_files: list[str]


def new_scorers(mask_columns, device):
    return {"mask": tuple(MidVerifier(mask_columns) for _ in range(2)),
            "center": tuple(Agreement().to(device) for _ in range(2))}


def mask_features(info):
    graph = graph_features(info.bank.areas, info.containment, info.sources)
    return np.column_stack((info.features, graph))


def digest(path):
    result = sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def load_proposal_preset(device, checkpoint, preset):
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    bundle = torch.load(Path(preset), map_location="cpu", weights_only=True)
    if bundle.get("version") != 2:
        raise ValueError("Expected a proposal bundle produced by the scratch trainer")
    if bundle.get("checkpoint_sha256") != digest(checkpoint):
        raise ValueError("Proposal weights require the segmenter checkpoint used to fit them")
    components = new_scorers(bundle["mask_columns"], device)
    components["detector"] = (CenterDetector(wide=True).to(device),)
    state = TrainedProposals(components, bundle["confirmation_files"])
    weights = bundle["weights"]
    if set(weights) != set(components):
        raise ValueError("Proposal bundle is missing trained components")
    for name, models in components.items():
        for model, weight in zip(models, weights[name], strict=True):
            model.load_state_dict(weight, strict=True)
            model.eval()
    return state


def predict_rles(model, image, device, state):
    components = state.components
    info, peaks, embedding = proposal_inputs(model, image, device, components["detector"][0])
    bank = info.bank
    if not bank.rles:
        return []
    x = mask_features(info)
    quality = np.mean([score(member, x)[:, 0] for member in components["mask"]], axis=0)
    x = features(peaks, embedding)
    agreement = np.mean([predict(member, x) for member in components["center"]], axis=0)
    _, estimates, inside = assign_peak(peaks, info.features, agreement)
    quality += .10 * estimates[:, 1] * inside
    anchors = Anchors(bank.areas, info.containment, info.sources, bank.baseline)
    rule = dict(extra=True, add=.15, drop=.06, swap_floor=.20, margin=.035)
    keep = edit_anchors(anchors, quality, rule)
    selected = np.flatnonzero(keep)
    # The verifier is trained on mid-size proposals. Give protected incumbents first claim.
    priority = np.lexsort((-quality[selected], ~anchors.protected[selected]))
    return disjoint_rles([bank.rles[index] for index in selected], priority)


def predict_proposal_counts(model, paths, device, state):
    return {
        path.stem: [rle["counts"].decode("ascii")
                    for rle in predict_rles(model, load_gray(path), device, state)]
        for path in tqdm(paths, desc="learned proposals")
    }


def evaluate_proposals(checkpoint, preset, out_dir, fraction, seed, max_files):
    from pipeline.evaluate import ground_truth
    from pipeline.models import load_checkpoint

    device = "cuda" if torch.cuda.is_available() else "cpu"
    state = load_proposal_preset(device, checkpoint, preset)
    names = fraction_subset(state.validation_files, fraction, seed)[:max_files]
    if not names:
        raise ValueError("No validation frames selected")
    model, _ = load_checkpoint(checkpoint, device)
    truth = ground_truth(load_coco(), names)
    counts = np.zeros((len(BANDS) + 1, 4))
    smallest = None
    small = np.zeros(2, dtype=int)
    for name in tqdm(names, desc="proposal validation"):
        image = load_gray(TRAIN_IMAGES / name)
        masks = predict_rles(model, image, device, state)
        areas = areas_of(masks)
        iou, drawings, actual = overlaps(Bank(masks, areas, None, None, None, None), truth[name])
        counts += band_counts(iou, areas, actual, drawings)
        if len(areas):
            minimum = int(areas.min())
            smallest = minimum if smallest is None else min(smallest, minimum)
        in_band = (actual >= 200) & (actual < 400)
        small += [((iou > .5).any(axis=0) & in_band).sum(), in_band.sum()]
    report = {
        "files": names,
        "preset": str(preset),
        "weights_sha256": digest(preset),
        "metrics": {"trained": describe(counts)},
        "annotations_200_399_px": {"trained": dict(matched=int(small[0]), total=int(small[1]))},
        "smallest_prediction_px": {"trained": smallest},
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "proposal_confirmation.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print({key: metrics["overall"] for key, metrics in report["metrics"].items()})
    print(f"Wrote {path}")
