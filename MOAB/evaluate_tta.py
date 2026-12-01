"""Measure three-view TTA and Hann blending for saved MOAB models."""

import argparse
from pathlib import Path

from MOAB.memory import limit_working_set


def evaluate(run_dir, *, ensemble=False):
    limit_working_set()
    import numpy as np
    import torch

    from MOAB.ensemble import (MaskGate, as_instances, member_logits, selected_indices,
                               three_view_probabilities, truth_for)
    from MOAB.routing import COORDS, STRIDE, DrawingTargets, TileRouter, crop
    from MOAB.segmenters import load_models
    from MOAB.storage import read_json, write_json
    from pipeline import data
    from pipeline.evaluate import METRIC, score
    from pipeline.predict import blend_window

    torch.set_num_threads(2)
    device = torch.device("cuda")
    manifest = read_json(run_dir / "run.json")
    postprocess = read_json(run_dir / "postprocess.json")["winner"]
    files = manifest["cohorts"]["val"]
    batch_size = manifest["settings"]["batch_size"]
    saved_router = torch.load(run_dir / "router.pth", map_location=device, weights_only=True)
    router = TileRouter().to(device)
    router.load_state_dict(saved_router["model"])
    router.eval()
    models = load_models(run_dir, device)
    for model in models:
        model.to(memory_format=torch.channels_last)
    truth = truth_for(DrawingTargets(data.load_coco()), files)
    gate = None
    if ensemble:
        gate = MaskGate().to(device, memory_format=torch.channels_last)
        gate.load_state_dict(torch.load(run_dir / "gate.pth", map_location=device, weights_only=True))
        gate.eval()
    model_names = ("ensemble",) if ensemble else ("base", "small", "large")
    variants = {"single_uniform": (False, False), "tta_uniform": (True, False),
                "single_hann": (False, True), "tta_hann": (True, True)}
    predictions = {variant: {name: {} for name in model_names} for variant in variants}
    window = blend_window(data.TILE_SIZE, STRIDE)
    for frame, name in enumerate(files, 1):
        image = data.load_gray(data.TRAIN_IMAGES / name)
        selected = selected_indices(router, saved_router["threshold"], image, device)
        coords = [COORDS[index] for index in selected]
        sums = {variant: np.zeros((len(model_names), *image.shape), dtype=np.float32) for variant in variants}
        uniform_weight = np.zeros(image.shape, dtype=np.float32)
        hann_weight = np.zeros_like(uniform_weight)
        for offset in range(0, len(coords), batch_size):
            chunk = coords[offset:offset + batch_size]
            patches = np.stack([crop(image, coord) for coord in chunk])
            pixels, logits = member_logits(models, patches, device)
            plain = logits.sigmoid()
            tta = three_view_probabilities(models, patches, device, plain)
            if gate is not None:
                with torch.inference_mode():
                    plain = gate(pixels, logits.clamp(-20, 20))
                    tta = gate(pixels, torch.logit(tta, eps=1e-7))
            plain, tta = plain.cpu().numpy(), tta.cpu().numpy()
            for coord, single, averaged in zip(chunk, plain, tta, strict=True):
                crop(uniform_weight, coord)[:] += 1
                crop(hann_weight, coord)[:] += window
                for variant, (augment, hann) in variants.items():
                    probabilities = averaged if augment else single
                    crop(sums[variant], coord)[:] += probabilities * window if hann else probabilities
        for variant, (_, hann) in variants.items():
            weight = hann_weight if hann else uniform_weight
            probabilities = sums[variant]
            np.divide(probabilities, weight, out=probabilities, where=weight > 0)
            for model_name, probability in zip(model_names, probabilities, strict=True):
                predictions[variant][model_name][name] = as_instances(probability, **postprocess)
        if frame % 10 == 0 or frame == len(files):
            print(f"Evaluated {frame}/{len(files)} validation frames", flush=True)
    report = {
        "metric": METRIC, "validation_frames": len(files), "postprocess": postprocess,
        "router_cutoff": saved_router["threshold"], "stride": STRIDE,
        "tta_views": ["original", "horizontal_flip", "vertical_flip"],
        "models": {name: {variant: score(predictions[variant][name], truth) for variant in variants}
                   for name in model_names},
    }
    filename = "ensemble_tta_hann_validation.json" if ensemble else "tta_hann_validation.json"
    write_json(run_dir / filename, report)
    for name, results in report["models"].items():
        print(f"{name}: " + ", ".join(f"{variant}={row['pq']:.6f}" for variant, row in results.items()),
              flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--ensemble", action="store_true", help="Use the saved gate to score the grouped models.")
    args = parser.parse_args()
    evaluate(args.run_dir.resolve(), ensemble=args.ensemble)
