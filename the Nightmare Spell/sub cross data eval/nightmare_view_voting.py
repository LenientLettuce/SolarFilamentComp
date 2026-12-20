"""Evaluate whole-frame mirror voting and zoomed expert tiles on MAGFiLO test."""

import argparse
import csv
from itertools import product
import time
from unittest.mock import patch

import cv2
import numpy as np
import torch
from pycocotools import mask as rle

from evaluate import (HERE, IMAGE_SIZE, METRIC, NIGHTMARE, ROOT, TEST_IMAGES,
                      NightmarePredictor, cached_prediction, list_images, load_gray, score,
                      sha256, write_json)
from MOAB.ensemble import member_logits, selected_indices, three_view_probabilities
from MOAB.routing import COORDS, STRIDE, TILE_SIZE, crop
from MOAB.storage import read_json
from pipeline.evaluate import ground_truth
from pipeline.predict import blend_window
import spine_nightmare

ZOOM_TILE = round(TILE_SIZE / 1.25)
VIEWS = tuple(product((False, True), repeat=2))
ANNOTATIONS = TEST_IMAGES.parent / "annotations_dataverse/test_annotations.json"
VARIANTS = ("baseline", "four_views", "eight_views")


@torch.inference_mode()
def zoomed_members(image, router, cutoff, models, device, batch_size):
    """Run 256 px experts on narrower footprints and blend onto the native grid."""
    offset = (TILE_SIZE - ZOOM_TILE) // 2
    coords = [(COORDS[i][0] + offset, COORDS[i][1] + offset)
              for i in selected_indices(router, cutoff, image, device)]
    total = np.zeros((len(models), *image.shape), np.float32)
    weights = np.zeros(image.shape, np.float32)
    window = blend_window(ZOOM_TILE, STRIDE)
    for start in range(0, len(coords), batch_size):
        batch = coords[start:start + batch_size]
        patches = np.stack([cv2.resize(crop(image, coord, ZOOM_TILE), (TILE_SIZE, TILE_SIZE),
                                       interpolation=cv2.INTER_LINEAR) for coord in batch])
        _, logits = member_logits(models, patches, device)
        probabilities = three_view_probabilities(models, patches, device, logits.sigmoid()).cpu().numpy()
        for coord, probabilities_per_model in zip(batch, probabilities, strict=True):
            resized = np.stack([cv2.resize(p, (ZOOM_TILE, ZOOM_TILE), interpolation=cv2.INTER_AREA)
                                for p in probabilities_per_model])
            crop(total, coord, ZOOM_TILE)[:] += resized * window
            crop(weights, coord, ZOOM_TILE)[:] += window
    return np.divide(total, weights, out=total, where=weights > 0)


def probability_pair(model, image):
    # Share a single SPINE preprocessing pass across the two expert tile scales.
    native_predict = spine_nightmare.predict_members
    zoomed = {}

    def both_scales(image, router, cutoff, models, device, batch_size):
        native = native_predict(image, router, cutoff, models, device, batch_size)
        zoom = zoomed_members(image, router, cutoff, models, device, batch_size)
        zoomed.update((id(member), mask) for member, mask in zip(models, zoom, strict=True))
        return native

    with patch.object(spine_nightmare, "predict_members", both_scales):
        native = model.probability_maps(image)
    return native, np.stack([zoomed[id(member)] for member in model.models])


def flip(image, view):
    vertical, horizontal = view
    return image[::(-1 if vertical else 1), ::(-1 if horizontal else 1)]


def selected_masks(model, image, probabilities):
    ranked = model.ranked_frame(image, probabilities)
    scores = {id(candidate): float(utility)
              for candidate, utility in zip(ranked.candidates, ranked.utility, strict=True)}
    return [(scores[id(candidate)], mask) for mask, candidate in ranked.select(**model.selector)]


def aligned_view(selected, view, device):
    if not selected:
        return None
    masks = np.stack([flip(rle.decode(mask), view) for _, mask in selected])
    return (torch.as_tensor(masks, dtype=torch.bool, device=device),
            torch.tensor([utility for utility, _ in selected], dtype=torch.float32, device=device))


def predict_frame(model, gray):
    import filament_tta as voting

    native_views, zoom_views = [], []
    baseline = []
    for view in VIEWS:
        image = np.ascontiguousarray(flip(gray, view))
        native, zoom = probability_pair(model, image)
        selected = selected_masks(model, image, native)
        if not any(view):
            baseline = [mask["counts"].decode("ascii") for _, mask in selected]
        native_views.append(aligned_view(selected, view, model.device))
        zoom_views.append(aligned_view(selected_masks(model, image, zoom), view, model.device))
    return dict(
        baseline=baseline,
        four_views=voting.paint(voting.clusters_of(native_views), True, *gray.shape),
        eight_views=voting.paint(voting.clusters_of(native_views + zoom_views), True, *gray.shape),
    )


def summarize(records, truth, output, filename):
    def mask(counts):
        return dict(size=[IMAGE_SIZE, IMAGE_SIZE], counts=counts.encode("ascii"))

    selected_truth = {name: truth[name] for name in records}
    baseline = {name: [mask(counts) for counts in result["baseline"]] for name, result in records.items()}
    budget = sum(map(len, baseline.values()))
    summary = {"baseline": dict(score(baseline, selected_truth), predictions=budget)}
    for variant in VARIANTS[1:]:
        candidates = sorted((value, name, index, counts)
                            for name, result in records.items()
                            for index, (value, counts) in enumerate(result[variant]))
        chosen = candidates[-budget:] if budget else []
        predicted = {name: [] for name in records}
        for _, name, _, counts in chosen:
            predicted[name].append(mask(counts))
        summary[variant] = dict(score(predicted, selected_truth), predictions=len(chosen))
    write_json(output / f"{filename}.json",
               dict(frames=len(records), metric=METRIC, detection_budget=budget, variants=summary))
    with (output / f"{filename}.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = ("pq", "tp", "fp", "fn", "predictions")
        writer = csv.writer(handle)
        writer.writerow(["variant", *fields, "frames"])
        for variant, metrics in summary.items():
            writer.writerow([variant, *(metrics[key] for key in fields), len(records)])
    print(f"{filename}: {len(records)} frames, " +
          ", ".join(f"{name} PQ {row['pq']:.6f}" for name, row in summary.items()), flush=True)


def run(smoke):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Nightmare view voting")
    paths = list_images(TEST_IMAGES)
    if len(paths) != 180:
        raise ValueError(f"Expected 180 MAGFiLO test images, found {len(paths)}")
    pilot = paths[::15]
    pilot_names = {path.name for path in pilot}
    paths = pilot[:1] if smoke else pilot + [path for path in paths if path.name not in pilot_names]
    truth = ground_truth(read_json(ANNOTATIONS), [path.name for path in paths])
    output = HERE / "runtime/nightmare_view_voting"
    model = NightmarePredictor(device="cuda").standalone
    active = read_json(NIGHTMARE / "active_inference.json")
    weights = [*model.checkpoint_paths.values(), spine_nightmare.DEFAULT_CHECKPOINT,
               NIGHTMARE / active["spine_ranker"] / "ranker.pth",
               NIGHTMARE / active["run_dir"] / "router.pth"]
    manifest = dict(active=active, weights={p.relative_to(ROOT).as_posix(): sha256(p) for p in weights},
                    annotations=sha256(ANNOTATIONS), zoom_tile=ZOOM_TILE)
    manifest_path = output / "manifest.json"
    if manifest_path.exists() and read_json(manifest_path) != manifest:
        raise ValueError("The saved cache uses different model or evaluation settings")
    write_json(manifest_path, manifest)

    start = time.monotonic()
    records = {}
    for index, path in enumerate(paths, 1):
        frame_path = output / "predictions" / f"{path.stem}.json"
        records[path.name] = cached_prediction(frame_path, lambda: predict_frame(model, load_gray(path)))
        masks = records[path.name]
        print(f"{index}/{len(paths)} {path.name}: " +
              ", ".join(f"{name}={len(masks[name])}" for name in VARIANTS) +
              f" ({time.monotonic()-start:.1f}s elapsed)", flush=True)
        if index == len(pilot):
            summarize(records, truth, output, "pilot")
        if index == len(paths):
            summarize(records, truth, output, "smoke" if smoke else "comparison")
    print("Nightmare view voting complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args().smoke)
