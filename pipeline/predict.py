"""Seed/body inference: selected + centered 256 tiles, three-view TTA, Hann blending.

CLAHE dark components select the largest 2% by count after rejecting regions
whose max(x span, y span) exceeds 300 px to choose base crops. Raw grayscale
base and added seed-centered crops reach the U-Net. Original, horizontal-flip and vertical-flip
probabilities are aligned and averaged. Unselected tiles remain zero; overlapping
selected tiles are blended with an edge-fading window. By default, up to 32
extra crops center independent strong dark seeds and their weaker body support.
Both selector routes keep >=100px components and smaller neighbors within 12px.
All original and added crops receive positive Hann weights, including stride 256.
``inference_mode='grid'`` disables centered crops; disable cleanup for legacy selection.

Instances: threshold, supported low-threshold bridges, optional closing, area filtering.
Tune postprocessing against the new inference mode with ``pipeline.evaluate``.

    python -m pipeline.predict --checkpoint runs/unet32_tiles256/best_model.pth --out submission.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm.auto import tqdm

from pipeline.components import (DEFAULT_COMPONENT_FILTER, select_component_mask, seed_regions,
                                 centered_seed_coords, select_inference_mask, filter_small_components, restrict_groups)
from pipeline.bridge_postprocessing import bridged_binary, filtered_labels
from pipeline.inference_settings import (DEFAULT_COMPONENT_SELECTION, DEFAULT_BRIDGE,
                                         LEGACY_COMPONENT_SELECTION, adaptive_settings, bridge_settings,
                                         component_selection_settings, small_mask_settings)
from pipeline.data import OUTPUT_ROOT, TEST_IMAGES, TILE_SIZE, data_fraction, fraction_subset, list_images, load_gray
from pipeline.models import load_checkpoint
from pipeline.submission import mask_to_counts, validate_submission, write_submission

DEFAULT_POSTPROCESS = {"threshold": 0.65, "min_area": 475, "close_px": 0,
                       "bridge": dict(DEFAULT_BRIDGE)}
DEFAULT_INFERENCE_MODE = "seeded"
DEFAULT_SEED_BUDGET = 32


def tile_starts(size: int, tile: int, stride: int) -> list[int]:
    if tile <= 0 or not 0 < stride <= tile:
        raise ValueError("tile must be positive and stride must be in [1, tile]")
    if size < tile:
        raise ValueError(f"image side {size} is smaller than tile {tile}")
    starts = list(range(0, size - tile + 1, stride))
    if starts[-1] != size - tile:
        starts.append(size - tile)  # last tile flush with the border
    return starts


def blend_window(tile: int, stride: int) -> np.ndarray:
    if stride >= tile:
        return np.ones((tile, tile), dtype=np.float32)
    ramp = np.maximum(np.hanning(tile), 1e-3).astype(np.float32)  # >0 so border pixels keep a weight
    return np.outer(ramp, ramp)


def selected_tile_coords(candidate_mask: np.ndarray, tile=TILE_SIZE, stride=TILE_SIZE):
    """Every grid tile containing at least one selected component pixel, once."""
    height, width = candidate_mask.shape
    return [(y, x) for y in tile_starts(height, tile, stride)
            for x in tile_starts(width, tile, stride)
            if candidate_mask[y:y + tile, x:x + tile].any()]


def inference_tile_coords(image, candidate_mask=None, component_filter=None, tile=TILE_SIZE,
                          stride=TILE_SIZE, inference_mode=DEFAULT_INFERENCE_MODE,
                          seed_budget=DEFAULT_SEED_BUDGET, component_selection=None):
    """Plan crops from pixels only; shared by scoring coverage and submission.

    An explicit candidate_mask overrides the base selection. Seeded mode can
    still add independently selected centered crops; use grid for an exact mask override.
    """
    if inference_mode not in ("seeded", "grid") or seed_budget < 0:
        raise ValueError("inference_mode must be seeded/grid and seed_budget nonnegative")
    cleanup = component_selection_settings(component_selection)
    if candidate_mask is None:
        candidate_mask = select_inference_mask(image, component_filter, cleanup)
    candidate_mask = np.asarray(candidate_mask, dtype=bool)
    if candidate_mask.shape != image.shape:
        raise ValueError("candidate_mask must have the same shape as image")
    coords = selected_tile_coords(candidate_mask, tile, stride)
    if inference_mode == "seeded" and seed_budget:
        strong, _, groups = seed_regions(image)
        if cleanup['enabled']:
            strong, _ = filter_small_components(strong, cleanup['min_area'], cleanup['neighbor_gap'])
            groups = restrict_groups(groups, strong)
        coords += centered_seed_coords(image.shape, groups, coords, seed_budget, tile)
    return coords


@torch.inference_mode()
def predict_probability(model, image: np.ndarray, device="cpu", tile=TILE_SIZE, stride=TILE_SIZE,
                        batch_size=4, tta=True, candidate_mask=None, component_filter=None,
                        inference_mode=DEFAULT_INFERENCE_MODE, seed_budget=DEFAULT_SEED_BUDGET,
                        component_selection=None, adaptive=None, *, return_coords=False):
    """Selected-tile probabilities stitched to the original shape (float32).

    ``tta=True`` averages exactly three aligned sigmoid predictions per tile.
    ``candidate_mask`` can supply a precomputed selection (also useful in tests).
    Zero is returned at every pixel not covered by a selected tile.
    Adaptive crops can extend the initial selection across straight tile cutoffs.
    """
    if image.ndim != 2 or batch_size <= 0:
        raise ValueError("image must be 2-D and batch_size must be positive")
    config = adaptive_settings(adaptive)
    coords = inference_tile_coords(image, candidate_mask, component_filter, tile, stride,
                                  inference_mode, seed_budget, component_selection)
    device = torch.device(device)
    height, width = image.shape
    total = np.zeros((height, width), dtype=np.float32)
    if not coords:
        return (total, coords) if return_coords else total
    model.eval()
    pixels = torch.tensor(image, dtype=torch.float32).div_(255.0)  # same scaling as CachedFilamentTileDataset
    window = blend_window(tile, max(1, tile//2) if config or inference_mode == "seeded" else stride)
    weight = np.zeros((height, width), dtype=np.float32)
    _accumulate_tiles(model, pixels, coords, device, window, total, weight, batch_size, tta)
    prob = np.divide(total, weight, out=np.zeros_like(total), where=weight > 0)
    if config is not None:
        total = prob * weight
        frontier = coords
        seen = set(coords)
        for _ in range(config['max_hops']):
            labels, _ = probability_to_labels(prob, config['trigger_threshold'], config['trigger_min_area'],
                                              bridge=config['trigger_bridge'])
            frontier = _shifted_coords(labels > 0, frontier, seen, tile, config['shift'], config['min_edge_run'])
            if not frontier:
                break
            _accumulate_tiles(model, pixels, frontier, device, window, total, weight, batch_size, tta)
            for y, x in frontier:
                crop = np.s_[y:y+tile, x:x+tile]
                np.divide(total[crop], weight[crop], out=prob[crop])
            seen.update(frontier)
            coords.extend(frontier)
    return (prob, coords) if return_coords else prob


def _accumulate_tiles(model, pixels, coords, device, window, total, weight, batch_size, tta):
    tile = window.shape[0]
    for i in range(0, len(coords), batch_size):
        chunk = coords[i:i + batch_size]
        batch = torch.stack([pixels[y:y + tile, x:x + tile] for y, x in chunk]).unsqueeze(1).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            probs = torch.sigmoid(model(batch).float())
            if tta:
                probs += torch.sigmoid(model(batch.flip(-1)).float()).flip(-1)
                probs += torch.sigmoid(model(batch.flip(-2)).float()).flip(-2)
                probs /= 3
        for (y, x), prob in zip(chunk, probs[:, 0].float().cpu().numpy()):
            total[y:y + tile, x:x + tile] += prob * window
            weight[y:y + tile, x:x + tile] += window


def _longest_run(edge):
    changes = np.diff(np.r_[False, edge, False].astype(np.int8))
    return (np.flatnonzero(changes == -1) - np.flatnonzero(changes == 1)).max(initial=0)


def _shifted_coords(foreground, coords, seen, tile, shift, min_run):
    """Request crops across straight cutoffs on interior edges of processed tiles."""
    height, width = foreground.shape
    wanted = set()
    for y, x in coords:
        ys, xs = [y], [x]
        bottom, right = y + tile, x + tile
        if y > 0 and _longest_run(foreground[y, x:right] & ~foreground[y-1, x:right]) >= min_run:
            ys.append(max(0, y-shift))
        if bottom < height and _longest_run(foreground[bottom-1, x:right] & ~foreground[bottom, x:right]) >= min_run:
            ys.append(min(height-tile, y+shift))
        if x > 0 and _longest_run(foreground[y:bottom, x] & ~foreground[y:bottom, x-1]) >= min_run:
            xs.append(max(0, x-shift))
        if right < width and _longest_run(foreground[y:bottom, right-1] & ~foreground[y:bottom, right]) >= min_run:
            xs.append(min(width-tile, x+shift))
        wanted.update((ny, nx) for ny in ys for nx in xs)
    return sorted(wanted - seen)


def component_means(prob, labels, areas):
    foreground = labels > 0
    return np.bincount(labels[foreground], weights=prob[foreground], minlength=len(areas)+1)[1:] / areas


def keep_components(areas, min_area, small_mask=None, means=None):
    keep = areas >= max(1, min_area)
    if small_mask is not None:
        keep |= (areas >= small_mask['min_area']) & (means >= small_mask['mean_confidence'])
    return keep


def probability_to_labels(prob: np.ndarray, threshold=0.5, min_area=0, close_px=0, bridge=None, small_mask=None):
    """Threshold -> supported bridges -> optional closing -> area filter."""
    small_mask = small_mask_settings(small_mask)
    binary = bridged_binary(prob, threshold, bridge)
    if small_mask is None or small_mask['min_area'] >= min_area:
        return binary_to_labels(binary, min_area, close_px)
    labels, areas = binary_to_labels(binary, small_mask['min_area'], close_px)
    keep = keep_components(areas, min_area, small_mask, component_means(prob, labels, areas))
    mapping = np.zeros(len(areas)+1, dtype=np.int32)
    mapping[np.flatnonzero(keep)+1] = np.arange(1, keep.sum()+1)
    return mapping[labels], areas[keep]


def binary_to_labels(binary, min_area=0, close_px=0):
    """Shared finishing steps for single predictions and cached bridge sweeps."""
    binary = binary.astype(np.uint8)
    if close_px:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * close_px + 1, 2 * close_px + 1))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    return filtered_labels(binary, max(min_area, 1))


def probability_to_instances(prob: np.ndarray, threshold=0.5, min_area=0, close_px=0, bridge=None,
                             small_mask=None) -> list[np.ndarray]:
    """Instances with optional bridging; omitted bridge retains historical API behavior."""
    labels, areas = probability_to_labels(prob, threshold, min_area, close_px, bridge, small_mask)
    return [labels == i for i in range(1, len(areas)+1)]


def predict_counts(model, paths, device, postprocess=DEFAULT_POSTPROCESS, stride=TILE_SIZE, tta=True,
                   component_filter=None, inference_mode=DEFAULT_INFERENCE_MODE,
                   seed_budget=DEFAULT_SEED_BUDGET, component_selection=None, batch_size=4, adaptive=None):
    """``{image_stem: [RLE counts, ...]}`` for every image path."""
    result = {}
    for path in tqdm(paths, desc="predict"):
        prob = predict_probability(model, load_gray(path), device, stride=stride, tta=tta, batch_size=batch_size,
                                   component_filter=component_filter, inference_mode=inference_mode,
                                   seed_budget=seed_budget, component_selection=component_selection, adaptive=adaptive)
        result[Path(path).stem] = [mask_to_counts(m) for m in probability_to_instances(prob, **postprocess)]
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--images", type=Path, default=TEST_IMAGES)
    p.add_argument("--out", type=Path, default=OUTPUT_ROOT / "submission.csv")
    p.add_argument("--data-fraction", type=data_fraction, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--proposal-preset", metavar="locked|PATH",
                   help="use the locked round-five detector and scorers, or load trained proposal weights")
    p.add_argument("--postprocess", type=Path,
                   help="JSON from pipeline.evaluate (threshold, min_area, close_px)")
    p.add_argument("--stride", type=int, help="defaults to saved validation stride, otherwise 256")
    p.add_argument("--batch-size", type=int, help="defaults to the saved validation batch size, otherwise 4")
    p.add_argument("--tta", action=argparse.BooleanOptionalAction, default=None,
                   help="three-view averaging (default: saved validation setting, otherwise enabled)")
    p.add_argument("--inference-mode", choices=("seeded", "grid"),
                   help="default: saved mode, otherwise seeded (original + up to 32 centered crops)")
    p.add_argument("--seed-budget", type=int, help="maximum added crops; default saved budget or 32")
    p.add_argument("--clean-components", action=argparse.BooleanOptionalAction, default=None,
                   help="override saved cleanup; revalidate PQ when changing inference settings")
    p.add_argument("--selection-min-area", type=int)
    p.add_argument("--selection-neighbor-gap", type=int)
    p.add_argument("--bridge", action=argparse.BooleanOptionalAction, default=None,
                   help="override saved bridging; revalidate PQ after changing this")
    args = p.parse_args(argv)
    if args.data_fraction == 0:
        print("Prediction skipped: data fraction is 0.")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.proposal_preset:
        overrides = ("postprocess", "stride", "batch_size", "tta", "inference_mode", "seed_budget",
                     "clean_components", "selection_min_area", "selection_neighbor_gap", "bridge")
        if any(getattr(args, name) is not None for name in overrides):
            p.error("--proposal-preset uses its own inference settings")
        from pipeline.proposals import load_proposal_preset, predict_proposal_counts

        paths = fraction_subset(list_images(args.images), args.data_fraction, args.seed)
        if not paths:
            p.error(f"no images in {args.images}")
        state = load_proposal_preset(device, args.checkpoint, args.proposal_preset)
        model, _ = load_checkpoint(args.checkpoint, device)
        predictions = predict_proposal_counts(model, paths, device, state)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        rows = write_submission(predictions, args.out)
        print(f"wrote {rows} rows to {args.out}; {validate_submission(args.out, [p.stem for p in paths])}")
        return
    model, _ = load_checkpoint(args.checkpoint, device)
    postprocess = dict(DEFAULT_POSTPROCESS)
    settings = {}
    if args.postprocess:
        settings = json.loads(args.postprocess.read_text())
        postprocess = {'threshold': .5, 'min_area': 0, 'close_px': 0, 'bridge': {'enabled': False}}
        postprocess.update({k: v for k, v in settings.items()
                            if k in DEFAULT_POSTPROCESS})
        # Old settings were tuned without either feature. Never silently upgrade them.
        postprocess['bridge'] = settings.get('bridge', {'enabled': False})
        if settings.get('small_mask') is not None:
            postprocess['small_mask'] = small_mask_settings(settings['small_mask'])
        if settings.get("tile_size", TILE_SIZE) != TILE_SIZE:
            raise ValueError("Re-run validation for the current 256-pixel pipeline")
    stride = args.stride if args.stride is not None else settings.get("stride", TILE_SIZE)
    tta = args.tta if args.tta is not None else settings.get("tta", True)
    inference_mode = args.inference_mode or settings.get("inference_mode", DEFAULT_INFERENCE_MODE)
    seed_budget = args.seed_budget if args.seed_budget is not None else settings.get("seed_budget", DEFAULT_SEED_BUDGET)
    component_filter = settings.get("component_filter", DEFAULT_COMPONENT_FILTER)
    cleanup = component_selection_settings(settings.get('component_selection',
                       LEGACY_COMPONENT_SELECTION if args.postprocess else DEFAULT_COMPONENT_SELECTION))
    for key, value in [('enabled', args.clean_components), ('min_area', args.selection_min_area),
                       ('neighbor_gap', args.selection_neighbor_gap)]:
        if value is not None:
            cleanup[key] = value
    cleanup = component_selection_settings(cleanup)
    if args.bridge is not None:
        postprocess['bridge'] = {**postprocess['bridge'], 'enabled': args.bridge}
    postprocess['bridge'] = bridge_settings(postprocess['bridge'], postprocess['threshold'])
    if component_filter.get("top_percent") != DEFAULT_COMPONENT_FILTER["top_percent"]:
        raise ValueError("Re-run validation with the current top-2% component filter before submission.")
    paths = fraction_subset(list_images(args.images), args.data_fraction, args.seed)
    predictions = predict_counts(model, paths, device, postprocess, stride, tta, component_filter,
                                 inference_mode=inference_mode, seed_budget=seed_budget,
                                 component_selection=cleanup,
                                 batch_size=args.batch_size if args.batch_size is not None else settings.get('batch_size', 4),
                                 adaptive=adaptive_settings(settings.get('adaptive')))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows = write_submission(predictions, args.out)
    summary = validate_submission(args.out, [path.stem for path in paths])
    print(f"wrote {rows} rows to {args.out} with {postprocess}; {summary}")


if __name__ == "__main__":
    main()
