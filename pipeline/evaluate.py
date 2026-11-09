"""Local leaderboard metric and post-processing tuning on the validation files.

Panoptic Quality as on the Kaggle "Leaderboard Ranking" section:

    PQ = sum of IoU over matched pairs / (|TP| + 0.5 |FP| + 0.5 |FN|),  match = IoU > 0.5

Every pair above 0.5 counts as a TP, including multiple qualifying partners.
Predictions for a file are scored against every annotator drawing of that file
separately and TP/FP/FN/IoU are pooled over all nonempty drawings, matching the
organisers' supplied CSV-based self-evaluation notebook. A prediction/GT is
FP/FN only if it has no qualifying partner. Float32 overlaps and zero PQ for
a zero denominator reproduce the notebook. Empty drawings are absent from
its GT CSV and are omitted from instance evaluation here as well.

Also reported for the rubric: matched IoU distributions, precision/recall,
and one-to-many / many-to-one counts. A predicted and a ground-truth segment are
"related" when they have any positive overlap, as in the notebook diagnostics.
SQ/RQ and instance precision/recall are supplementary pair-count summaries;
with overlapping instances they need not have conventional one-to-one meaning.

    python -m pipeline.evaluate --checkpoint runs/unet32_tiles256/best_model.pth
writes sweep.csv, best_postprocess.json and matched_ious.csv next to the checkpoint.
"""

from __future__ import annotations

import argparse
import itertools
import json
import tempfile
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pycocotools import mask as mask_utils
from tqdm.auto import tqdm

from pipeline.components import DEFAULT_COMPONENT_FILTER, select_inference_mask
from pipeline.inference_settings import (DEFAULT_BRIDGE,
                                         adaptive_settings, bridge_settings, component_selection_settings,
                                         small_mask_settings)
from pipeline.bridge_postprocessing import bridge_variants
from pipeline.data import (
    IMAGE_SIZE,
    TRAIN_IMAGES,
    annotations_by_drawing,
    drawings_by_file,
    data_fraction,
    fraction_subset,
    load_coco,
    load_gray,
    load_or_make_split,
)
from pipeline.models import load_checkpoint
from pipeline.predict import (TILE_SIZE, predict_probability, probability_to_instances, binary_to_labels,
                              component_means, keep_components, DEFAULT_INFERENCE_MODE, DEFAULT_SEED_BUDGET)

IOU_THRESHOLD = 0.5
METRIC = "organizer_notebook_all_pairs_iou_gt_0.5_float32_v1"


def encode(mask: np.ndarray) -> dict:
    return mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))


def ground_truth(coco: dict, files) -> dict[str, list[list[dict]]]:
    """file -> one list of filament RLEs per annotator drawing (rasterised like pycocotools annToMask)."""
    by_file, anns = drawings_by_file(coco), annotations_by_drawing(coco)
    return {
        name: [
            [mask_utils.merge(mask_utils.frPyObjects(a["segmentation"], IMAGE_SIZE, IMAGE_SIZE))
             for a in anns.get(image_id, [])]
            for image_id in by_file[name]
        ]
        for name in files
    }


def overlap_ious(inter, area_p, area_g):
    """Float32 IoU matrix, with prediction rows and ground-truth columns."""
    inter = np.asarray(inter, dtype=np.float32)
    total = np.asarray(area_p, dtype=np.float32)[:, None] + np.asarray(area_g, dtype=np.float32)[None, :]
    union = total - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union != 0)


def overlap_scores(inter, area_p, area_g):
    """Compatibility for archived experiments that requested both overlap scores."""
    inter = np.asarray(inter, dtype=np.float32)
    total = np.asarray(area_p, dtype=np.float32)[:, None] + np.asarray(area_g, dtype=np.float32)[None, :]
    dices = np.divide(2 * inter, total, out=np.zeros_like(inter), where=total != 0)
    return overlap_ious(inter, area_p, area_g), dices


def score_overlaps(ious, dices=None):
    """Organizer all-pairs matching, with GT-major ordering as in its tensors."""
    hit = ious > IOU_THRESHOLD
    related = ious > 0
    result = dict(tp=int(hit.sum()), fp=int((hit.sum(axis=1) == 0).sum()),
                fn=int((hit.sum(axis=0) == 0).sum()),
                ious=ious.T[hit.T].astype(float).tolist(),
                one_to_many=int((related.sum(axis=0) >= 2).sum()),
                many_to_one=int((related.sum(axis=1) >= 2).sum()))
    if dices is not None:
        result['dices'] = dices.T[hit.T].astype(float).tolist()
    return result


def rle_areas(rles: list[dict]) -> np.ndarray:
    # pycocotools' area() overflows a uint8 counter past 255 masks per call, so measure in chunks.
    return np.concatenate([np.asarray(mask_utils.area(rles[i:i + 255]), dtype=np.float64)
                           for i in range(0, len(rles), 255)])


def score_drawing(gt: list[dict], pred: list[dict]) -> dict:
    """Score one nonempty annotator entry; empty GT entries are absent in CSV."""
    if not gt:
        return dict(tp=0, fp=0, fn=0, ious=[], one_to_many=0, many_to_one=0)
    if not pred:
        return dict(tp=0, fp=0, fn=len(gt), ious=[], one_to_many=0, many_to_one=0)
    ious = np.asarray(mask_utils.iou(pred, gt, [0] * len(gt)), dtype=np.float64).reshape(len(pred), len(gt))
    area_p = rle_areas(pred)
    area_g = rle_areas(gt)
    # Recover exact integer intersections before reproducing float32 tensor math.
    inter = np.rint(ious * (area_p[:, None] + area_g[None, :]) / (1 + ious))
    return score_overlaps(overlap_ious(inter, area_p, area_g))


def score(predictions: dict[str, list[dict]], gt: dict[str, list[list[dict]]]) -> dict:
    """Pooled organizer metrics over nonempty drawings of every file in ``gt``."""
    tp = fp = fn = one_to_many = many_to_one = 0
    ious: list[float] = []
    for name, drawings in gt.items():
        for drawing in drawings:
            result = score_drawing(drawing, predictions.get(name, []))
            tp, fp, fn = tp + result["tp"], fp + result["fp"], fn + result["fn"]
            one_to_many += result["one_to_many"]
            many_to_one += result["many_to_one"]
            ious += result["ious"]
    denominator = tp + 0.5 * fp + 0.5 * fn
    return {
        "pq": sum(ious) / denominator if denominator else 0.0,
        "sq": float(np.mean(ious)) if ious else 0.0,
        "rq": tp / denominator if denominator else 0.0,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "tp": tp, "fp": fp, "fn": fn,
        "one_to_many": one_to_many, "many_to_one": many_to_one,
        "matched_ious": ious,
    }


def sweep(prob_maps, gt, thresholds, min_areas, close_pxs, bridges=None, small_masks=None):
    """Joint organizer PQ sweep; bridge before filtering, all qualifying pairs.

    A missing bridges argument preserves historical callers. CLI evaluation
    supplies disabled and enabled bridge candidates, including the tested preset.
    Labels/intersections are reused over all area cutoffs; no full-frame RLE
    encoding is needed for each candidate. The winner uses the reference scorer.
    """
    bridges = [None] if bridges is None else bridges
    configs = []
    for threshold in thresholds:
        for close in close_pxs:
            seen = set()
            for bridge in bridges:
                if bridge is not None and bridge.get('enabled', True) and bridge.get('low_threshold', .3) >= threshold:
                    continue
                config = bridge_settings(bridge, threshold)
                key = tuple(config.items())
                if key not in seen:
                    configs.append((threshold, close, config))
                    seen.add(key)
    if not configs or not min_areas:
        raise ValueError('Sweep requires valid thresholds, bridge settings and area cutoffs')
    rescue_options = [small_mask_settings(mask) for mask in (small_masks or [])]
    area_rules = [(area, None) for area in min_areas]
    area_rules += [(area, mask) for area in min_areas for mask in rescue_options if mask['min_area'] < area]
    totals = np.zeros((len(configs), len(area_rules), 6))
    groups = {}
    for i, (threshold, close, bridge) in enumerate(configs):
        groups.setdefault((threshold, close), []).append((i, bridge))
    for name, drawings in tqdm(gt.items(), desc='PQ postprocessing sweep'):
        pixels = [[np.flatnonzero(mask_utils.decode(rle).ravel()) for rle in drawing] for drawing in drawings]
        def variants():
            for (threshold, close), group in groups.items():
                masks = bridge_variants(prob_maps[name], threshold, [config for _,config in group])
                for (i, _), binary in zip(group, masks):
                    yield i, binary, close
        for i, binary, close in variants():
            labels, areas = binary_to_labels(binary, 1, close)
            means = component_means(prob_maps[name], labels, areas) if rescue_options else None
            keeps = [keep_components(areas, area, rescue, means) for area, rescue in area_rules]
            flat = labels.ravel()
            for drawing in pixels:
                if not drawing:
                    continue  # No annotator-image entry exists in organizer GT CSV.
                gt_areas = np.array([len(p) for p in drawing])
                inter = np.stack([np.bincount(flat[p], minlength=len(areas)+1)[1:]
                                  for p in drawing], axis=1)
                ious = overlap_ious(inter, areas, gt_areas)
                for j, keep in enumerate(keeps):
                    result = score_overlaps(ious[keep])
                    totals[i, j] += (result['tp'], result['fp'], result['fn'], sum(result['ious']),
                                      result['one_to_many'], result['many_to_one'])
    rows = []
    for i, (threshold, close, bridge) in enumerate(configs):
        for (area, rescue), (tp, fp, fn, si, one, many) in zip(area_rules, totals[i]):
            denom = tp+.5*fp+.5*fn
            rows.append(dict(threshold=threshold, close_px=close, min_area=area,
                         small_mask_enabled=rescue is not None,
                         small_min_area=rescue['min_area'] if rescue else area,
                         small_mean_confidence=rescue['mean_confidence'] if rescue else 0.,
                         **{'bridge_'+k: v for k,v in bridge.items()},
                         metric=METRIC,
                         pq=si/denom if denom else 0., sq=si/tp if tp else 0.,
                         rq=tp/denom if denom else 0.,
                         precision=tp/(tp+fp) if tp+fp else 0., recall=tp/(tp+fn) if tp+fn else 0.,
                         tp=int(tp), fp=int(fp), fn=int(fn), one_to_many=int(one), many_to_one=int(many)))
    # Stable ties prefer no bridges, smaller closing, and less aggressive gap sizes.
    return pd.DataFrame(rows).sort_values(['pq', 'small_mask_enabled', 'bridge_enabled', 'close_px', 'bridge_max_gap'],
                                          ascending=[False, True, True, True, True], kind='stable', ignore_index=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--proposal-preset", metavar="locked|PATH",
                   help="evaluate learned proposal inference on the fixed confirmation cohort")
    p.add_argument("--out-dir", type=Path, help="defaults to the checkpoint's folder")
    p.add_argument("--max-files", type=int, help="evaluate on the first N validation files only")
    p.add_argument("--data-fraction", type=data_fraction, default=1.0)
    p.add_argument("--seed", type=int, default=42, help="file subset seed (match training)")
    p.add_argument("--thresholds", type=float, nargs="+", default=[0.55, 0.6, 0.65, 0.7, 0.75, 0.8])
    p.add_argument("--min-areas", type=int, nargs="+", default=[150, 200, 250, 400, 475, 550, 650])
    p.add_argument("--close-px", type=int, nargs="+", default=[0])
    p.add_argument("--adaptive-crops", action=argparse.BooleanOptionalAction, default=True,
                   help="compare adaptive 64-pixel shifts with the original crop plan")
    p.add_argument("--small-mask-rescue", action=argparse.BooleanOptionalAction, default=True,
                   help="include confidence-gated small components in the PQ sweep")
    p.add_argument("--small-min-areas", type=int, nargs="+", default=[100, 200])
    p.add_argument("--small-confidences", type=float, nargs="+", default=[.95, .98])
    p.add_argument("--clean-components", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--selection-min-area", type=int, default=100)
    p.add_argument("--selection-neighbor-gap", type=int, default=12)
    p.add_argument("--bridge", action=argparse.BooleanOptionalAction, default=True,
                   help="include supported bridges in the PQ sweep alongside a no-bridge control")
    p.add_argument("--bridge-low-thresholds", type=float, nargs='+', default=[.25, .3, .4])
    p.add_argument("--bridge-max-gaps", type=int, nargs='+', default=[8, 12, 24])
    p.add_argument("--bridge-seed-min-areas", type=int, nargs='+', default=[100])
    p.add_argument("--bridge-radii", type=int, nargs='+', default=[2])
    p.add_argument("--bridge-path-box-margin", type=int, default=20)
    p.add_argument("--stride", type=int, default=TILE_SIZE)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--inference-mode", choices=("seeded", "grid"), default=DEFAULT_INFERENCE_MODE)
    p.add_argument("--seed-budget", type=int, default=DEFAULT_SEED_BUDGET)
    p.add_argument("--examples", type=int, default=3, help="maximum examples in each best/average/worst gallery")
    p.add_argument("--tta", action=argparse.BooleanOptionalAction, default=True,
                   help="average original, horizontal-flip and vertical-flip predictions (default: enabled)")
    args = p.parse_args(argv)
    if args.data_fraction == 0:
        print("Validation skipped: data fraction is 0.")
        return
    if args.proposal_preset:
        from pipeline.proposals import evaluate_proposals

        evaluate_proposals(args.checkpoint, args.proposal_preset, args.out_dir or args.checkpoint.parent,
                           args.data_fraction, args.seed, args.max_files)
        return
    cleanup = component_selection_settings(dict(enabled=args.clean_components,
                min_area=args.selection_min_area, neighbor_gap=args.selection_neighbor_gap))
    bridges = [bridge_settings(None)]
    if args.bridge:
        for low, gap, seed_area, radius in itertools.product(args.bridge_low_thresholds, args.bridge_max_gaps,
                                                            args.bridge_seed_min_areas, args.bridge_radii):
            candidate = dict(enabled=True, low_threshold=low, max_gap=gap, seed_min_area=seed_area,
                             bridge_radius=radius, path_box_margin=args.bridge_path_box_margin)
            # Validate even candidates skipped for a low prediction threshold.
            bridge_settings(candidate, 1.)
            bridges.append(candidate)
    adaptive_configs = [None, adaptive_settings({})] if args.adaptive_crops else [None]
    small_masks = ([dict(min_area=area, mean_confidence=confidence)
                    for area, confidence in itertools.product(args.small_min_areas, args.small_confidences)]
                   if args.small_mask_rescue else [])
    small_masks = [small_mask_settings(mask) for mask in small_masks]
    out_dir = args.out_dir or args.checkpoint.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = load_checkpoint(args.checkpoint, device)
    coco = load_coco()
    files = fraction_subset(load_or_make_split(coco)["val"], args.data_fraction, args.seed)[: args.max_files]
    if not files:
        print("Validation skipped: no selected validation files.")
        return
    gt = ground_truth(coco, files)
    # Native float32 maps stay on temporary disk rather than retaining every
    # 2048x2048 frame in Kaggle RAM. Close mappings before removing the directory.
    with tempfile.TemporaryDirectory(prefix="filament_validation_") as temporary, ExitStack() as resources:
        maps_by_mode = {bool(config): {} for config in adaptive_configs}
        selection_by_mode = {bool(config): {} for config in adaptive_configs}
        for name in tqdm(files, desc="validation probabilities"):
            image = load_gray(TRAIN_IMAGES / name)
            candidate = select_inference_mask(image, DEFAULT_COMPONENT_FILTER, cleanup)
            for config in adaptive_configs:
                enabled = bool(config)
                prob_maps = maps_by_mode[enabled]
                prob, coords = predict_probability(model, image, device, stride=args.stride,
                                                   batch_size=args.batch_size, tta=args.tta,
                                                   candidate_mask=candidate, inference_mode=args.inference_mode,
                                                   seed_budget=args.seed_budget, component_selection=cleanup,
                                                   adaptive=config, return_coords=True)
                coverage = np.zeros_like(candidate)
                for y, x in coords:
                    coverage[y:y + TILE_SIZE, x:x + TILE_SIZE] = True
                selection_by_mode[enabled][name] = {"coords": coords, "coverage": encode(coverage)}
                probability_path = Path(temporary) / f"{int(enabled)}_{len(prob_maps):06d}.npy"
                np.save(probability_path, prob)
                prob_maps[name] = np.load(probability_path, mmap_mode="r")
                resources.callback(prob_maps[name]._mmap.close)

        tables = [sweep(maps, gt, args.thresholds, args.min_areas, args.close_px, bridges, small_masks)
                  .assign(adaptive_crops=enabled) for enabled, maps in maps_by_mode.items()]
        table = pd.concat(tables, ignore_index=True).sort_values(['pq', 'adaptive_crops'],
                    ascending=[False, True], kind='stable', ignore_index=True)
        table['selection_enabled'] = cleanup['enabled']
        table['selection_min_area'] = cleanup['min_area']
        table['selection_neighbor_gap'] = cleanup['neighbor_gap']
        table.to_csv(out_dir / "sweep.csv", index=False)
        best = table.iloc[0]
        enabled = bool(best.adaptive_crops)
        prob_maps, selection = maps_by_mode[enabled], selection_by_mode[enabled]
        small_mask = (dict(min_area=int(best.small_min_area), mean_confidence=float(best.small_mean_confidence))
                      if best.small_mask_enabled else None)
        selected_bridge = {key: best['bridge_'+key] for key in DEFAULT_BRIDGE}
        selected_bridge['enabled'] = bool(selected_bridge['enabled'])
        postprocess = {"threshold": float(best.threshold), "min_area": int(best.min_area),
                       "close_px": int(best.close_px), "val_pq": float(best.pq), "val_files": len(files),
                       "stride": args.stride, "tta": args.tta, "tile_size": TILE_SIZE,
                       "component_filter": dict(DEFAULT_COMPONENT_FILTER),
                       "component_selection": cleanup,
                       "bridge": bridge_settings(selected_bridge, float(best.threshold)),
                       "small_mask": small_mask, "adaptive": adaptive_configs[-1] if enabled else None,
                       "inference_schema_version": 3,
                       "metric": METRIC,
                       "inference_mode": args.inference_mode, "seed_budget": args.seed_budget,
                       "batch_size": args.batch_size,
                       "data_fraction": args.data_fraction, "seed": args.seed}
        preds = {name: [encode(m) for m in probability_to_instances(prob, postprocess["threshold"],
                                                                    postprocess["min_area"], postprocess["close_px"],
                                                                    bridge=postprocess['bridge'], small_mask=small_mask)]
                 for name, prob in prob_maps.items()}
        final = score(preds, gt)
        assert np.isclose(final['pq'], best.pq, atol=1e-12, rtol=0)
        assert all(final[key] == int(best[key]) for key in ['tp', 'fp', 'fn'])
        (out_dir / "best_postprocess.json").write_text(json.dumps(postprocess, indent=2))
        final['metric'] = METRIC
        pd.DataFrame({"iou": final.pop("matched_ious")}).to_csv(out_dir / "matched_ious.csv", index=False)
        (out_dir / "instance_metrics.json").write_text(json.dumps(final, indent=2))
        from pipeline.report import validation_diagnostics
        validation_diagnostics(prob_maps, gt, preds, postprocess, out_dir / "diagnostics", TRAIN_IMAGES,
                               selection=selection, examples=args.examples)
        print(table.head(10).to_string(index=False))
        print(json.dumps({**postprocess, **final}, indent=2))


if __name__ == "__main__":
    main()
