"""Local leaderboard metric and post-processing tuning on the validation files.

Panoptic Quality as on the Kaggle "Leaderboard Ranking" section:

    PQ = sum of IoU over matched pairs / (|TP| + 0.5 |FP| + 0.5 |FN|),  match = IoU > 0.5

Above 0.5 a match is unique, so greedy matching by descending IoU is exact.
Predictions for a file are scored against every annotator drawing of that file
separately and TP/FP/FN/IoU are pooled over all drawings (as described for the
organisers' self-evaluation notebook; verify against
kaggle.com/code/azimahmadzadeh/self-evaluation-notebook).

Also reported for the rubric: matched IoU/Dice distributions, precision/recall,
and one-to-many / many-to-one counts. A predicted and a ground-truth segment are
"related" when their intersection covers at least half of the smaller one (our
definition until the organisers' is checked).

    python -m pipeline.evaluate --checkpoint runs/unet32_tiles256/best_model.pth
writes sweep.csv, best_postprocess.json and matched_ious.csv next to the checkpoint.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pycocotools import mask as mask_utils
from tqdm.auto import tqdm

from pipeline.components import DEFAULT_COMPONENT_FILTER, select_component_mask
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
from pipeline.predict import (TILE_SIZE, predict_probability, probability_to_instances,
                              inference_tile_coords, DEFAULT_INFERENCE_MODE, DEFAULT_SEED_BUDGET)

IOU_THRESHOLD = 0.5
RELATION_OVERLAP = 0.5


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


def score_drawing(gt: list[dict], pred: list[dict]) -> dict:
    out = {"tp": 0, "fp": len(pred), "fn": len(gt), "ious": [], "one_to_many": 0, "many_to_one": 0}
    if not gt or not pred:
        return out
    ious = np.asarray(mask_utils.iou(pred, gt, [0] * len(gt)), dtype=np.float64).reshape(len(pred), len(gt))
    used_p, used_g = set(), set()
    for p, g in sorted(zip(*np.nonzero(ious > IOU_THRESHOLD)), key=lambda pg: -ious[pg]):
        if p not in used_p and g not in used_g:
            used_p.add(p)
            used_g.add(g)
            out["ious"].append(float(ious[p, g]))
    out["tp"] = len(out["ious"])
    out["fp"] -= out["tp"]
    out["fn"] -= out["tp"]
    # intersection recovered from IoU: |A n B| = IoU * (|A| + |B|) / (1 + IoU)
    area_p = np.asarray(mask_utils.area(pred), dtype=np.float64)[:, None]
    area_g = np.asarray(mask_utils.area(gt), dtype=np.float64)[None, :]
    inter = ious * (area_p + area_g) / (1 + ious)
    related = inter >= RELATION_OVERLAP * np.minimum(area_p, area_g)
    out["one_to_many"] = int((related.sum(axis=0) >= 2).sum())
    out["many_to_one"] = int((related.sum(axis=1) >= 2).sum())
    return out


def score(predictions: dict[str, list[dict]], gt: dict[str, list[list[dict]]]) -> dict:
    """Pooled metrics over every drawing of every file in ``gt``."""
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
        "pq": sum(ious) / denominator if denominator else 1.0,
        "sq": float(np.mean(ious)) if ious else 0.0,
        "rq": tp / denominator if denominator else 1.0,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "matched_dice_mean": float(np.mean([2 * i / (1 + i) for i in ious])) if ious else 0.0,
        "tp": tp, "fp": fp, "fn": fn,
        "one_to_many": one_to_many, "many_to_one": many_to_one,
        "matched_ious": ious,
    }


def sweep(prob_maps: dict[str, np.ndarray], gt, thresholds, min_areas, close_pxs) -> pd.DataFrame:
    """Score every post-processing combination; components are extracted once per (threshold, close)."""
    rows = []
    for threshold in thresholds:
        for close_px in close_pxs:
            encoded = {}
            for name, prob in prob_maps.items():
                masks = probability_to_instances(prob, threshold, min(min_areas), close_px)
                encoded[name] = [(int(m.sum()), encode(m)) for m in masks]
            for min_area in min_areas:
                preds = {n: [r for a, r in items if a >= min_area] for n, items in encoded.items()}
                result = score(preds, gt)
                result.pop("matched_ious")
                rows.append({"threshold": threshold, "close_px": close_px, "min_area": min_area, **result})
    return pd.DataFrame(rows).sort_values("pq", ascending=False, ignore_index=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, help="defaults to the checkpoint's folder")
    p.add_argument("--max-files", type=int, help="evaluate on the first N validation files only")
    p.add_argument("--data-fraction", type=data_fraction, default=1.0)
    p.add_argument("--seed", type=int, default=42, help="file subset seed (match training)")
    p.add_argument("--thresholds", type=float, nargs="+", default=[0.3, 0.4, 0.5, 0.6, 0.7])
    p.add_argument("--min-areas", type=int, nargs="+", default=[25, 50, 100, 200, 400, 800])
    p.add_argument("--close-px", type=int, nargs="+", default=[0, 2])
    p.add_argument("--stride", type=int, default=TILE_SIZE)
    p.add_argument("--inference-mode", choices=("seeded", "grid"), default=DEFAULT_INFERENCE_MODE)
    p.add_argument("--seed-budget", type=int, default=DEFAULT_SEED_BUDGET)
    p.add_argument("--examples", type=int, default=3, help="maximum examples in each best/average/worst gallery")
    p.add_argument("--tta", action=argparse.BooleanOptionalAction, default=True,
                   help="average original, horizontal-flip and vertical-flip predictions (default: enabled)")
    args = p.parse_args(argv)
    if args.data_fraction == 0:
        print("Validation skipped: data fraction is 0.")
        return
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
        prob_maps, selection = {}, {}
        for name in tqdm(files, desc="validation probabilities"):
            image = load_gray(TRAIN_IMAGES / name)
            candidate = select_component_mask(image, **DEFAULT_COMPONENT_FILTER)
            coords = inference_tile_coords(image, candidate, stride=args.stride,
                                          inference_mode=args.inference_mode, seed_budget=args.seed_budget)
            coverage = np.zeros_like(candidate)
            for y, x in coords:
                coverage[y:y + TILE_SIZE, x:x + TILE_SIZE] = True
            selection[name] = {"coords": coords, "coverage": encode(coverage)}
            # Preserve inference precision: float16 storage can move values across
            # the threshold and disagree with submission's float32 probabilities.
            probability_path = Path(temporary) / f"{len(prob_maps):06d}.npy"
            np.save(probability_path, predict_probability(model, image, device, stride=args.stride,
                                                           tta=args.tta, candidate_mask=candidate,
                                                           inference_mode=args.inference_mode,
                                                           seed_budget=args.seed_budget))
            prob_maps[name] = np.load(probability_path, mmap_mode="r")
            resources.callback(prob_maps[name]._mmap.close)

        table = sweep(prob_maps, gt, args.thresholds, args.min_areas, args.close_px)
        table.to_csv(out_dir / "sweep.csv", index=False)
        best = table.iloc[0]
        postprocess = {"threshold": float(best.threshold), "min_area": int(best.min_area),
                       "close_px": int(best.close_px), "val_pq": float(best.pq), "val_files": len(files),
                       "stride": args.stride, "tta": args.tta, "tile_size": TILE_SIZE,
                       "component_filter": dict(DEFAULT_COMPONENT_FILTER),
                       "inference_mode": args.inference_mode, "seed_budget": args.seed_budget,
                       "data_fraction": args.data_fraction, "seed": args.seed}
        (out_dir / "best_postprocess.json").write_text(json.dumps(postprocess, indent=2))

        preds = {name: [encode(m) for m in probability_to_instances(prob, postprocess["threshold"],
                                                                    postprocess["min_area"], postprocess["close_px"])]
                 for name, prob in prob_maps.items()}
        final = score(preds, gt)
        pd.DataFrame({"iou": final.pop("matched_ious")}).to_csv(out_dir / "matched_ious.csv", index=False)
        (out_dir / "instance_metrics.json").write_text(json.dumps(final, indent=2))
        from pipeline.report import validation_diagnostics
        validation_diagnostics(prob_maps, gt, preds, postprocess, out_dir / "diagnostics", TRAIN_IMAGES,
                               selection=selection, examples=args.examples)
        print(table.head(10).to_string(index=False))
        print(json.dumps({**postprocess, **final}, indent=2))


if __name__ == "__main__":
    main()
