"""Center model views on ranked proposals and use their local support."""
import argparse
from hashlib import sha256
from itertools import product
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from inference_study.ranker import RANKER_PATH, load_ranker, proposals, rank, rank_features
from inference_study.rescue import component_elongation, novel_components, paired_scores
from inference_study.study import (
    BASELINE, BINS, BRIDGE, MODEL, OUTPUT, PROTOCOL, TRAIN_IMAGES, coverage, ground_truth,
    inference, load_coco, load_gray, metrics, read, save, stack_views, unpack, validation_cohorts,
)
from pipeline.models import load_checkpoint
from pipeline.predict import component_means, probability_to_labels

PRESET = Path(__file__).with_name("ranked_preset.json")
RESCUE_PRESET = Path(__file__).with_name("ranked_rescue_preset.json")
BUDGET = 12


def choose_crops(shape, ranked, known, budget=BUDGET):
    centers, scores = ranked
    anchors = np.asarray(known, dtype=int).reshape(-1, 2) + 128
    picked, coords = [], []
    for (y, x), score in zip(centers, scores):
        if score < .3:
            break
        if np.any(np.max(np.abs(anchors - (y, x)), axis=1) < 24):
            continue
        if picked and np.any(np.max(np.abs(np.asarray(picked) - (y, x)), axis=1) < 72):
            continue
        coord = (min(max(int(y)-128, 0), shape[0]-256), min(max(int(x)-128, 0), shape[1]-256))
        if coord not in coords and coord not in known:
            coords.append(coord)
            picked.append((int(y), int(x)))
            if len(coords) == budget:
                break
    return coords, picked


def blend_local(base, extra, centers):
    """Let the extra views influence a disk of radius 64 around each proposal."""
    weight = np.zeros(base.shape, dtype=np.float32)
    radius = 64
    for y, x in centers:
        rows = slice(max(0, y-radius), min(base.shape[0], y+radius+1))
        cols = slice(max(0, x-radius), min(base.shape[1], x+radius+1))
        d = np.hypot(np.arange(rows.start, rows.stop)[:, None]-y,
                     np.arange(cols.start, cols.stop)[None, :]-x)
        taper = np.clip((radius-d)/40, 0, 1).astype(np.float32)
        np.maximum(weight[rows, cols], .65*taper, out=weight[rows, cols])
    weight[base == 0] = np.minimum(1., weight[base == 0] / .65)
    return base + (extra-base)*weight


def extra_probability(model, image, device, base, known, ranked):
    coords, centers = choose_crops(image.shape, ranked, known)
    if not coords:
        return base, coords
    extra = stack_views(model, image, device, coords)
    return blend_local(base, extra, centers), coords


def mask_support(labels, areas, ranked):
    """Best image-only proposal score within 24 pixels of each mask centroid."""
    y, x = np.nonzero(labels)
    ids = labels[y, x]
    rows = np.bincount(ids, weights=y, minlength=len(areas)+1)[1:] / areas
    cols = np.bincount(ids, weights=x, minlength=len(areas)+1)[1:] / areas
    centers, scores = ranked
    if not len(centers):
        return np.zeros(len(areas))
    dist2 = (rows[:, None] - centers[:, 0])**2 + (cols[:, None] - centers[:, 1])**2
    return np.where(dist2 <= 24**2, scores, 0.).max(axis=1)


def features(prob, ranked, threshold):
    labels, areas = probability_to_labels(prob, threshold, 150, bridge=BRIDGE)
    return labels, areas, (component_means(prob, labels, areas), component_elongation(labels, areas),
                           mask_support(labels, areas, ranked))


def keep_masks(areas, values, config):
    confidence, shape, support = values
    strong = (areas >= 475) & (shape >= config["elongation"]) & (support >= config["support_floor"])
    small = ((areas < 475) & (areas >= config["small_area"]) & (shape >= 1.35) &
             (confidence >= config["confidence"]) & (support >= config["small_support"]))
    return (areas >= config["screen_below"]) | strong | small


def ranked_labels(prob, ranked, config):
    labels, areas, values = features(prob, ranked, config["threshold"])
    return labels, keep_masks(areas, values, config)


def rescue_evidence(base, refined, ranked, threshold, baseline):
    old_labels, old_areas, old_shape, old_support = baseline
    extra, areas, (confidence, shape, support) = features(refined, ranked, threshold)
    novel = novel_components(old_labels, extra, len(areas))
    labels = np.where((extra > 0) & (old_labels == 0), extra+len(old_areas), old_labels)
    return labels, np.r_[old_areas, areas], (old_areas, old_shape, old_support, areas, novel, confidence, shape,
                                             support, component_means(base, extra, areas))


def rescue_keep(values, config):
    old_areas, old_shape, old_support, areas, novel, confidence, shape, support, native = values
    old = ((old_areas >= config["screen_below"]) | (old_shape >= config["screen_elongation"]) |
           (old_support >= config["screen_support"]))
    new = (novel & (areas >= config["small_area"]) & (areas < 700) & (shape >= config["elongation"]) &
           (confidence >= config["confidence"]) & (support >= config["small_support"]) &
           (native >= config["native_support"]))
    return np.r_[old, new]


def baseline_evidence(base, ranked):
    labels, areas = probability_to_labels(base, BASELINE["threshold"], BASELINE["min_area"], bridge=BRIDGE)
    return labels, areas, component_elongation(labels, areas), mask_support(labels, areas, ranked)


def combined_labels(base, refined, ranked, config):
    if config["mode"] == "ranked_rescue":
        labels, _, values = rescue_evidence(base, refined, ranked, config["threshold"], baseline_evidence(base, ranked))
        return labels, rescue_keep(values, config)
    return ranked_labels(refined, ranked, config)


def predict_ranked(model, image, device, state, config, baseline_result=None):
    ranked = rank(image, state)
    base, coords, _ = baseline_result or inference(model, image, device, "baseline")
    if config.get("extra_views", True):
        prob, added = extra_probability(model, image, device, base, coords, ranked)
    else:
        prob, added = base, []
    labels, keep = combined_labels(base, prob, ranked, config)
    return labels, keep, ranked, added


def locked_ranker(preset):
    if sha256(RANKER_PATH.read_bytes()).hexdigest() != preset["ranker_sha256"]:
        raise ValueError("The candidate ranker differs from the locked preset")
    return load_ranker()


def tuning_grid():
    return [dict(mode=mode, threshold=threshold, screen_below=screen, elongation=elongation,
                 support_floor=floor, small_area=area, confidence=confidence, small_support=support)
            for mode, threshold, screen, (elongation, floor), (area, confidence, support) in product(
                ("ranked_crops", "rank_gate_only"), (.65, .70, .75), (650, 900, 1200),
                ((1., 0.), (1., .45), (1., .60), (1.6, .25), (1.6, .45), (2.2, 0.), (2.2, .25), (2.8, 0.)),
                ((200, .86, .65), (200, .92, .60), (300, .86, .55), (300, .92, .55),
                 (350, .89, .55), (350, .89, .75), (475, 1., 1.)))]


def rescue_grid():
    return [dict(mode="ranked_rescue", threshold=threshold, screen_below=screen,
                 screen_elongation=base_shape, screen_support=base_support, elongation=shape,
                 small_area=area, confidence=confidence, small_support=support, native_support=native)
            for threshold, (screen, base_shape, base_support), (area, confidence, support), shape, native in product(
                (.65, .70, .75),
                ((475, 1., 0.), (800, 1.5, .30), (1000, 1.8, .40)),
                ((175, .92, .80), (250, .90, .75), (350, .89, .75), (350, .93, .55), (350, .95, .50)),
                (1.35, 2.2), (.25, .75))]


def tune_features(names):
    folder = OUTPUT / "rank_features"
    folder.mkdir(parents=True, exist_ok=True)
    for i, name in enumerate(names, 1):
        path = folder / f"{Path(name).stem}.npz"
        if not path.is_file():
            centers, matrix = proposals(load_gray(TRAIN_IMAGES / name))
            np.savez(path, centers=centers, features=matrix)
        if i % 5 == 0 or i == len(names):
            print(f"tune proposal features {i}/{len(names)}", flush=True)


def load_model_and_ranker():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, checkpoint = load_checkpoint(MODEL, device)
    return model, device, load_ranker(), validation_cohorts(checkpoint)


def tune(use_rescue=False):
    model, device, state, cohorts = load_model_and_ranker()
    names = cohorts["tune"]
    configs = rescue_grid() if use_rescue else tuning_grid()
    tune_features(names)
    truth = ground_truth(load_coco(), names)
    totals = np.zeros((len(configs), 4+len(BINS)+1))
    for i, name in enumerate(names, 1):
        image = load_gray(TRAIN_IMAGES / name)
        folder = OUTPUT / "maps" / Path(name).stem
        base = np.load(folder / "baseline.npy")
        base_coords = [tuple(c) for c in read(folder / "baseline.json")["coords"]]
        with np.load(OUTPUT / "rank_features" / f"{Path(name).stem}.npz") as cache:
            ranked = rank_features(cache["centers"], cache["features"], state)
        extra, _ = extra_probability(model, image, device, base, base_coords, ranked)
        drawings = unpack(truth[name])
        modes = (("ranked_rescue", extra),) if use_rescue else (("ranked_crops", extra), ("rank_gate_only", base))
        old = baseline_evidence(base, ranked) if use_rescue else None
        for mode, prob in modes:
            for threshold in (.65, .70, .75):
                indices = [j for j, c in enumerate(configs) if (c["mode"], c["threshold"]) == (mode, threshold)]
                if use_rescue:
                    labels, areas, values = rescue_evidence(base, prob, ranked, threshold, old)
                    keep = np.asarray([rescue_keep(values, configs[j]) for j in indices])
                else:
                    labels, areas, values = features(prob, ranked, threshold)
                    keep = np.asarray([keep_masks(areas, values, configs[j]) for j in indices])
                totals[indices] += paired_scores(labels, areas, keep, drawings)
        if i % 5 == 0 or i == len(names):
            print(f"tune ranked views {i}/{len(names)}", flush=True)
    summary = sorted([dict(config=config, **metrics(values)) for config, values in zip(configs, totals)],
                     key=lambda row: row["pq"], reverse=True)
    save(OUTPUT / ("ranked_rescue_tune_summary.json" if use_rescue else "ranked_tune_summary.json"), summary)
    baseline = read(Path(__file__).with_name("preset.json"))["tune_baseline"]
    selected_mode = "ranked_rescue" if use_rescue else "ranked_crops"
    eligible = [row for row in summary if row["config"]["mode"] == selected_mode
                and row["pq"] > baseline["pq"]
                and (not use_rescue or row["recall"] >= baseline["recall"])
                and sum(row["matches_by_size"][:3]) > sum(baseline["matches_by_size"][:3])]
    print(f"Best overall {summary[0]}", flush=True)
    if eligible:
        winner = eligible[0]
        preset = dict(config=winner["config"], tune_metrics=winner,
                      checkpoint_sha256=read(PROTOCOL)["checkpoint_sha256"],
                      ranker_sha256=sha256(RANKER_PATH.read_bytes()).hexdigest())
        path = RESCUE_PRESET if use_rescue else PRESET
        if path.exists() and read(path) != preset:
            raise FileExistsError("The ranked preset has already been frozen")
        save(path, preset)
        print(f"Frozen ranked candidate {winner}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "tune"))
    parser.add_argument("--rescue", action="store_true")
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    args = parser.parse_args()
    if args.stage == "prepare":
        tune_features(read(PROTOCOL)["cohorts"]["tune"])
    else:
        tune(args.rescue)
