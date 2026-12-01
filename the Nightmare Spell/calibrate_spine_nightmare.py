"""Calibrate post-processing for the new experts on the historical 53-frame tuning split."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from itertools import product

import cv2
import numpy as np
import torch

from score_spine_nightmare import EVALUATION
from spine_nightmare import HERE, MEMBERS, RANKER, Ensemble, frame
from expert_candidates import build_experts, cached_enhanced, signature
from MOAB.routing_backend import sha256
from MOAB.storage import read_json, write_json
from MOAB.validation_report import compact
from pipeline.data import TRAIN_IMAGES, load_coco, load_gray
from pipeline.evaluate import METRIC, ground_truth, score

FROZEN = EVALUATION / "frozen"
TUNED = EVALUATION / "tuned"
HISTORICAL_SPLIT = HERE / "Remove/joint calibration/run_002/manifest.json"
RANKER_MODEL = TRUTH = None


def initialize(files):
    global RANKER_MODEL, TRUTH
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    RANKER_MODEL = Ensemble(torch.load(RANKER / "ranker.pth", map_location="cpu", weights_only=True))
    TRUTH = ground_truth(load_coco(), files)


def evaluated(name, masks):
    return compact(score({name: masks}, {name: TRUTH[name]}))


def pooled(rows):
    tp = sum(row["tp"] for row in rows)
    fp = sum(row["fp"] for row in rows)
    fn = sum(row["fn"] for row in rows)
    iou_sum = sum(row["sq"] * row["tp"] for row in rows)
    return dict(pq=iou_sum / max(1, tp + .5 * (fp + fn)), sq=iou_sum / max(1, tp),
                rq=tp / max(1, tp + .5 * (fp + fn)), tp=tp, fp=fp, fn=fn,
                precision=tp/max(1, tp+fp), recall=tp/max(1, tp+fn))


def image_inputs(name):
    return load_gray(TRAIN_IMAGES / name), np.load(FROZEN / "maps" / f"{name}.npy")


def ranked(raw, maps, config, cache):
    candidates = build_experts(maps, raw, config, cache)
    features = cached_enhanced(candidates, cache)
    return frame(candidates, RANKER_MODEL.utility(candidates, features), {"expert_config": config})


def configuration_scores(task):
    name, configs, selector = task
    raw, maps = image_inputs(name)
    cache = {}
    return [
        evaluated(name, [mask for mask, _ in ranked(raw, maps, config, cache).select(**selector)])
        for config in configs
    ]


def selector_scores(task):
    name, experts, selectors = task
    raw, maps = image_inputs(name)
    proposal_frame = ranked(raw, maps, experts, {})
    # For a fixed edit margin, the higher-cutoff predictions are a prefix of
    # the lower-cutoff ones because deconfliction follows descending utility.
    utilities = {id(candidate): float(value)
                 for candidate, value in zip(proposal_frame.candidates, proposal_frame.utility, strict=True)}
    minimum = min(cfg["cutoff"] for cfg in selectors)
    selected = {
        margin: [(mask, utilities[id(candidate)]) for mask, candidate in proposal_frame.select(minimum, margin)]
        for margin in dict.fromkeys(cfg["edit_margin"] for cfg in selectors)
    }
    return [
        evaluated(name, [mask for mask, value in selected[cfg["edit_margin"]] if value >= cfg["cutoff"]])
        for cfg in selectors
    ]


def changed(config, source, **values):
    result = deepcopy(config)
    target = result[source]
    for key, value in values.items():
        if key in target["bridge"]:
            target["bridge"][key] = value
        else:
            target[key] = value
    bridge = target["bridge"]
    if bridge["enabled"] and bridge["low_threshold"] >= target["threshold"]:
        bridge["low_threshold"] = round(target["threshold"] - .05, 4)
    return result


def coarse(config, source):
    profiles = [
        (.275, 100, .20, 12, 2), (.325, 100, .25, 12, 2), (.35, 50, .30, 12, 2),
        (.35, 250, .30, 12, 2), (.35, 475, .30, 12, 2), (.35, 100, .20, 24, 1),
        (.35, 100, .25, 18, 3), (.40, 100, .30, 12, 2), (.45, 175, .25, 18, 1),
        (.50, 250, .30, 12, 1), (.60, 100, .25, 24, 2),
    ]
    return [config, changed(config, source, enabled=False)] + [
        changed(config, source, threshold=threshold, min_area=area, low_threshold=low,
                max_gap=gap, bridge_radius=radius, enabled=True)
        for threshold, area, low, gap, radius in profiles
    ] + [changed(config, source, threshold=t, enabled=False) for t in (.40, .50, .60)]


def refine(config, source):
    target = config[source]
    bridge = target["bridge"]
    settings = {
        "threshold": [round(target["threshold"] + delta, 4) for delta in (-.025, .025)],
        "min_area": [max(25, target["min_area"] - 75), target["min_area"] + 75],
        "low_threshold": [max(.05, round(bridge["low_threshold"] + delta, 4)) for delta in (-.05, .05)],
        "max_gap": [max(1, bridge["max_gap"] - 6), bridge["max_gap"] + 6],
        "bridge_radius": [max(0, bridge["bridge_radius"] - 1), bridge["bridge_radius"] + 1],
    }
    return [
        config, changed(config, source, enabled=not bridge["enabled"]),
        *(changed(config, source, **{key: value}) for key, values in settings.items() for value in values),
    ]


def run_search(pool, label, worker, tasks, configs, output):
    if output.exists():
        existing = read_json(output)
        if [entry["config"] for entry in existing["rows"]] == configs:
            return existing["winner"]
        raise ValueError(f"Cached search inputs changed for {label}")
    rows = []
    for index, values in enumerate(pool.map(worker, tasks), 1):
        rows.append(values)
        if index == 1 or index % 5 == 0 or index == len(tasks):
            print(f"{label}: {index}/{len(tasks)} frames, {len(configs)} settings", flush=True)
    scores = [dict(config=config, metrics=pooled(values))
              for config, values in zip(configs, zip(*rows, strict=True), strict=True)]
    winner = max(scores, key=lambda row: row["metrics"]["pq"])
    write_json(output, dict(winner=winner, rows=scores))
    print(f"{label} selected PQ {winner['metrics']['pq']:.6f}", flush=True)
    return winner


def calibrate(workers, smoke):
    baseline = read_json(FROZEN / "metrics.json")
    provenance = read_json(FROZEN / "provenance.json")
    split = read_json(HISTORICAL_SPLIT)
    calibration, evaluation = split["calibration_files"], split["evaluation_files"]
    if (len(calibration) != 53 or len(evaluation) != 53 or set(calibration) & set(evaluation)
            or set(calibration + evaluation) != set(provenance["validation_files"])
            or baseline["frames"] != 106):
        raise ValueError("Expected the completed 106-frame baseline and the historical 53/53 split.")
    output = TUNED if not smoke else EVALUATION / "tuning_smoke"
    if smoke:
        calibration, evaluation = calibration[:2], evaluation[:2]
    context = dict(frozen_provenance=sha256(FROZEN / "provenance.json"),
                   calibration=calibration, evaluation=evaluation)
    if (output / "provenance.json").exists() and read_json(output / "provenance.json") != context:
        raise ValueError("The previous search used different validation inputs.")
    write_json(output / "provenance.json", context)
    settings, selector = provenance["expert_config"], provenance["selector"]
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize, initargs=(calibration,)) as pool:
        for variations in (coarse, refine):
            for name in MEMBERS:
                choices = list({signature(cfg): cfg for cfg in variations(settings, name)}.values())
                if smoke:
                    choices = choices[:2]
                label = f"{variations.__name__}_{name}"
                winner = run_search(pool, label, configuration_scores,
                                    [(file, choices, selector) for file in calibration],
                                    choices, output / f"{label}.json")
                settings = winner["config"]
        grid = [dict(cutoff=round(float(cutoff), 4), edit_margin=margin)
                for cutoff, margin in product(np.arange(.15, .551, .0125), (None, 0., .025, .05))]
        selectors = [selector] + [cfg for cfg in grid if cfg != selector]
        if smoke:
            selectors = selectors[:2]
        winner = run_search(pool, "selector", selector_scores,
                            [(file, settings, selectors) for file in calibration],
                            selectors, output / "selector.json")
    write_json(output / "selection.json", dict(expert_config=settings, selector=winner["config"],
                                               calibration=winner["metrics"]))
    files = calibration + evaluation
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize, initargs=(files,)) as pool:
        per_frame = dict(zip(files, (row[0] for row in pool.map(
            configuration_scores, [(name, [settings], winner["config"]) for name in files])), strict=True))
    report = {"metric": METRIC, "frames": len(files)}
    for cohort, names in (("calibration", calibration), ("evaluation", evaluation), ("all", files)):
        report[cohort] = dict(frames=len(names), frozen=pooled([baseline["per_frame"][n] for n in names]),
                              tuned=pooled([per_frame[n] for n in names]))
    write_json(output / "metrics.json", report)
    print(f"TUNED FULL-FRAME PQ {report['all']['tuned']['pq']:.6f} "
          f"on {len(files)} frames. Held-out half {report['evaluation']['tuned']['pq']:.6f}.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    calibrate(args.workers, args.smoke)
