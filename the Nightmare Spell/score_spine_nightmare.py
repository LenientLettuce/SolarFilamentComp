"""Score the replacement Nightmare on whole frames with the frozen settings."""

import argparse
from pathlib import Path
import time

import numpy as np

from spine_nightmare import BUNDLE, HERE, MEMBERS, RANKER, SpineNightmare
from MOAB.routing_backend import sha256
from MOAB.storage import read_json, write_json
from MOAB.validation_report import compact
from pipeline.data import TRAIN_IMAGES, load_coco, load_gray
from pipeline.evaluate import METRIC, ground_truth, score
from spine_contrast import DEFAULT_CHECKPOINT
from spine_proposal import SPINE_REGION_SETTINGS

TRAINING = HERE / "Base Model" / "local_run_20261130"
EVALUATION = BUNDLE / "validation"


def cached_maps(predictor, frames, name, cache, raw):
    path = cache / f"{name}.npy"
    if path.exists():
        return np.load(path)
    maps = predictor.probability_maps(raw, load_gray(frames / f"{name}.png"))
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.save(stream, maps, allow_pickle=False)
    temporary.replace(path)
    return maps


def frozen_baseline(smoke=False):
    started = time.monotonic()
    destination = EVALUATION / ("smoke" if smoke else "frozen")
    destination.mkdir(parents=True, exist_ok=True)
    setup = read_json(TRAINING / "spine_preprocessing.json")
    expected = dict(checkpoint_sha256=sha256(DEFAULT_CHECKPOINT), region_settings=SPINE_REGION_SETTINGS)
    if setup["metadata"] != expected:
        raise ValueError("The cached SPINE frames have different preprocessing settings.")
    predictor = SpineNightmare()
    names = predictor.manifest["validation_files"]
    if set(names) != set(read_json(TRAINING / "split_by_file.json")["val"]):
        raise ValueError("The new and historical validation sets differ.")
    if smoke:
        names = names[:2]
    identity = dict(
        models={name: sha256(BUNDLE / name / "best_model.pth") for name in MEMBERS},
        ranker=sha256(RANKER / "ranker.pth"), preprocessing=expected,
        enhanced_frames=setup["images"], expert_config=predictor.manifest["expert_config"],
        selector=predictor.selector, validation_files=names,
    )
    provenance = destination / "provenance.json"
    if provenance.exists() and read_json(provenance) != identity:
        raise ValueError("Validation inputs changed since the cache was created.")
    write_json(provenance, identity)
    truth = ground_truth(load_coco(), names)
    cache = destination / "maps"
    cache.mkdir(exist_ok=True)
    predictions = {}
    per_frame = {}
    for i, name in enumerate(names, 1):
        raw = load_gray(TRAIN_IMAGES / name)
        maps = cached_maps(predictor, Path(setup["images"]), name, cache, raw)
        chosen = predictor.ranked_frame(raw, maps).select(**predictor.selector)
        predictions[name] = [mask for mask, _ in chosen]
        per_frame[name] = compact(score({name: predictions[name]}, {name: truth[name]}))
        if i == 1 or i % 5 == 0 or i == len(names):
            print(f"Frozen settings: {i}/{len(names)} frames, {time.monotonic()-started:.0f} s", flush=True)
    metrics = compact(score(predictions, truth))
    write_json(destination / "metrics.json",
               dict(metric=METRIC, frames=len(names), full_frame=metrics, per_frame=per_frame))
    write_json(destination / "predictions.json", {
        name: [dict(size=mask["size"], counts=mask["counts"].decode("ascii")) for mask in masks]
        for name, masks in predictions.items()
    })
    print(f"FROZEN FULL-FRAME PQ {metrics['pq']:.6f} on {len(names)} frames", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    frozen_baseline(parser.parse_args().smoke)
