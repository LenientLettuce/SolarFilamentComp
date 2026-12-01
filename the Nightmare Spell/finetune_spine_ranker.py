"""Fine-tune the five Nightmare rankers after SPINE post-processing calibration."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import gzip
import json
from pathlib import Path
import time

import cv2
import numpy as np
import psutil
import torch

from score_spine_nightmare import EVALUATION, TRAINING
from spine_nightmare import BUNDLE, HERE, RANKER, SpineNightmare
from MOAB.filament_candidates import Candidate, match_targets
from MOAB.filament_selector import decode_candidate, encode_candidate
from MOAB.routing_backend import sha256
from MOAB.storage import read_json, save_torch, write_json
from MOAB.validation_report import compact
from pipeline.data import TRAIN_IMAGES, load_coco, load_gray
from pipeline.evaluate import METRIC, ground_truth, score
from ranker2x import Ensemble, expert_candidates, frame
from spine_contrast import DEFAULT_CHECKPOINT
from train2x import calibration_sweep, pack, train_member

OUTPUT = BUNDLE / "ranker"
TUNING = EVALUATION / "tuned"
FROZEN = EVALUATION / "frozen"
WORKER_MANIFEST = WORKER_TRUTH = None


def cohorts(manifest):
    return [manifest[key] for key in ("fitting_files", "checkpoint_files", "calibration_files", "validation_files")]


def initialize_preparation(manifest):
    global WORKER_MANIFEST, WORKER_TRUTH
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    WORKER_MANIFEST = manifest
    fit, holdout, calibrate, _ = cohorts(manifest)
    WORKER_TRUTH = ground_truth(load_coco(), fit + holdout + calibrate)


def preparation_task(name, raw, maps, cache):
    candidates, features = expert_candidates(raw, maps, WORKER_MANIFEST)
    targets = match_targets(candidates, WORKER_TRUTH[name])
    if features.shape != (len(candidates), 85) or targets.shape != (len(candidates), 2):
        raise ValueError(f"Bad ranker training record for {name}")
    if not (np.isfinite(features).all() and np.isfinite(targets).all()):
        raise ValueError(f"Non-finite ranker training record for {name}")
    temporary = cache / f"{name}.tmp"
    with gzip.open(temporary, "wt", encoding="utf-8") as handle:
        json.dump({"candidates": [encode_candidate(c) for c in candidates],
                   "features": features.tolist(), "targets": targets.tolist()}, handle, allow_nan=False)
    temporary.replace(cache / f"{name}.json.gz")
    return name


def load_record(cache, name):
    with gzip.open(cache / f"{name}.json.gz", "rt", encoding="utf-8") as handle:
        saved = json.load(handle)
    return ([decode_candidate(row, Candidate) for row in saved["candidates"]],
            np.asarray(saved["features"], dtype=np.float32).reshape(-1, 85),
            np.asarray(saved["targets"], dtype=np.float32).reshape(-1, 2))


def prepare(manifest, cache, workers):
    fitting, holdout, calibration, _ = cohorts(manifest)
    names = fitting + holdout + calibration
    cache.mkdir(parents=True, exist_ok=True)
    todo = [name for name in names if not (cache / f"{name}.json.gz").is_file()]
    done = len(names) - len(todo)
    if not todo:
        return
    print(f"Ranker feature preparation: {done}/{len(names)} cached; starting new inference.", flush=True)
    setup = read_json(TRAINING / "spine_preprocessing.json")
    enhanced_dir = Path(setup["images"])
    predictor = SpineNightmare()
    def report(finished):
        nonlocal done
        for future in finished:
            name = future.result()
            done += 1
            if done == 1 or done % 10 == 0 or done == len(names):
                print(f"Ranker feature preparation: {done}/{len(names)} ({name})", flush=True)
                write_json(OUTPUT / "progress.json", dict(stage="feature_preparation", done=done, total=len(names)))

    with ProcessPoolExecutor(max_workers=workers, initializer=initialize_preparation,
                             initargs=(manifest,)) as pool:
        pending = set()
        for name in todo:
            raw = load_gray(TRAIN_IMAGES / name)
            enhanced = load_gray(enhanced_dir / f"{name}.png")
            maps = predictor.probability_maps(raw, enhanced)
            pending.add(pool.submit(preparation_task, name, raw, maps, cache))
            if len(pending) >= workers + 1:
                finished, pending = wait(pending, return_when=FIRST_COMPLETED)
                report(finished)
        while pending:
            finished, pending = wait(pending, return_when=FIRST_COMPLETED)
            report(finished)


def hold_for_calibration(pid):
    target = TUNING / "metrics.json"
    if not target.exists():
        print(f"Waiting for post-processing calibration, PID {pid}.", flush=True)
    while not target.exists():
        if pid is None or not psutil.pid_exists(pid):
            raise RuntimeError(f"Calibration has no completed report. See {EVALUATION / 'tuned.err.log'}.")
        time.sleep(15)


def finetune(args):
    hold_for_calibration(args.calibration_pid)
    selection = read_json(TUNING / "selection.json")
    historical = read_json(RANKER / "manifest.json")
    frozen = read_json(FROZEN / "provenance.json")
    model_hashes = {name: sha256(BUNDLE / name / "best_model.pth") for name in frozen["models"]}
    if model_hashes != frozen["models"]:
        raise ValueError("The segmenter checkpoints changed after calibration.")
    manifest = {key: historical[key] for key in (
        "seed", "fitting_files", "checkpoint_files", "calibration_files", "validation_files")}
    groups = cohorts(manifest)
    if list(map(len, groups)) != [500, 50, 51, 106] or len(set().union(*groups)) != sum(map(len, groups)):
        raise ValueError("Expected the historical image-disjoint ranker cohorts.")
    manifest.update(expert_config=selection["expert_config"], epochs=args.max_epochs,
                    dependencies=dict(models=model_hashes, initial_ranker=sha256(RANKER / "ranker.pth"),
                                      spine_checkpoint=sha256(DEFAULT_CHECKPOINT),
                                      spine_recipe=sha256(HERE / "spine_contrast.py"),
                                      calibration=sha256(TUNING / "selection.json")))
    manifest_path = OUTPUT / "manifest.json"
    if manifest_path.exists() and read_json(manifest_path) != manifest:
        raise ValueError("Fine-tuning inputs changed. Existing ranker records belong to different inputs.")
    write_json(manifest_path, manifest)
    cache = OUTPUT / "training_records"
    prepare(manifest, cache, args.workers)

    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    fitting, holdout, _, validation = groups
    records = {name: load_record(cache, name) for name in fitting + holdout}
    x, y, image_ids, _, _ = pack(records, fitting)
    vx, vy, _, spans, _ = pack(records, holdout)
    del records
    previous = torch.load(RANKER / "ranker.pth", map_location="cpu", weights_only=True)
    options = argparse.Namespace(max_epochs=args.max_epochs, patience=args.max_epochs + 1, batch_size=512)
    members = [
        train_member(i, manifest, sha256(manifest_path), x, y, image_ids, vx, vy, spans, options,
                     initial_state=state, output_dir=OUTPUT)
        for i, state in enumerate(previous["models"])
    ]
    saved = dict(models=[member["model"] for member in members],
                 best_epochs=[member["best_epoch"] for member in members],
                 trained_epochs=[len(member["history"]) for member in members],
                 manifest_sha256=sha256(manifest_path), dependencies=manifest["dependencies"])
    ensemble = Ensemble(saved)
    winner, sweep = calibration_sweep(ensemble, manifest, lambda name: load_record(cache, name), OUTPUT)
    saved["config"] = {key: winner[key] for key in ("cutoff", "edit_margin")}
    save_torch(OUTPUT / "ranker.pth", saved)
    write_json(OUTPUT / "selection.json", dict(config=saved["config"], calibration=winner, sweep=sweep))

    print("Scoring the fine-tuned pipeline on all 106 full validation frames.", flush=True)
    predictions = {}
    for index, name in enumerate(validation, 1):
        raw = load_gray(TRAIN_IMAGES / name)
        maps = np.load(FROZEN / "maps" / f"{name}.npy")
        candidates, features = expert_candidates(raw, maps, manifest)
        ranked = frame(candidates, ensemble.utility(candidates, features), manifest)
        predictions[name] = [mask for mask, _ in ranked.select(**saved["config"])]
        if index % 10 == 0 or index == len(validation):
            print(f"Fine-tuned PQ evaluation: {index}/{len(validation)} frames", flush=True)
    truth = ground_truth(load_coco(), validation)
    split = read_json(TUNING / "provenance.json")
    evaluation = {name: truth[name] for name in split["evaluation"]}
    score_all = compact(score(predictions, truth))
    score_evaluation = compact(score(predictions, evaluation))
    write_json(OUTPUT / "metrics.json", dict(metric=METRIC, validation_frames=len(truth),
               full_frame=score_all, evaluation_frames=len(evaluation), evaluation=score_evaluation,
               best_epochs=saved["best_epochs"], trained_epochs=saved["trained_epochs"]))
    # Verify the deployable predictor and atomically switch the active entry point.
    deployed = SpineNightmare(ranker_directory=OUTPUT)
    sample = validation[0]
    raw = load_gray(TRAIN_IMAGES / sample)
    maps = np.load(FROZEN / "maps" / f"{sample}.npy")
    replay = deployed.ranked_frame(raw, maps).select(**deployed.selector)
    if [mask for mask, _ in replay] != predictions[sample]:
        raise ValueError("The deployable fine-tuned ranker did not reproduce evaluation predictions.")
    active_path = HERE / "active_inference.json"
    active = read_json(active_path)
    active["spine_ranker"] = OUTPUT.relative_to(HERE).as_posix()
    write_json(active_path, active)
    write_json(OUTPUT / "progress.json", dict(stage="complete", full_frame_pq=score_all["pq"],
                                             held_out_pq=score_evaluation["pq"]))
    print(f"FINE-TUNED FULL-FRAME PQ {score_all['pq']:.6f}; "
          f"held-out half PQ {score_evaluation['pq']:.6f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration-pid", type=int)
    parser.add_argument("--max-epochs", type=int, choices=(3, 4, 5), default=5)
    parser.add_argument("--workers", type=int, default=2)
    finetune(parser.parse_args())
