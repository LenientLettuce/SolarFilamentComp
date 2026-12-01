"""Run the local SPINE continuation and then the two Second Nightmare experts."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time


SPELL = Path(__file__).resolve().parent
PROJECT = SPELL.parent
ARCHIVE = SPELL / "Base Model" / "runs" / "nightmare_spell"
BASE_SOURCE = ARCHIVE / ".pipeline_code" / "53663a40e4a2"
SPINE = SPELL / "spine_proposal_run_005" / "spine_proposal.pth"


def subprocess_stage(script, *args, env):
    subprocess.run([sys.executable, "-u", str(script), *map(str, args)],
                   cwd=PROJECT, env=env, check=True)


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    temporary.replace(path)


def validate_pq(model, validation, trainer, device, config):
    from tqdm import tqdm

    numerator = tp = fp = fn = 0
    for name in tqdm(sorted(validation), desc="Full-frame validation", mininterval=15):
        image = trainer.load_gray(trainer.frame_path(trainer.TRAIN_IMAGES, name))
        prediction = trainer.pq.full_instances(model, image, device, config, 8)
        n, t, f, m = trainer.pq.frame_counts(prediction, validation[name])
        numerator, tp, fp, fn = numerator + n, tp + t, fp + f, fn + m
    return dict(pq=float(numerator / max(1e-12, tp + .5 * (fp + fn))),
                tp=int(tp), fp=int(fp), fn=int(fn), images=len(validation))


def continue_base(checkpoint_path, out, smoke, minimum_completed_epochs=0):
    sys.path.insert(0, str(BASE_SOURCE))
    import cv2
    import numpy as np
    import pandas as pd
    import torch
    from torch.utils.data import DataLoader
    from pipeline import train as trainer

    if not torch.cuda.is_available():
        raise RuntimeError("The local CUDA GPU is required.")
    device = torch.device("cuda")
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    history_path = out / "training_history.csv"
    resuming_local = checkpoint_path == out / "last_model.pth"
    history = pd.read_csv(history_path).to_dict("records") if resuming_local else []
    if resuming_local and (not history or history[-1]["epoch"] != state["epoch"]):
        raise ValueError("The local base checkpoint and training history disagree.")
    completed = [row for row in history if row["train_completed_epoch"]]
    if resuming_local and len(completed) >= minimum_completed_epochs:
        return
    seed = state["seed"]
    torch.manual_seed(seed + state["epoch"])
    coco = trainer.load_coco()
    split = trainer.load_or_make_split(coco)
    train_ids = trainer.image_ids_for_files(coco, split["train"])
    val_ids = trainer.image_ids_for_files(coco, split["val"])
    cache = trainer.CACHE_DIR
    print("Base: preparing training annotations and tile targets", flush=True)
    annotations, policy = trainer.prepare_training_annotations(
        trainer.ANNOTATION_PATH, split["train"], cache, state["annotation_policy"])
    cache_path = trainer.default_cache_path(cache, annotations, trainer.TILE_SIZE,
                                            dense_image_ids=train_ids)
    print(trainer.build_cache(annotations, trainer.TRAIN_IMAGES, cache_path,
                              source_image_ids=train_ids + val_ids, dense_image_ids=train_ids))
    target_mode = state["bce_targets"]
    trainer.build_bce_cache(cache_path, annotations, split["train"], target_mode)
    sampled = trainer.tile_sample_ids(cache_path, train_ids, state["neg_ratio"],
                                     np.random.default_rng(seed), coco=coco)
    soft = trainer.load_bce_targets(trainer.bce_cache_path(cache_path, target_mode))
    print(f"Base: preparing instance regions for {len(sampled)} tiles", flush=True)
    regions = trainer.pq.prepare_regions(coco, cache_path, sampled)
    dataset = trainer.SampledTileOrientations(
        trainer.pq.TrainingTiles(cache_path, sampled, soft, regions),
        seed, state["orientations_per_tile"])
    loader = DataLoader(dataset, batch_size=24, shuffle=True, pin_memory=True)
    if smoke and len(dataset) < 48:
        raise RuntimeError("Smoke split needs at least two full batches of 24.")
    model = trainer.build_model(
        state["model_type"], base_ch=state["base_ch"], cat_channels=state["cat_channels"],
        deep_supervision=state["deep_supervision"], levels=state["levels"],
        batch_norm_backend=state["batch_norm_backend"], fusion_order=state["fusion_order"],
    ).to(device=device, memory_format=torch.channels_last)
    model.load_state_dict(state["model_state_dict"], strict=True)
    optimizer = trainer.make_optimizer(model, state["lr"])
    scaler = torch.amp.GradScaler("cuda", init_scale=4096)
    if resuming_local:
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scaler.load_state_dict(state["scaler_state_dict"])
        print(f"Base: restored Muon and AMP state at epoch {state['epoch']}; "
              f"{len(completed)}/{minimum_completed_epochs} full epochs completed", flush=True)
    groups = trainer.annotations_by_drawing(coco)
    criterion = trainer.pq.FilamentLoss(max(len(groups.get(i, ())) for i in train_ids))
    config = state["full_frame_inference"]
    validation = trainer.pq.drawing_masks(coco, split["val"])
    metadata = {key: value for key, value in state.items()
                if key not in ("model_state_dict", "epoch", "train_metrics", "val_metrics",
                               "optimizer_state_dict", "scaler_state_dict")}
    initial_checkpoint = Path(state["resumed_from"]) if resuming_local else checkpoint_path
    initial_epoch = state["resumed_from_epoch"] if resuming_local else state["epoch"]
    metadata.update(split=split, batch_size=24, cache_path=str(cache_path), ddp=False,
                    world_size=1, ddp_backend=None, compiled=False, compile_mode=None,
                    compiled_loss=False, sampler_padding=0, max_training_minutes=120,
                    max_extended_minutes=240, resumed_from=str(initial_checkpoint),
                    resumed_from_epoch=initial_epoch, annotation_policy_metadata=policy,
                    minimum_completed_epochs=minimum_completed_epochs)
    write_json(out / "annotation_policy.json", policy)
    best_pq = max((row["val_pq"] for row in history), default=-1.0)
    previous_pq = (torch.load(initial_checkpoint, map_location="cpu", weights_only=True)["val_pq"]
                   if resuming_local else state["val_pq"])
    allow_extension = False
    elapsed = state["training_elapsed_minutes"] * 60 if resuming_local else 0
    start = time.monotonic() - elapsed
    minimum = start + 2 * 3600
    maximum = start + 4 * 3600
    print(f"Base: continuing from epoch {state['epoch']} with {len(loader)} batches/epoch "
          f"at batch size 24; validating {len(validation)} frames", flush=True)
    while True:
        deadline = None
        if len(completed) >= minimum_completed_epochs:
            deadline = maximum if allow_extension else minimum
        if history and deadline is not None and time.monotonic() >= deadline:
            break
        local_epoch = len(history) + 1
        epoch = initial_epoch + local_epoch
        dataset.set_epoch(epoch - 1)
        train = trainer.run_epoch(
            model, loader, criterion, device, optimizer, scaler, max_batches=2 if smoke else None,
            desc=f"Epoch {epoch}", progress_interval=30, return_metrics=True,
            deadline=deadline, ensure_batch=local_epoch == 1, threshold=state["metric_threshold"])
        if train is None:
            break
        if not math.isfinite(train["loss"]) or not train["optimizer_steps"]:
            raise RuntimeError(f"Epoch {epoch} produced no usable optimizer updates: {train}")
        val = validate_pq(model, validation, trainer, device, config)
        history.append({"epoch": epoch, "continued_epoch": local_epoch,
                        **{f"train_{k}": v for k, v in train.items()},
                        **{f"val_{k}": v for k, v in val.items()},
                        "training_elapsed_minutes": (time.monotonic() - start) / 60})
        pd.DataFrame(history).to_csv(history_path, index=False)
        extra = {**metadata, "train_metrics": train, "val_metrics": val, "val_pq": val["pq"],
                 "training_elapsed_minutes": history[-1]["training_elapsed_minutes"],
                 "optimizer_state_dict": optimizer.state_dict(), "scaler_state_dict": scaler.state_dict()}
        for filename in ("last_model.pth", "best_model.pth"):
            if filename == "best_model.pth" and val["pq"] <= best_pq:
                continue
            temporary = out / (filename + ".tmp")
            trainer.save_checkpoint(temporary, model, epoch, state["base_ch"], extra=extra)
            temporary.replace(out / filename)
        best_pq = max(best_pq, val["pq"])
        print(f"Base epoch {epoch}: loss={train['loss']:.6f} valPQ={val['pq']:.6f} "
              f"best={best_pq:.6f}, updates={train['optimizer_steps']}, "
              f"peak VRAM={train['peak_allocated_gib']:.2f} GiB", flush=True)
        if train["completed_epoch"]:
            completed.append(history[-1])
            print(f"Base: {len(completed)} full continuation epochs completed", flush=True)
        if train["completed_epoch"] and len(completed) % 4 == 0:
            losses = [row["train_loss"] for row in completed[-4:]]
            falling = all(later < earlier for earlier, later in zip(losses, losses[1:]))
            allow_extension = falling and val["pq"] > previous_pq
            print(f"Extension eligible={allow_extension}: last four losses={losses}; "
                  f"valPQ {previous_pq:.6f} -> {val['pq']:.6f}", flush=True)
            previous_pq = val["pq"]
        if smoke:
            break


def run(out, smoke):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("The local CUDA GPU is required.")
    candidates = [(torch.load(path, map_location="cpu", weights_only=True), path)
                  for path in ARCHIVE.glob("*/last_model.pth")]
    state, checkpoint = max(candidates, key=lambda candidate: candidate[0]["epoch"])
    split = state["split"]
    if smoke:
        split = {**split, "train": sorted(split["train"])[:4], "val": sorted(split["val"])[:2]}
    out.mkdir(parents=True)
    print(f"Run {out}, PID {os.getpid()}, checkpoint {checkpoint}, epoch {state['epoch']}", flush=True)
    write_json(out / "split_by_file.json", split)
    assert hashlib.sha256(SPINE.read_bytes()).hexdigest() == state["spine_contrast"]["checkpoint_sha256"]
    env = {**os.environ, "FILAMENT_DATA_ROOT": str(PROJECT / "MAGFiLO_1.0_Kaggle_2026"),
           "FILAMENT_OUTPUT_ROOT": str(out), "FILAMENT_SPLIT_PATH": str(out / "split_by_file.json"),
           "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "PYTHONUTF8": "1"}
    env.pop("FILAMENT_SPINE_IMAGES", None)
    env["PYTHONPATH"] = str(BASE_SOURCE)
    prepared = out / "spine_preprocessing.json"
    cache = SPELL / "Base Model" / ("smoke_cache" if smoke else "local_cache")
    subprocess_stage(BASE_SOURCE / "the Nightmare Spell" / "prepare_spine_frames.py",
                     SPINE, cache, prepared, 1, state["seed"], env=env)
    spine = json.loads(prepared.read_text(encoding="utf-8"))
    if spine["metadata"] != state["spine_contrast"]:
        raise ValueError("SPINE preprocessing differs from the continuation checkpoint.")
    env.update(FILAMENT_CACHE_DIR=spine["cache"], FILAMENT_SPINE_IMAGES=spine["images"],
               FILAMENT_SPINE_METADATA=json.dumps(spine["metadata"]))
    base_out = out / "base"
    base_out.mkdir()
    smoke_flag = ["--smoke"] if smoke else []
    subprocess_stage(__file__, base_out, "--base-worker", checkpoint, *smoke_flag, env=env)
    env.pop("PYTHONPATH")
    subprocess_stage(SPELL / "second nightmare.py", base_out / "best_model.pth",
                     out / "experts", *smoke_flag, env=env)
    write_json(out / "status.json", {"status": "complete", "smoke": smoke})
    print("Smoke passed for base and both experts." if smoke else "Training complete.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--base-worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--minimum-completed-epochs", type=int, default=0, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.base_worker:
        continue_base(args.base_worker.resolve(), args.out.resolve(), args.smoke,
                      args.minimum_completed_epochs)
    else:
        run(args.out.resolve(), args.smoke)
