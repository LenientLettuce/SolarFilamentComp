"""Build the size-specific training caches and fit the three segmenters."""

from contextlib import ExitStack
from pathlib import Path
import math
import time

import numpy as np
from pycocotools import mask as mask_utils
import torch
from torch.utils.data import DataLoader

from pipeline import data
from pipeline.annotation_policy import prepare_training_annotations, rle
from pipeline.bce_targets import (DISPUTED_BCE_TARGETS, DisputedBCETileDataset, build_bce_cache,
                                  load_bce_targets)
from pipeline.cache import (CachedFilamentTileDataset, build_cache, default_cache_path,
                            sample_ids_for_source_images)
from pipeline.models import BCESoftIoULoss, build_model, load_checkpoint
from pipeline.train import flip_rotate, run_epoch, save_checkpoint, tile_sample_ids

from MOAB.storage import read_json, save_torch, write_json


WIDTH = 20
LEVELS = 4
SIZE_BANDS = {"small": (100, 2000), "large": (2500, None)}


def experiment_split(coco, split_path, seed, smoke):
    split = data.load_or_make_split(coco, split_path)
    train, val = split["train"], split["val"]
    if smoke:
        train = data.fraction_subset(train, .025, seed)
        val = data.fraction_subset(val, .025, seed)
    base = data.fraction_subset(train, .5, seed)
    remaining = sorted(set(train) - set(base))
    gate = data.fraction_subset(remaining, .2, seed + 1)
    calibration = data.fraction_subset(gate, .2, seed + 2)
    cohort = dict(base=base, experts=sorted(set(train) - set(gate)), val=val,
                  gate=sorted(set(gate) - set(calibration)), calibration=calibration)
    if not all(cohort.values()):
        raise ValueError("The split needs files for both segmenter and gate training and calibration.")
    return cohort


def size_annotations(prepared, path, band):
    coco = data.load_coco(prepared)
    geometry = {str(rec["id"]): (rec["height"], rec["width"]) for rec in coco["images"]}
    low, high = band
    selected = []
    for annotation in coco["annotations"]:
        area = int(mask_utils.area(rle(annotation, *geometry[str(annotation["image_id"])])))
        if area >= low and (high is None or area <= high):
            selected.append(annotation)
    coco["annotations"] = selected
    write_json(path, coco)
    return path


def make_loaders(coco, run_dir, stage, cohorts, seed, batch_size, emit):
    train_files = cohorts["base" if stage == "base" else "experts"]
    train_ids = data.image_ids_for_files(coco, train_files)
    val_ids = data.image_ids_for_files(coco, cohorts["val"])
    cache_dir = run_dir / "cache"
    prepared, audit = prepare_training_annotations(data.ANNOTATION_PATH, train_files, cache_dir)
    write_json(run_dir / stage / "annotation_policy.json", audit)
    if stage in SIZE_BANDS:
        prepared = size_annotations(prepared, cache_dir / f"{stage}_annotations.json", SIZE_BANDS[stage])
    cache = default_cache_path(cache_dir, prepared, dense_image_ids=train_ids)
    emit(run_dir, stage, "progress", "Building SQLite tile cache")
    print(build_cache(prepared, data.TRAIN_IMAGES, cache, source_image_ids=train_ids + val_ids,
                      dense_image_ids=train_ids), flush=True)
    train_tiles = tile_sample_ids(cache, train_ids, .4, np.random.default_rng(seed), coco=coco)
    val_tiles = sample_ids_for_source_images(cache, val_ids)
    if not train_tiles or not val_tiles:
        raise ValueError(f"{stage} has no training or validation tiles.")
    if stage == "base":
        emit(run_dir, stage, "progress", "Preparing shared annotator targets")
        target_path = build_bce_cache(cache, prepared, train_files, DISPUTED_BCE_TARGETS)
        training = DisputedBCETileDataset(cache, train_tiles, load_bce_targets(target_path), flip_rotate)
    else:
        training = CachedFilamentTileDataset(cache, train_tiles, flip_rotate)
    validation = CachedFilamentTileDataset(cache, val_tiles)
    print(f"{stage}: {len(train_files)} training files ({len(train_tiles)} tiles), "
          f"{len(cohorts['val'])} validation files ({len(val_tiles)} tiles)", flush=True)
    # Keep one process under the Windows working-set ceiling and let its pages be pageable.
    options = dict(batch_size=batch_size, num_workers=0)
    return DataLoader(training, shuffle=True, **options), DataLoader(validation, **options)


def update_extension(state, elapsed, minimum, completed_epoch, previous_best, best):
    """Anchor at the best score available at the boundary, then use five-epoch windows."""
    if elapsed < minimum:
        return False
    if state["reference"] is None:
        state["reference"] = previous_best if previous_best is not None else best
    state["epochs"] += int(completed_epoch)
    if state["epochs"] < 5:
        return False
    gain = best - state["reference"]
    state.update(reference=best, epochs=0, gain=gain)
    return gain + 1e-12 < .001


def fit(coco, run_dir, stage, cohorts, device, settings, emit):
    folder = run_dir / stage
    folder.mkdir(exist_ok=True)
    result_path = folder / "result.json"
    best_path = folder / "best_model.pth"
    last_path = folder / "last_model.pth"
    if result_path.exists():
        if not best_path.exists():
            raise FileNotFoundError(best_path)
        return read_json(result_path)
    seed, batch_size = settings["seed"], settings["batch_size"]
    smoke = settings["smoke"]
    emit(run_dir, stage, "started", "Preparing training and full validation data")
    train_loader, val_loader = make_loaders(coco, run_dir, stage, cohorts, seed, batch_size, emit)
    with ExitStack() as stack:
        stack.callback(train_loader.dataset.close)
        stack.callback(val_loader.dataset.close)
        torch.manual_seed(seed)
        if stage == "base":
            model = build_model(base_ch=WIDTH, cat_channels=WIDTH, levels=LEVELS,
                                batch_norm_backend="native", fusion_order="project_first").to(device)
        else:
            model, _ = load_checkpoint(run_dir / "base" / "best_model.pth", device)
        model.to(memory_format=torch.channels_last)
        criterion = BCESoftIoULoss(shared_targets=stage == "base")
        validation_loss = BCESoftIoULoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=2e-4 if stage == "base" else 1e-4,
                                     fused=device.type == "cuda")
        scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
        state = dict(elapsed=0., epoch=0, best=None, extension=dict(reference=None, epochs=0),
                     stop=None, history=[])
        if last_path.exists():
            restored = torch.load(last_path, map_location="cpu", weights_only=True)
            model.load_state_dict(restored["model"])
            optimizer.load_state_dict(restored["optimizer"])
            scaler.load_state_dict(restored["scaler"])
            state = restored["state"]
            del restored
        # Repair a best checkpoint interrupted between the atomic training-state write and export.
        if state["history"] and state["history"][-1]["best"]:
            export_best(best_path, model, stage, cohorts, state)
        minimum = settings["base_min_seconds"] if stage == "base" else settings["expert_seconds"]
        maximum = settings["base_max_seconds"] if stage == "base" else settings["expert_seconds"]
        start = time.monotonic() - state["elapsed"]
        deadline = start + maximum
        emit(run_dir, stage, "progress", f"Optimizing on {device}, starting at epoch {state['epoch'] + 1}")
        while state["stop"] is None:
            epoch = state["epoch"] + 1
            torch.manual_seed(seed + epoch)
            train = run_epoch(model, train_loader, criterion, device, optimizer, scaler,
                              max_batches=2 if smoke else None, return_metrics=True, progress=False,
                              deadline=deadline, deadline_check_steps=4, ensure_batch=not state["history"])
            if train is None:
                state["stop"] = "time_limit"
                break
            print(f"{stage} epoch {epoch}: validating every validation drawing", flush=True)
            val = run_epoch(model, val_loader, validation_loss, device, progress=False, return_metrics=True,
                            max_batches=2 if smoke else None)
            elapsed = time.monotonic() - start
            iou = val["global_iou"]
            if not math.isfinite(train["loss"]) or not math.isfinite(val["loss"]):
                raise RuntimeError(f"Non-finite loss during {stage} epoch {epoch}.")
            previous = state["best"]
            improved = previous is None or iou > previous
            best = iou if improved else previous
            stale = stage == "base" and update_extension(
                state["extension"], elapsed, minimum, train["completed_epoch"], previous, best)
            state.update(elapsed=elapsed, epoch=epoch, best=best)
            if elapsed >= maximum or train["time_budget_reached"] or smoke:
                state["stop"] = "smoke" if smoke else "time_limit"
            elif stale:
                state["stop"] = "insufficient_iou_gain"
            state["history"].append(dict(epoch=epoch, elapsed_seconds=elapsed, best=improved,
                                         complete=train["completed_epoch"], validation_iou=iou,
                                         validation=val, training=train))
            save_torch(last_path, dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                                       scaler=scaler.state_dict(), state=state))
            if improved:
                export_best(best_path, model, stage, cohorts, state)
            print(f"{stage} epoch {epoch}: validation IoU {iou:.6f}, best {best:.6f}, "
                  f"elapsed {elapsed / 60:.1f} min", flush=True)
            if stage == "base" and state["extension"]["epochs"] == 1:
                emit(run_dir, stage, "progress", f"Measuring next five-epoch IoU window from "
                     f"{state['extension']['reference']:.6f}")
        result = dict(best_checkpoint=str(best_path), best_validation_iou=state["best"],
                      elapsed_seconds=state["elapsed"], epochs=state["epoch"], reason=state["stop"],
                      history=state["history"], extension=state["extension"])
        write_json(result_path, result)
        emit(run_dir, stage, "completed", f"Best validation IoU {state['best']:.6f}, {state['stop']}")
        return result


def export_best(path, model, stage, cohorts, state):
    temporary = path.with_suffix(".pth.tmp")
    save_checkpoint(temporary, model, state["epoch"], WIDTH, state["best"], {
        "moab_stage": stage,
        "instance_area_band": SIZE_BANDS.get(stage),
        "checkpoint_selection_metric": "full_validation_global_pixel_iou",
        "split": {"train": cohorts["base" if stage == "base" else "experts"], "val": cohorts["val"]},
    })
    temporary.replace(path)


def load_models(run_dir: Path, device):
    return [load_checkpoint(run_dir / name / "best_model.pth", device)[0].eval()
            for name in ("base", "small", "large")]
