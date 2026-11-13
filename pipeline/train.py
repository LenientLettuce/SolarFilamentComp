"""Train the reference UNet3Plus on cached 256x256 tiles.

Differences from ``old/AnalyzeFilaments.ipynb``, each fixing a problem found in review:

* the split is by file name (``pipeline.data``), so validation files never appear in training;
* by default only tiles that contain a filament are used. ``--neg-ratio N`` adds
  up to N on-disk, annotation-free tiles per positive tile;
* tiles come from the persistent cache (``pipeline/cache.py``), one sample per annotator drawing;
* four of eight square-tile orientations per epoch by default, using flips and 90-degree rotations.

Training defaults to per-tile 0.2 BCE + 0.8 Soft IoU and triangular cyclical LR.
Use --loss bce_dice --lr-schedule constant to reproduce baseline objectives. Optional model compilation
and fused Adam use the optimizations measured by UNet_Training_Optimizations.ipynb.
Checkpoints always store the original model's weights for ordinary inference.
With --ddp, multiple CUDA GPUs use one process each (NCCL), a shared global batch
size, and rank-zero validation/checkpointing. One GPU keeps the ordinary path.

    python -m pipeline.train --epochs 10 --out-dir runs/unet3plus4_cat4_levels5_ds_tiles256
    python -m pipeline.train --compile --fused-adam --out-dir runs/unet3plus4_cat4_levels5_ds_tiles256_compile_fused
    python -m pipeline.train --ddp --compile --fused-adam --out-dir runs/unet3plus4_cat4_levels5_ds_tiles256_ddp
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import time
from datetime import timedelta
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from tqdm.auto import tqdm

from pipeline.bce_targets import (
    DISPUTED_BCE_TARGETS,
    LEGACY_DISPUTED_BCE_TARGETS,
    DisputedBCETileDataset,
    bce_cache_path,
    build_bce_cache,
    load_bce_targets,
)
from pipeline.cache import (
    NEGATIVE_TILE_POLICY,
    RASTERIZER,
    CachedFilamentTileDataset,
    build_cache,
    default_cache_path,
    eligible_negative_tile_ids,
    sample_ids_for_source_images,
)
from pipeline.data import (
    ANNOTATION_PATH,
    PROJECT_ROOT,
    OUTPUT_ROOT,
    CACHE_DIR,
    TRAIN_IMAGES,
    TILE_SIZE,
    data_fraction,
    fraction_subset,
    image_ids_for_files,
    load_coco,
    load_or_make_split,
)
from pipeline.models import BCESoftIoULoss, BCEDiceLoss, ModelWithLoss, UNet3Plus, UNet3PlusLoss, build_model
from pipeline.crops import CROP_POLICY
from pipeline.metrics import metrics_from_counts
from pipeline.annotation_policy import prepare_training_annotations

CHECKPOINT_SELECTION_METRIC = "mean_validation_tile_iou"

def tile_sample_ids(cache_path, image_ids, neg_ratio, rng, max_tiles=None, *, coco=None,
                    images_dir=TRAIN_IMAGES) -> list[str]:
    """Select positives and a seeded sample of eligible negatives without replacement."""
    image_ids = list(image_ids)
    chosen = sample_ids_for_source_images(cache_path, image_ids, only_positive=True)
    requested = round(neg_ratio * len(chosen))
    if requested:
        if coco is None:
            coco = load_coco()
        negatives = eligible_negative_tile_ids(cache_path, image_ids, coco, images_dir)
        count = min(requested, len(negatives))
        chosen.extend(rng.choice(negatives, size=count, replace=False).tolist())
    rng.shuffle(chosen)
    return chosen[:max_tiles] if max_tiles is not None else chosen


def flip_rotate(image, mask, *extra_masks):
    """Apply one sampled flip and rotation to the image and every target."""
    k = int(torch.randint(0, 4, ()))
    return orient_tile((image, mask, *extra_masks), k, torch.rand(()) < 0.5)


def orient_tile(tensors, turns, mirror):
    if mirror:
        tensors = tuple(tensor.flip(-1) for tensor in tensors)
    if turns:
        tensors = tuple(torch.rot90(tensor, turns, (-2, -1)) for tensor in tensors)
    return tensors


class SampledTileOrientations(Dataset):
    """Expose four distinct orientations per square tile, redrawn each epoch."""

    def __init__(self, dataset, seed):
        self.dataset = dataset
        self.seed = seed
        # Persistent workers need to see the new choices before each epoch's iterator starts.
        self.orientations = torch.empty((len(dataset), 4), dtype=torch.uint8).share_memory_()
        self.set_epoch(0)

    def set_epoch(self, epoch):
        generator = torch.Generator().manual_seed(self.seed + epoch)
        order = torch.rand((len(self.dataset), 8), generator=generator).argsort(dim=1)
        self.orientations.copy_(order[:, :4])

    def __len__(self):
        return 4 * len(self.dataset)

    def __getitem__(self, index):
        tile_index, slot = divmod(index, 4)
        orientation = int(self.orientations[tile_index, slot])
        mirror, turns = divmod(orientation, 4)
        return orient_tile(self.dataset[tile_index], turns, mirror)

    def close(self):
        self.dataset.close()


def save_checkpoint(path, model, epoch, base_ch, val_iou=None, extra=None):
    # Notebook format (cell 25) plus pipeline metadata.
    m = model
    # Strip training/loss, compilation and parallel wrappers from saved weights.
    wrappers = (nn.DataParallel, nn.parallel.DistributedDataParallel)
    data_parallel = False
    while isinstance(m, (*wrappers, ModelWithLoss)) or hasattr(m, "_orig_mod"):
        if isinstance(m, wrappers):
            data_parallel |= isinstance(m, nn.DataParallel)
            m = m.module
        elif isinstance(m, ModelWithLoss):
            m = m.model
        else:
            m = m._orig_mod
    architecture = {"model_type": "unet", "batch_norm_backend": getattr(m, "batch_norm_backend", "cudnn")}
    if isinstance(m, UNet3Plus):
        architecture = {"model_type": "unet3plus", "cat_channels": m.cat_channels,
                        "deep_supervision": m.deep_supervision, "levels": m.levels,
                        "batch_norm_backend": m.batch_norm_backend, "fusion_order": m.fusion_order}
    torch.save({
        "model_state_dict": m.state_dict(),
        "in_channels": 1,
        "out_channels": 1,
        "base_ch": base_ch,
        "val_iou": float(val_iou) if val_iou is not None else -1.0,
        "epoch": int(epoch),
        "threshold": 0.5,
        "data_parallel": data_parallel,
        "tile_size": TILE_SIZE,
        **(extra or {}),
        **architecture,
    }, path)


def profile_callback(trace_path):
    """Export a bounded diagnostic trace plus synchronization/layout summaries."""
    trace_path = Path(trace_path)
    trace_path.parent.mkdir(parents=True, exist_ok=True)

    def save(profiler):
        profiler.export_chrome_trace(str(trace_path))
        watched = {"aten::item", "aten::_local_scalar_dense", "aten::contiguous", "aten::clone",
                   "aten::copy_", "aten::_to_copy"}
        rows = [dict(operation=event.key, calls=event.count, cpu_time_us=event.cpu_time_total,
                     device_time_us=event.device_time_total)
                for event in profiler.key_averages()
                if event.key in watched or event.key.startswith("pipeline/")]
        trace_path.with_suffix(".summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")

    return save


def tile_confusion_counts(logits, masks):
    # Preserve float32 sigmoid rounding at 0.5: tiny negative logits can round
    # to exactly 0.5, so logits >= 0 would change the reference hard masks.
    pred = logits.detach().float().sigmoid() >= 0.5
    target = masks > 0.5
    dims = tuple(range(1, pred.ndim))
    tp = (pred & target).sum(dims).double()
    predicted_area = pred.sum(dims).double()
    target_area = target.sum(dims).double()
    fp, fn = predicted_area - tp, target_area - tp
    tn = pred[0].numel() - predicted_area - fn
    return tp, fp, fn, tn


def deadline_stop_ready(lr_scheduler, state, expired):
    """Latch expiry and finish the current triangular cycle, across epochs.

    Constant LR retains batch-level stopping. At an existing cycle boundary
    no additional cycle is needed; update zero still guarantees one full cycle.
    """
    if not expired and not state:
        return False
    if lr_scheduler is None:
        return expired
    cycle_updates = int(lr_scheduler.total_size)
    update = lr_scheduler.last_epoch
    if "stop_after_update" not in state:
        state["stop_after_update"] = max(1, math.ceil(update / cycle_updates)) * cycle_updates
    return update >= state["stop_after_update"]


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None, max_batches=None, desc="",
              distributed=False, progress=True, return_metrics=False, deadline=None, ensure_batch=False,
              deadline_check_steps=1, progress_interval=5.0, model_with_loss=False,
              profile_trace=None, profile_steps=0, lr_scheduler=None, deadline_state=None, legacy_dice=False):
    """Train/evaluate, measuring mean tile IoU and pooled pixel counts.

    Returns (loss, mean tile IoU) or a full metrics dictionary. Historical
    experiments can explicitly request their original Dice measurement.
    Deadline collectives run on a shared batch schedule, every N completed steps
    plus the first opportunity after the guaranteed batch and CLR boundaries.
    With CLR, expiry is latched and training finishes the current full cycle.
    Pass the same deadline_state across epochs to preserve that stop target.
    """
    if deadline_check_steps < 1:
        raise ValueError("deadline_check_steps must be positive.")
    training = optimizer is not None
    deadline_state = {} if deadline_state is None else deadline_state
    optimizer_steps = amp_skipped_updates = 0
    lr_start = optimizer.param_groups[0]["lr"] if training else 0.0
    lr_last_used = lr_start
    model.train(training)
    use_amp = device.type == "cuda"
    if use_amp:
        torch.cuda.reset_peak_memory_stats(device)
    # loss, tile IoU sum, TP, FP, FN, TN, tiles; optional historical Dice sum
    totals = torch.zeros(7 + legacy_dice, dtype=torch.float64, device=device)
    n_batches = min(len(loader), max_batches) if max_batches else len(loader)
    processed_batches = 0
    budget_expired = False
    last_display = time.monotonic() if progress else None
    # One reusable collective flag; single-process runs do not need a GPU flag.
    stop_flag = (torch.zeros((), dtype=torch.int32, device=device)
                 if distributed and training and deadline is not None else None)
    profiling = profile_trace is not None and profile_steps > 0
    profiler = (torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU] +
                   ([torch.profiler.ProfilerActivity.CUDA] if use_amp else []),
        schedule=torch.profiler.schedule(wait=0, warmup=0, active=profile_steps, repeat=1),
        on_trace_ready=profile_callback(profile_trace), record_shapes=True, profile_memory=True,
    ) if profiling else nullcontext())
    record = torch.profiler.record_function if profiling else lambda name: nullcontext()
    with torch.set_grad_enabled(training), profiler as prof:
        bar = tqdm(loader, total=n_batches, desc=desc, mininterval=progress_interval, disable=not progress)
        for batch_idx, (imgs, masks, *loss_targets) in enumerate(bar, 1):
            if batch_idx > n_batches:
                break
            cycle_boundary = (lr_scheduler is not None and lr_scheduler.last_epoch > 0
                              and lr_scheduler.last_epoch % int(lr_scheduler.total_size) == 0)
            check_due = (processed_batches % deadline_check_steps == 0 or bool(deadline_state)
                         or cycle_boundary or (ensure_batch and batch_idx == 2))
            if training and deadline is not None and check_due and not (ensure_batch and batch_idx == 1):
                # Any worker can expire the shared soft budget. Every rank takes
                # the same branch before entering DDP forward/backward collectives.
                with record("pipeline/deadline_check"):
                    # Include queued GPU work before sampling the CPU clock.
                    # Otherwise a fast CPU can enqueue many unchecked batches,
                    # invalidating the documented N-step overrun allowance.
                    if use_amp:
                        torch.cuda.current_stream(device).synchronize()
                    stop = time.monotonic() >= deadline
                    if distributed:
                        stop_flag.fill_(int(stop))
                        dist.all_reduce(stop_flag, op=dist.ReduceOp.MAX)
                        stop = bool(stop_flag.item())
                if deadline_stop_ready(lr_scheduler, deadline_state, stop):
                    budget_expired = True
                    break
            if training:
                # Release the previous step's gradient storage before forward
                # activations and CUDA Graph workspaces reach their peak.
                optimizer.zero_grad(set_to_none=True)
            imgs = imgs.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
            masks = masks.to(device, non_blocking=True)
            loss_targets = tuple(target.to(device, non_blocking=True) for target in loss_targets)
            if hasattr(model, "_orig_mod") and hasattr(torch.compiler, "cudagraph_mark_step_begin"):
                torch.compiler.cudagraph_mark_step_begin()
            outputs = None
            with record("pipeline/forward_loss"), torch.autocast(
                    device_type=device.type, dtype=torch.float16, enabled=use_amp):
                if model_with_loss:
                    loss, logits = model(imgs, masks, *loss_targets)
                else:
                    outputs = model(imgs)
                    loss = criterion(outputs, masks, *loss_targets)
                    logits = outputs[0] if isinstance(outputs, (tuple, list)) else outputs
            with record("pipeline/backward_step"):
                if training:
                    scaler.scale(loss).backward()
                    used_lr = optimizer.param_groups[0]["lr"]
                    old_scale = scaler.get_scale() if lr_scheduler is not None else None
                    scaler.step(optimizer)
                    scaler.update()
                    if lr_scheduler is None or scaler.get_scale() >= old_scale:
                        optimizer_steps += 1
                        lr_last_used = used_lr
                        if lr_scheduler is not None:
                            lr_scheduler.step()
                    else:
                        amp_skipped_updates += 1
            with record("pipeline/metrics"), torch.no_grad():
                tp, fp, fn, tn = tile_confusion_counts(logits, masks)
                union = tp + fp + fn
                iou = torch.where(union > 0, tp / union.clamp_min(1), 1.0)
                bs = imgs.size(0)
                totals[:7] += torch.stack([loss.detach().double() * bs, iou.sum(),
                                           tp.sum(), fp.sum(), fn.sum(), tn.sum(), tp.new_tensor(bs)])
                if legacy_dice:
                    denom = 2 * tp + fp + fn
                    totals[7] += torch.where(denom > 0, 2 * tp / denom.clamp_min(1), 1.0).sum()
                if progress and time.monotonic() - last_display >= progress_interval:
                    with record("pipeline/progress_display"):
                        display_iou = (totals[1] / totals[6]).item()
                        bar.set_postfix(IoU=f"{display_iou:.4f}", refresh=False)
                    last_display = time.monotonic()
                processed_batches += 1
            # Do not keep the previous graph's outputs alive while the next
            # forward executes. In CUDA Graph Trees these references also
            # constrain which private-pool storage can be safely reused.
            del outputs, logits, loss, imgs, masks, loss_targets
            del tp, fp, fn, tn, union, iou
            if profiling:
                prof.step()
        bar.close()
    peaks = (torch.tensor([torch.cuda.max_memory_allocated(device), torch.cuda.max_memory_reserved(device)],
                          dtype=torch.float64, device=device) / 2**30 if use_amp else torch.zeros(2, device=device))
    if distributed:
        metric_device = device if dist.get_backend() == "nccl" else torch.device("cpu")
        totals = totals.to(metric_device)
        dist.all_reduce(totals)
        dist.all_reduce(peaks, op=dist.ReduceOp.MAX)
    # One small host transfer after all epoch reductions, including memory peaks.
    total_loss, total_iou, tp, fp, fn, tn, seen, peak_allocated, peak_reserved, *legacy = torch.cat(
        (totals[:7], peaks.to(totals), totals[7:])).tolist()
    if not seen:
        if training and deadline is not None:
            return None
        raise ValueError("No tiles were processed in this epoch.")
    metrics = metrics_from_counts(tp, fp, fn, tn)
    metrics.update(global_iou=metrics["iou"], loss=total_loss / seen, iou=total_iou / seen, tiles=int(seen),
                   completed_epoch=processed_batches == len(loader), time_budget_reached=budget_expired,
                   peak_allocated_gib=peak_allocated, peak_reserved_gib=peak_reserved)
    # Keep identical metric keys in train/validation for DDP metric broadcast.
    metrics.update(optimizer_steps=optimizer_steps, amp_skipped_updates=amp_skipped_updates,
                   lr_start=lr_start, lr_last_used=lr_last_used,
                   lr_next=optimizer.param_groups[0]["lr"] if training else 0.0)
    if legacy_dice:
        metrics['dice'] = legacy[0] / seen
        metrics['global_dice'] = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 1.0
    return metrics if return_metrics else (metrics['loss'], metrics['dice' if legacy_dice else 'iou'])


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, help="default run name includes the training annotation policy")
    p.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    p.add_argument("--split-path", type=Path, help="optional saved file split; defaults to the repository split")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--max-training-minutes", type=float, default=None,
                   help="soft runtime budget excluding cache preparation; finish the current CLR cycle, validate and save; "
                        "constant LR stops after a batch; --epochs remains a hard cap")
    p.add_argument("--deadline-check-steps", type=int, default=16,
                   help="check the shared budget every N steps, also immediately after the guaranteed first batch; "
                        "CLR finishes the current cycle after expiry; constant LR may overrun by N steps plus validation/saving")
    p.add_argument("--profile-steps", type=int, default=0,
                   help="diagnose the first N training steps per rank with CPU/CUDA traces and layout-copy summaries; "
                        "0 disables profiling; profiling adds overhead")
    p.add_argument("--batch-size", type=int, default=16,
                   help="global batch size; split evenly between DDP workers")
    p.add_argument("--model", choices=("unet3plus", "unet"), default="unet3plus")
    p.add_argument("--base-ch", type=int, default=4)
    p.add_argument("--cat-ch", type=int, default=4, help="UNet3Plus channels per full-scale path")
    p.add_argument("--levels", type=int, choices=range(2, 6), default=5,
                   help="UNet3Plus encoder levels; 5 matches the comparison notebook")
    p.add_argument("--deep-supervision", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--fusion-order", choices=("project_first", "resize_first"), default="project_first",
                   help="UNet3Plus projects before upsampling by default; resize_first restores the original decoder")
    p.add_argument("--batch-norm-backend", choices=("native", "cudnn"), default="native",
                   help="native CUDA BatchNorm by default; cudnn restores ordinary PyTorch dispatch")
    p.add_argument("--loss", choices=("bce_soft_iou", "bce_dice"), default="bce_soft_iou",
                   help="0.2 BCE + 0.8 per-tile Soft IoU (smooth=0.5), or the model's baseline BCE/Dice")
    p.add_argument("--bce-targets", choices=("binary", DISPUTED_BCE_TARGETS, LEGACY_DISPUTED_BCE_TARGETS),
                   help="target mode; bce_soft_iou defaults to shared targets for both loss terms")
    p.add_argument("--tile-augmentation", choices=("half", "random"), default="half",
                   help="four distinct orientations per training tile per epoch, or one random orientation")
    p.add_argument("--lr", type=float, default=1e-4, help="learning rate for the constant schedule")
    p.add_argument("--lr-schedule", choices=("cyclic", "constant"), default="cyclic")
    p.add_argument("--clr-min-lr", type=float, default=1e-4)
    p.add_argument("--clr-max-lr", type=float, default=5e-3)
    p.add_argument("--clr-half-cycle-epochs", type=float, default=2.0,
                   help="epochs per rising/falling half-cycle, measured in successful optimizer updates")
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=False,
                   help="compile the model for training; compilation is reused across epochs")
    p.add_argument("--compile-loss", action=argparse.BooleanOptionalAction, default=True,
                   help="with --compile, include the loss in the compiled region; "
                        "--no-compile-loss restores model-only compilation")
    p.add_argument("--compile-mode", choices=("default", "reduce-overhead", "max-autotune",
                                             "max-autotune-no-cudagraphs"), default="default",
                   help="max-autotune-no-cudagraphs tunes kernels without CUDA Graph workspace pools")
    p.add_argument("--fused-adam", action=argparse.BooleanOptionalAction, default=False,
                   help="use fused Adam on CUDA, independently of model compilation")
    p.add_argument("--ddp", action=argparse.BooleanOptionalAction, default=False,
                   help="launch one process per CUDA GPU when two or more are visible")
    p.add_argument("--ddp-backend", choices=("auto", "nccl", "gloo"), default="auto",
                   help="auto selects NCCL for CUDA, Gloo for CPU; CUDA DDP requires NCCL")
    p.add_argument("--ddp-init-file", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--neg-ratio", type=float, default=0.0,
                   help="on-disk, annotation-free tiles per positive tile (0 = filament tiles only)")
    p.add_argument("--annotation-policy", choices=("ratio2", "none"), default="ratio2",
                   help="training targets: ratio2 keeps the single mask below 2x fragment-union area, "
                        "otherwise retains fragments; one-to-one pairs below 50%% foreground "
                        "agreement within 3px keep the smaller mask; validation stays original")
    p.add_argument("--max-train-tiles", type=int)
    p.add_argument("--max-val-tiles", type=int, help="optional cap; defaults to all selected validation tiles")
    p.add_argument("--max-batches", type=int, help="cap batches per epoch (smoke tests)")
    p.add_argument("--num-workers", type=int, default=0, help="DataLoader workers per training process")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-fraction", type=data_fraction, default=1.0,
                   help="fraction of train/validation files to use, from 0 (skip) to 1 (all)")
    args = p.parse_args(argv)
    if args.bce_targets is None:
        args.bce_targets = DISPUTED_BCE_TARGETS if args.loss == "bce_soft_iou" else "binary"
    if args.bce_targets != "binary" and args.loss != "bce_soft_iou":
        p.error(f"--bce-targets {args.bce_targets} requires --loss bce_soft_iou")
    if not math.isfinite(args.neg_ratio) or args.neg_ratio < 0:
        p.error("--neg-ratio must be finite and nonnegative")
    if args.out_dir is None:
        run_name = f'unet3plus4_cat4_levels5_ds_tiles256_{args.annotation_policy}_bn_{args.batch_norm_backend}_{args.fusion_order}_{args.loss}_{args.lr_schedule}'
        if args.neg_ratio:
            run_name += f'_diskneg{args.neg_ratio}'
        if args.bce_targets != "binary":
            run_name += f'_{args.bce_targets}'
        if args.tile_augmentation == "half":
            run_name += '_four_orientations'
        args.out_dir = OUTPUT_ROOT / 'runs' / (run_name + '_val_iou')
    return args


def make_lr_scheduler(optimizer, args, updates_per_epoch):
    """Triangular cycles; step only after successful optimizer updates, never validation."""
    if args.lr_schedule == "constant":
        return None, {"mode": "constant", "lr": args.lr}
    if not (math.isfinite(args.clr_min_lr) and math.isfinite(args.clr_max_lr)
            and 0 < args.clr_min_lr < args.clr_max_lr):
        raise ValueError("Require finite 0 < --clr-min-lr < --clr-max-lr.")
    if not math.isfinite(args.clr_half_cycle_epochs) or args.clr_half_cycle_epochs <= 0:
        raise ValueError("--clr-half-cycle-epochs must be positive and finite.")
    if updates_per_epoch < 1:
        raise ValueError("Cyclical LR requires nonempty training data.")
    half_updates = max(1, round(args.clr_half_cycle_epochs * updates_per_epoch))
    scheduler = torch.optim.lr_scheduler.CyclicLR(
        optimizer, base_lr=args.clr_min_lr, max_lr=args.clr_max_lr,
        step_size_up=half_updates, step_size_down=half_updates,
        mode="triangular", cycle_momentum=False)
    return scheduler, dict(mode="triangular", min_lr=args.clr_min_lr, max_lr=args.clr_max_lr,
                          half_cycle_epochs=args.clr_half_cycle_epochs,
                          half_cycle_updates=half_updates, cycle_momentum=False)


def check_optimization_support(args, device):
    """Fail before cache construction when a requested optimization is unavailable."""
    if args.fused_adam and device.type != "cuda":
        raise RuntimeError("This pipeline enables fused Adam on CUDA only. Use --no-fused-adam on CPU.")
    if args.compile:
        check_compile_support(device)


def check_compile_support(device):
    if not callable(getattr(torch, "compile", None)):
        raise RuntimeError("Model compilation requires PyTorch 2.x. Use --no-compile to run eagerly.")
    if device.type == "cuda":
        try:
            import triton  # noqa: F401 -- CUDA Inductor dependency, checked before training
        except ImportError as exc:
            package = "triton-windows" if os.name == "nt" else "triton"
            raise RuntimeError(
                f"CUDA compilation requires Triton in this Python environment. Install {package} "
                "matching your PyTorch version, "
                "restart the notebook kernel, or use --no-compile. Fused Adam can run without compilation."
            ) from exc


def _worker_main(argv=None) -> Path | None:
    args = parse_args(argv)
    if args.data_fraction == 0:
        print("Training skipped: data fraction is 0.")
        return None
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world > 1 and not args.ddp:
        raise ValueError("Multiple workers require --ddp; otherwise they would overwrite the same run.")
    rank = int(os.environ.get("RANK", "0")) if world > 1 else 0
    local_rank = int(os.environ.get("LOCAL_RANK", "0")) if world > 1 else 0
    if args.batch_size < 1 or args.batch_size % world:
        raise ValueError("The global --batch-size must be positive and divisible by the DDP world size.")
    device = torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")
    check_optimization_support(args, device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if world > 1:
        backend = ddp_backend(device, args.ddp_backend)
        init_method = ("file:///" + args.ddp_init_file.resolve().as_posix().lstrip("/")
                       if args.ddp_init_file else "env://")
        print(f"Initializing DDP rank {rank}/{world} on {device} with {backend}", flush=True)
        dist.init_process_group(backend, init_method=init_method, rank=rank, world_size=world,
                                timeout=timedelta(minutes=30))
    try:
        return train_run(args, device, rank, world)
    finally:
        if world > 1 and dist.is_initialized():
            dist.destroy_process_group()


def ddp_backend(device, backend="auto"):
    if not dist.is_available():
        raise RuntimeError("This PyTorch build does not include distributed training.")
    if device.type == "cuda":
        if backend == "gloo" or not dist.is_nccl_available():
            raise RuntimeError("CUDA DDP in this pipeline requires NCCL. Use a CUDA PyTorch build on "
                               "Linux/WSL2 or Kaggle with multiple GPUs, or disable DDP (--no-ddp / USE_DDP=False).")
        return "nccl"
    if backend == "nccl" or not dist.is_gloo_available():
        raise RuntimeError("CPU DDP requires the Gloo backend.")
    return "gloo"


def train_run(args, device, rank=0, world=1):
    if args.epochs < 1:
        raise ValueError("--epochs must be positive.")
    if args.deadline_check_steps < 1 or args.profile_steps < 0:
        raise ValueError("--deadline-check-steps must be positive and --profile-steps nonnegative.")
    if args.max_training_minutes is not None and (not math.isfinite(args.max_training_minutes)
                                                  or args.max_training_minutes <= 0):
        raise ValueError("--max-training-minutes must be a finite positive number.")
    distributed = world > 1
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    if rank == 0:
        args.out_dir.mkdir(parents=True, exist_ok=True)

    coco = load_coco()
    # Only rank zero may create the shared split and SQLite cache.
    def get_split():
        return load_or_make_split(coco, args.split_path) if args.split_path else load_or_make_split(coco)
    if rank == 0:
        split = get_split()
    if distributed:
        dist.barrier()
    if rank != 0:
        split = get_split()
    split = {**split, **{key: fraction_subset(split[key], args.data_fraction, args.seed)
                        for key in ("train", "val")}}
    train_image_ids = image_ids_for_files(coco, split["train"])
    val_image_ids = image_ids_for_files(coco, split["val"])
    if rank == 0:
        training_annotation_path, policy_summary = prepare_training_annotations(
            ANNOTATION_PATH, split['train'], args.cache_dir, args.annotation_policy)
        (args.out_dir/'annotation_policy.json').write_text(json.dumps(policy_summary, indent=2), encoding='utf-8')
        print('Training annotation policy:', json.dumps(policy_summary), flush=True)
    if distributed:
        dist.barrier()
    if rank != 0:
        training_annotation_path, policy_summary = prepare_training_annotations(
            ANNOTATION_PATH, split['train'], args.cache_dir, args.annotation_policy)
    cache_path = default_cache_path(args.cache_dir, training_annotation_path, TILE_SIZE,
                                    dense_image_ids=train_image_ids)
    soft_bce = args.bce_targets != "binary"
    if rank == 0:
        print(json.dumps(build_cache(training_annotation_path, TRAIN_IMAGES, cache_path, tile_size=TILE_SIZE,
                                     source_image_ids=train_image_ids + val_image_ids,
                                     dense_image_ids=train_image_ids)), flush=True)
        if soft_bce:
            build_bce_cache(cache_path, training_annotation_path, split["train"], args.bce_targets)
    if distributed:
        dist.barrier()

    train_ids = tile_sample_ids(cache_path, train_image_ids,
                                args.neg_ratio, rng, args.max_train_tiles, coco=coco)
    val_ids = tile_sample_ids(cache_path, val_image_ids,
                              args.neg_ratio, rng, args.max_val_tiles, coco=coco)
    if rank == 0:
        print(f"device={device} train tiles={len(train_ids)} val tiles={len(val_ids)}", flush=True)
    if not train_ids or not val_ids:
        raise ValueError("Selected data contains no positive training or validation tiles; increase --data-fraction.")

    loader_kwargs = dict(batch_size=args.batch_size // world, num_workers=args.num_workers,
                         pin_memory=device.type == "cuda", persistent_workers=args.num_workers > 0)
    transform = flip_rotate if args.tile_augmentation == "random" else None
    if soft_bce:
        bce_targets = load_bce_targets(bce_cache_path(cache_path, args.bce_targets))
        dataset = DisputedBCETileDataset(cache_path, train_ids, bce_targets, transform=transform)
        if rank == 0:
            print(f"Shared BCE targets for {sum(tile in bce_targets for tile in train_ids)} fitting tiles", flush=True)
    else:
        dataset = CachedFilamentTileDataset(cache_path, train_ids, transform=transform)
    if args.tile_augmentation == "half":
        dataset = SampledTileOrientations(dataset, args.seed)
    if rank == 0:
        print(f"Tile augmentation={args.tile_augmentation}; training samples per epoch={len(dataset)}", flush=True)
    sampler = (DistributedSampler(dataset, num_replicas=world, rank=rank, seed=args.seed, drop_last=False)
               if distributed else None)
    train_loader = DataLoader(dataset, shuffle=sampler is None, sampler=sampler, **loader_kwargs)
    # Rank zero evaluates the exact full validation selection with the original
    # global batch size. Other ranks wait for its metrics, without padded samples.
    val_loader = (DataLoader(CachedFilamentTileDataset(cache_path, val_ids), shuffle=False,
                            **{**loader_kwargs, "batch_size": args.batch_size}) if rank == 0 else None)

    training_start = time.monotonic()  # exclude split/cache preparation
    deadline = (training_start + args.max_training_minutes * 60
                if args.max_training_minutes is not None else None)
    raw_model = build_model(args.model, base_ch=args.base_ch, cat_channels=args.cat_ch,
                            deep_supervision=args.deep_supervision, levels=args.levels,
                            batch_norm_backend=args.batch_norm_backend, fusion_order=args.fusion_order).to(device)
    raw_model = raw_model.to(memory_format=torch.channels_last)
    optimizer = torch.optim.Adam(raw_model.parameters(), lr=args.lr,
                                 **({"fused": True} if args.fused_adam else {}))
    criterion = (BCESoftIoULoss(shared_targets=args.bce_targets == DISPUTED_BCE_TARGETS)
                 if args.loss == "bce_soft_iou" else
                 UNet3PlusLoss() if args.model == "unet3plus" else BCEDiceLoss())
    updates_per_epoch = min(len(train_loader), args.max_batches) if args.max_batches else len(train_loader)
    lr_scheduler, lr_schedule = make_lr_scheduler(optimizer, args, updates_per_epoch)
    compiled_loss = args.compile and args.compile_loss
    # Wrapping DDP before compilation lets Dynamo optimize its gradient buckets.
    # The optimizer keeps the original parameters throughout all epochs.
    model = raw_model
    if compiled_loss:
        # DataParallel must gather heads BEFORE the scalar loss, so an uneven
        # final batch retains the same per-tile weighting as the eager path.
        if not distributed and device.type == "cuda" and torch.cuda.device_count() > 1:
            model = nn.DataParallel(model)
        model = ModelWithLoss(model, criterion)
    if distributed:
        model = nn.parallel.DistributedDataParallel(
            model, device_ids=[device.index] if device.type == "cuda" else None)
    if args.compile:
        model = torch.compile(model, mode=args.compile_mode)
    if distributed:
        torch.manual_seed(args.seed + rank)  # independent augmentation streams, shared initial weights
    if not compiled_loss and not distributed and device.type == "cuda" and torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
    if rank == 0:
        print(f"model={args.model} DDP={distributed} world_size={world} global_batch={args.batch_size} "
              f"batch_per_process={args.batch_size // world} compile={args.compile} "
              f"compile_loss={compiled_loss} mode={args.compile_mode if args.compile else 'eager'} "
              f"fused_adam={args.fused_adam} batch_norm={args.batch_norm_backend} "
              f"deadline_check_steps={args.deadline_check_steps}", flush=True)
        if args.compile:
            print("The first compiled batches and new batch shapes may include compilation.", flush=True)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")

    meta = {"annotation_policy": args.annotation_policy, "annotation_policy_metadata": policy_summary,
            "bce_targets": args.bce_targets,
            "tile_augmentation": args.tile_augmentation,
            "training_crops": CROP_POLICY,
            "loss": ("bce_soft_iou" if args.loss == "bce_soft_iou" else
                     "per_tile_bce_dice_smooth1_mean_heads" if args.model == "unet3plus" else "legacy_bce_dice"),
            "loss_config": (dict(bce=0.2, soft_iou=0.8, iou_smooth=0.5,
                                 overlap_aggregation="per_tile_then_equal_head_mean")
                            if args.loss == "bce_soft_iou" else None),
            "lr_schedule": lr_schedule,
            "split": split, "neg_ratio": args.neg_ratio, "cache_path": str(cache_path),
            "negative_tile_policy": NEGATIVE_TILE_POLICY if args.neg_ratio else None,
            "mask_rasterizer": RASTERIZER,
            "data_fraction": args.data_fraction, "seed": args.seed,
            "compiled": args.compile, "compile_mode": args.compile_mode if args.compile else None,
            "compiled_loss": compiled_loss, "batch_norm_backend": args.batch_norm_backend,
            "deadline_check_steps": args.deadline_check_steps,
            "fused_adam": args.fused_adam, "batch_size": args.batch_size, "lr": args.lr,
            "epochs": args.epochs, "ddp": distributed, "world_size": world,
            "max_training_minutes": args.max_training_minutes,
            "time_budget_stop": "cycle_end" if lr_scheduler is not None else "batch",
            "ddp_backend": dist.get_backend() if distributed else None,
            "sampler_padding": sampler.total_size - len(dataset) if distributed else 0,
            "metric_aggregation": "mean_tile_iou_and_pooled_pixel_confusion",
            "checkpoint_selection_metric": CHECKPOINT_SELECTION_METRIC,
            "metric_threshold": 0.5}
    best_path, last_path = args.out_dir / "best_model.pth", args.out_dir / "last_model.pth"
    history, best_iou = [], -1.0
    deadline_state = {}
    try:
        for epoch in range(1, args.epochs + 1):
            start = time.time()
            if args.tile_augmentation == "half" and epoch > 1:
                dataset.set_epoch(epoch - 1)
            if sampler is not None:
                sampler.set_epoch(epoch)
            train_metrics = run_epoch(model, train_loader, criterion, device, optimizer, scaler,
                                      args.max_batches, f"epoch {epoch:02d} train",
                                      distributed=distributed, progress=rank == 0, return_metrics=True,
                                      deadline=deadline, ensure_batch=epoch == 1,
                                      deadline_check_steps=args.deadline_check_steps, model_with_loss=compiled_loss,
                                      profile_trace=(args.out_dir / f"profile_rank{rank}.json"
                                                     if epoch == 1 and args.profile_steps else None),
                                      profile_steps=args.profile_steps, lr_scheduler=lr_scheduler,
                                      deadline_state=deadline_state)
            if train_metrics is None:
                break
            val_metrics = None
            if rank == 0:
                val_metrics = run_epoch(raw_model if distributed else model, val_loader, criterion, device,
                                        max_batches=args.max_batches, desc=f"epoch {epoch:02d} val",
                                        return_metrics=True, model_with_loss=compiled_loss and not distributed)
            if distributed:
                # All ranks must make the same best-checkpoint decision.
                metric_device = device if dist.get_backend() == "nccl" else torch.device("cpu")
                keys = list(train_metrics)
                metrics = torch.tensor([val_metrics[k] for k in keys] if rank == 0 else [0.] * len(keys),
                                       dtype=torch.float64, device=metric_device)
                dist.broadcast(metrics, src=0)
                val_metrics = dict(zip(keys, metrics.tolist()))
            val_iou = val_metrics["iou"]
            history.append({"epoch": epoch,
                            **{f"train_{k}": v for k, v in train_metrics.items()},
                            **{f"val_{k}": v for k, v in val_metrics.items()},
                            "minutes": (time.time() - start) / 60})
            if rank == 0:
                pd.DataFrame(history).to_csv(args.out_dir / "training_history.csv", index=False)
                checkpoint_meta = {**meta,
                                   "lr_scheduler_state_dict": (lr_scheduler.state_dict() if lr_scheduler else None),
                                   "train_metrics": train_metrics, "val_metrics": val_metrics,
                                   "training_elapsed_minutes": (time.monotonic() - training_start) / 60}
                save_checkpoint(last_path, model, epoch, args.base_ch, val_iou, checkpoint_meta)
                if val_iou > best_iou:
                    best_iou = val_iou
                    save_checkpoint(best_path, model, epoch, args.base_ch, val_iou, checkpoint_meta)
                print(f"epoch {epoch:02d} train_loss={train_metrics['loss']:.4f} "
                      f"train_IoU={train_metrics['iou']:.4f} val_loss={val_metrics['loss']:.4f} "
                      f"val_IoU={val_metrics['iou']:.4f} precision={val_metrics['precision']:.4f} "
                      f"recall={val_metrics['recall']:.4f} FPR={val_metrics['false_positive_rate']:.6f} "
                      f"LR={train_metrics.get('lr_start', optimizer.param_groups[0]['lr']):.2e}->"
                      f"{train_metrics.get('lr_next', optimizer.param_groups[0]['lr']):.2e} "
                      f"train_peak_VRAM={train_metrics.get('peak_allocated_gib', 0):.2f}GiB "
                      f"train_peak_reserved={train_metrics.get('peak_reserved_gib', 0):.2f}GiB "
                      f"best_IoU={best_iou:.4f}", flush=True)
            if distributed:
                dist.barrier()
            # A rank-zero decision avoids one worker starting the next epoch
            # while another exits after a slow validation/checkpoint write.
            expired = deadline is not None and time.monotonic() >= deadline
            if distributed:
                stop_flag = torch.tensor(int(expired), device=metric_device)
                dist.broadcast(stop_flag, src=0)
                expired = bool(stop_flag.item())
            stop = train_metrics["time_budget_reached"] or deadline_stop_ready(lr_scheduler, deadline_state, expired)
            if stop:
                if rank == 0:
                    print("Training time budget reached; continuing with best_model.pth "
                          f"(best validation IoU={best_iou:.4f}).", flush=True)
                break
        return best_path
    finally:
        # Compiled frames may outlive this call in a notebook. Release SQLite
        # readers explicitly instead of waiting for dataset garbage collection.
        dataset.close()
        if val_loader is not None:
            val_loader.dataset.close()


def launch_training(argv=None, *, processes=None) -> Path | None:
    """Notebook-safe local launcher: independent Python workers, one per GPU.

    ``processes`` can override the detected count (also useful for CPU/Gloo checks).
    Worker output is kept in rank-specific logs; rank zero is streamed live.
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(argv)
    if args.data_fraction == 0 or int(os.environ.get("WORLD_SIZE", "1")) > 1 or not args.ddp:
        return _worker_main(argv)
    detected = torch.cuda.device_count() if torch.cuda.is_available() else 0
    world = max(detected, 1) if processes is None else processes
    if world < 1:
        raise ValueError("DDP requires at least one process.")
    if world == 1:
        print("One device available: using the single-process training path; DDP activates with 2+ GPUs.")
        return _worker_main(argv)
    if args.batch_size < 1 or args.batch_size % world:
        raise ValueError("The global --batch-size must be positive and divisible by the number of DDP processes.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    check_optimization_support(args, device)
    ddp_backend(device, args.ddp_backend)
    if device.type == "cuda" and world > torch.cuda.device_count():
        raise ValueError("DDP needs one visible CUDA GPU per worker process.")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    workers, logs = [], []

    def stop_workers():
        for process in workers:
            if process.poll() is None:
                try:
                    if os.name == "nt":
                        process.kill()
                    else:
                        os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass  # worker exited between poll() and the termination request
        for process in workers:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                if os.name == "nt":
                    process.kill()
                else:
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait()

    def emit(text):
        # Windows terminals may use cp1252 while worker logs contain UTF-8 bars.
        encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
        print(text.encode(encoding, errors="replace").decode(encoding), end="", flush=True)

    # A new FileStore for every launch avoids stale rendezvous files and does
    # not depend on a notebook-safe multiprocessing entry point or TCPStore.
    with tempfile.TemporaryDirectory(prefix="solar_ddp_") as temporary:
        init_file = Path(temporary) / "rendezvous"
        try:
            for rank in range(world):
                log_path = args.out_dir / f"ddp_rank{rank}.log"
                log = log_path.open("w", encoding="utf-8")
                logs.append(log)
                env = os.environ.copy()
                for name in ("MASTER_ADDR", "MASTER_PORT", "GROUP_RANK", "ROLE_RANK", "ROLE_WORLD_SIZE"):
                    env.pop(name, None)
                env.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(world),
                           LOCAL_WORLD_SIZE=str(world), PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
                env.setdefault("OMP_NUM_THREADS", "1")
                command = [sys.executable, "-m", "pipeline.train", *argv,
                           "--ddp-init-file", str(init_file)]
                workers.append(subprocess.Popen(command, cwd=PROJECT_ROOT, env=env, stdout=log,
                                                stderr=subprocess.STDOUT, start_new_session=os.name != "nt"))
            print(f"Started {world} DDP workers. Logs: {args.out_dir / 'ddp_rank*.log'}", flush=True)
            with (args.out_dir / "ddp_rank0.log").open(encoding="utf-8", errors="replace") as output:
                while True:
                    text = output.read()
                    if text:
                        emit(text)
                    codes = [process.poll() for process in workers]
                    failed = next((rank for rank, code in enumerate(codes) if code not in (None, 0)), None)
                    if failed is not None:
                        stop_workers()
                        detail = (args.out_dir / f"ddp_rank{failed}.log").read_text(encoding="utf-8", errors="replace")
                        raise RuntimeError(f"DDP rank {failed} exited with code {codes[failed]}. "
                                           f"Inspect {args.out_dir / f'ddp_rank{failed}.log'}\n{detail[-4000:]}")
                    if all(code is not None for code in codes):
                        emit(output.read())
                        break
                    time.sleep(0.2)
        except BaseException:
            stop_workers()
            raise
        finally:
            for log in logs:
                log.close()
    return args.out_dir / "best_model.pth"


def main(argv=None) -> Path | None:
    return launch_training(argv)


if __name__ == "__main__":
    main()
