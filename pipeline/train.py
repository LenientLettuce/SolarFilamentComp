"""Train the reference UNet3Plus on cached 256x256 tiles.

Differences from ``old/AnalyzeFilaments.ipynb``, each fixing a problem found in review:

* the split is by file name (``pipeline.data``), so validation files never appear in training;
* by default only tiles that contain a filament are used: the model's job is "a filament
  is here, outline it". ``--neg-ratio N`` adds N empty tiles per filament tile, if the
  validation PQ shows too many false filaments on empty disk;
* tiles come from the persistent cache (``filament_cache.py``), one sample per annotator drawing;
* random flips and 90-degree rotations (the metric ignores chirality, so mirroring is safe).

UNet3Plus uses the comparison notebook's per-tile BCE/Dice and deep supervision.
The original U-Net remains available with --model unet; its loss is unchanged. Optional model compilation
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
import os
import signal
import subprocess
import sys
import tempfile
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm.auto import tqdm

from filament_cache import (
    CachedFilamentTileDataset,
    build_cache,
    default_cache_path,
    sample_ids_for_source_images,
)
from pipeline.data import (
    ANNOTATION_PATH,
    PROJECT_ROOT,
    TRAIN_IMAGES,
    TILE_SIZE,
    data_fraction,
    fraction_subset,
    image_ids_for_files,
    load_coco,
    load_or_make_split,
)
from pipeline.models import BCEDiceLoss, UNet3Plus, UNet3PlusLoss, build_model


def tile_sample_ids(cache_path, image_ids, neg_ratio, rng, max_tiles=None) -> list[str]:
    """All positive tiles plus ``neg_ratio`` empty tiles per positive one."""
    positives = sample_ids_for_source_images(cache_path, image_ids, only_positive=True)
    positive_set = set(positives)
    negatives = [s for s in sample_ids_for_source_images(cache_path, image_ids) if s not in positive_set]
    n_neg = min(len(negatives), int(round(neg_ratio * len(positives))))
    chosen = positives + (rng.choice(negatives, size=n_neg, replace=False).tolist() if n_neg else [])
    rng.shuffle(chosen)
    return chosen[:max_tiles] if max_tiles is not None else chosen


def flip_rotate(image, mask):
    """Same random flip + rot90 for image and mask. torch RNG is reseeded per DataLoader worker."""
    k = int(torch.randint(0, 4, ()))
    if torch.rand(()) < 0.5:
        image, mask = image.flip(-1), mask.flip(-1)
    return torch.rot90(image, k, (1, 2)), torch.rot90(mask, k, (1, 2))


def dice_coefficient(logits, targets, threshold=0.5, smooth=1e-7):
    # From the notebook (cell 12); computed in float32 outside autocast.
    preds = (torch.sigmoid(logits.float()) > threshold).float().view(-1)
    targets = targets.float().view(-1)
    intersection = (preds * targets).sum()
    return ((2. * intersection + smooth) / (preds.sum() + targets.sum() + smooth)).item()


def save_checkpoint(path, model, epoch, base_ch, val_dice=None, extra=None):
    # Notebook format (cell 25) plus pipeline metadata.
    m = model
    # Compilation and DataParallel can both wrap the original model. Saving the
    # unwrapped module avoids module./_orig_mod. prefixes in inference checkpoints.
    wrappers = (nn.DataParallel, nn.parallel.DistributedDataParallel)
    while isinstance(m, wrappers) or hasattr(m, "_orig_mod"):
        m = m.module if isinstance(m, wrappers) else m._orig_mod
    architecture = {"model_type": "unet"}
    if isinstance(m, UNet3Plus):
        architecture = {"model_type": "unet3plus", "cat_channels": m.cat_channels,
                        "deep_supervision": m.deep_supervision, "levels": m.levels}
    torch.save({
        "model_state_dict": m.state_dict(),
        "in_channels": 1,
        "out_channels": 1,
        "base_ch": base_ch,
        "val_dice": float(val_dice) if val_dice is not None else -1.0,
        "val_iou": -1.0,
        "epoch": int(epoch),
        "threshold": 0.5,
        "data_parallel": isinstance(model, nn.DataParallel),
        "tile_size": TILE_SIZE,
        **(extra or {}),
        **architecture,
    }, path)


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None, max_batches=None, desc="",
              distributed=False, progress=True):
    """One pass over ``loader``; trains when ``optimizer`` is given. Returns (mean loss, mean tile Dice)."""
    training = optimizer is not None
    model.train(training)
    use_amp = device.type == "cuda"
    total_loss = total_dice = seen = 0.0
    n_batches = min(len(loader), max_batches) if max_batches else len(loader)
    with torch.set_grad_enabled(training):
        for batch_idx, (imgs, masks) in enumerate(tqdm(loader, total=n_batches, desc=desc, mininterval=5,
                                                     disable=not progress), 1):
            if batch_idx > n_batches:
                break
            imgs = imgs.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
            masks = masks.to(device, non_blocking=True)
            if hasattr(model, "_orig_mod") and hasattr(torch.compiler, "cudagraph_mark_step_begin"):
                torch.compiler.cudagraph_mark_step_begin()
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                outputs = model(imgs)
                # UNet3PlusLoss explicitly casts each head and target to float32.
                loss = criterion(outputs, masks)
            logits = outputs[0] if isinstance(outputs, (tuple, list)) else outputs
            if training:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            bs = imgs.size(0)
            seen += bs
            total_loss += loss.item() * bs
            if not training:
                total_dice += dice_coefficient(logits, masks) * bs
    if distributed:
        metric_device = device if dist.get_backend() == "nccl" else torch.device("cpu")
        totals = torch.tensor([total_loss, total_dice, seen], dtype=torch.float64, device=metric_device)
        dist.all_reduce(totals)
        total_loss, total_dice, seen = totals.tolist()
    return total_loss / max(seen, 1), total_dice / max(seen, 1)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "runs" / "unet3plus4_cat4_levels5_ds_tiles256")
    p.add_argument("--cache-dir", type=Path, default=PROJECT_ROOT / "cache")
    p.add_argument("--split-path", type=Path, help="optional saved file split; defaults to the repository split")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=16,
                   help="global batch size; split evenly between DDP workers")
    p.add_argument("--model", choices=("unet3plus", "unet"), default="unet3plus")
    p.add_argument("--base-ch", type=int, default=4)
    p.add_argument("--cat-ch", type=int, default=4, help="UNet3Plus channels per full-scale path")
    p.add_argument("--levels", type=int, choices=range(2, 6), default=5,
                   help="UNet3Plus encoder levels; 5 matches the comparison notebook")
    p.add_argument("--deep-supervision", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=False,
                   help="compile the model for training; compilation is reused across epochs")
    p.add_argument("--compile-mode", choices=("default", "reduce-overhead", "max-autotune"), default="default")
    p.add_argument("--fused-adam", action=argparse.BooleanOptionalAction, default=False,
                   help="use fused Adam on CUDA, independently of model compilation")
    p.add_argument("--ddp", action=argparse.BooleanOptionalAction, default=False,
                   help="launch one process per CUDA GPU when two or more are visible")
    p.add_argument("--ddp-backend", choices=("auto", "nccl", "gloo"), default="auto",
                   help="auto selects NCCL for CUDA, Gloo for CPU; CUDA DDP requires NCCL")
    p.add_argument("--ddp-init-file", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--neg-ratio", type=float, default=0.0, help="empty tiles per positive tile (0 = filament tiles only)")
    p.add_argument("--max-train-tiles", type=int)
    p.add_argument("--max-val-tiles", type=int, help="optional cap; defaults to all selected validation tiles")
    p.add_argument("--max-batches", type=int, help="cap batches per epoch (smoke tests)")
    p.add_argument("--num-workers", type=int, default=0, help="DataLoader workers per training process")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-fraction", type=data_fraction, default=1.0,
                   help="fraction of train/validation files to use, from 0 (skip) to 1 (all)")
    return p.parse_args(argv)


def check_optimization_support(args, device):
    """Fail before cache construction when a requested optimization is unavailable."""
    if args.fused_adam and device.type != "cuda":
        raise RuntimeError("This pipeline enables fused Adam on CUDA only. Use --no-fused-adam on CPU.")
    if args.compile:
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
        backend = ddp_backend(args, device)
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


def ddp_backend(args, device):
    if not dist.is_available():
        raise RuntimeError("This PyTorch build does not include distributed training.")
    if device.type == "cuda":
        if args.ddp_backend == "gloo" or not dist.is_nccl_available():
            raise RuntimeError("CUDA DDP in this pipeline requires NCCL. Use a CUDA PyTorch build on "
                               "Linux/WSL2 or Kaggle with multiple GPUs, or disable DDP (--no-ddp / USE_DDP=False).")
        return "nccl"
    if args.ddp_backend == "nccl" or not dist.is_gloo_available():
        raise RuntimeError("CPU DDP requires the Gloo backend.")
    return "gloo"


def train_run(args, device, rank=0, world=1):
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
    cache_path = default_cache_path(args.cache_dir, ANNOTATION_PATH, TILE_SIZE)
    if rank == 0:
        print(json.dumps(build_cache(ANNOTATION_PATH, TRAIN_IMAGES, cache_path, tile_size=TILE_SIZE,
                                     source_image_ids=train_image_ids + val_image_ids)), flush=True)
    if distributed:
        dist.barrier()

    train_ids = tile_sample_ids(cache_path, train_image_ids,
                                args.neg_ratio, rng, args.max_train_tiles)
    val_ids = tile_sample_ids(cache_path, val_image_ids,
                              args.neg_ratio, rng, args.max_val_tiles)
    if rank == 0:
        print(f"device={device} train tiles={len(train_ids)} val tiles={len(val_ids)}", flush=True)
    if not train_ids or not val_ids:
        raise ValueError("Selected data contains no positive training or validation tiles; increase --data-fraction.")

    loader_kwargs = dict(batch_size=args.batch_size // world, num_workers=args.num_workers,
                         pin_memory=device.type == "cuda", persistent_workers=args.num_workers > 0)
    dataset = CachedFilamentTileDataset(cache_path, train_ids, transform=flip_rotate)
    sampler = (DistributedSampler(dataset, num_replicas=world, rank=rank, seed=args.seed, drop_last=False)
               if distributed else None)
    train_loader = DataLoader(dataset, shuffle=sampler is None, sampler=sampler, **loader_kwargs)
    # Rank zero evaluates the exact full validation selection with the original
    # global batch size. Other ranks wait for its metrics, without padded samples.
    val_loader = (DataLoader(CachedFilamentTileDataset(cache_path, val_ids), shuffle=False,
                            **{**loader_kwargs, "batch_size": args.batch_size}) if rank == 0 else None)

    raw_model = build_model(args.model, base_ch=args.base_ch, cat_channels=args.cat_ch,
                            deep_supervision=args.deep_supervision, levels=args.levels).to(device)
    raw_model = raw_model.to(memory_format=torch.channels_last)
    optimizer = torch.optim.Adam(raw_model.parameters(), lr=args.lr,
                                 **({"fused": True} if args.fused_adam else {}))
    # Wrapping DDP before compilation lets Dynamo optimize its gradient buckets.
    # The optimizer keeps the original parameters throughout all epochs.
    model = (nn.parallel.DistributedDataParallel(raw_model,
             device_ids=[device.index] if device.type == "cuda" else None) if distributed else raw_model)
    if args.compile:
        model = torch.compile(model, mode=args.compile_mode)
    if distributed:
        torch.manual_seed(args.seed + rank)  # independent augmentation streams, shared initial weights
    if not distributed and device.type == "cuda" and torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
    if rank == 0:
        print(f"model={args.model} DDP={distributed} world_size={world} global_batch={args.batch_size} "
              f"batch_per_process={args.batch_size // world} compile={args.compile} "
              f"mode={args.compile_mode if args.compile else 'eager'} fused_adam={args.fused_adam}", flush=True)
        if args.compile:
            print("The first compiled batches and new batch shapes may include compilation.", flush=True)
    criterion = UNet3PlusLoss() if args.model == "unet3plus" else BCEDiceLoss()
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")

    meta = {"loss": "per_tile_bce_dice_smooth1_mean_heads" if args.model == "unet3plus" else "legacy_bce_dice",
            "split": split, "neg_ratio": args.neg_ratio, "cache_path": str(cache_path),
            "data_fraction": args.data_fraction, "seed": args.seed,
            "compiled": args.compile, "compile_mode": args.compile_mode if args.compile else None,
            "fused_adam": args.fused_adam, "batch_size": args.batch_size, "lr": args.lr,
            "epochs": args.epochs, "ddp": distributed, "world_size": world,
            "ddp_backend": dist.get_backend() if distributed else None,
            "sampler_padding": sampler.total_size - len(dataset) if distributed else 0}
    best_path, last_path = args.out_dir / "best_model.pth", args.out_dir / "last_model.pth"
    history, best_dice = [], -1.0
    try:
        for epoch in range(1, args.epochs + 1):
            start = time.time()
            if sampler is not None:
                sampler.set_epoch(epoch)
            train_loss, _ = run_epoch(model, train_loader, criterion, device, optimizer, scaler,
                                      args.max_batches, f"epoch {epoch:02d} train",
                                      distributed=distributed, progress=rank == 0)
            val_loss = val_dice = 0.0
            if rank == 0:
                val_loss, val_dice = run_epoch(raw_model if distributed else model, val_loader, criterion, device,
                                              max_batches=args.max_batches, desc=f"epoch {epoch:02d} val")
            if distributed:
                metric_device = device if dist.get_backend() == "nccl" else torch.device("cpu")
                metrics = torch.tensor([val_loss, val_dice], dtype=torch.float64, device=metric_device)
                dist.broadcast(metrics, src=0)
                val_loss, val_dice = metrics.tolist()
            history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                            "val_dice": val_dice, "minutes": (time.time() - start) / 60})
            if rank == 0:
                pd.DataFrame(history).to_csv(args.out_dir / "training_history.csv", index=False)
                save_checkpoint(last_path, model, epoch, args.base_ch, val_dice, meta)
                if val_dice > best_dice:
                    best_dice = val_dice
                    save_checkpoint(best_path, model, epoch, args.base_ch, val_dice, meta)
                print(f"epoch {epoch:02d} train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
                      f"val_tile_dice={val_dice:.4f} best={best_dice:.4f}", flush=True)
            if distributed:
                dist.barrier()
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
    ddp_backend(args, device)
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
