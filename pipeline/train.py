"""Train the notebook U-Net on cached 256x256 tiles.

Differences from ``old/AnalyzeFilaments.ipynb``, each fixing a problem found in review:

* the split is by file name (``pipeline.data``), so validation files never appear in training;
* by default only tiles that contain a filament are used: the model's job is "a filament
  is here, outline it". ``--neg-ratio N`` adds N empty tiles per filament tile, if the
  validation PQ shows too many false filaments on empty disk;
* tiles come from the persistent cache (``filament_cache.py``), one sample per annotator drawing;
* random flips and 90-degree rotations (the metric ignores chirality, so mirroring is safe).

Training loop, loss, optimizer, AMP and checkpoint format follow the notebook.

    python -m pipeline.train --epochs 10 --out-dir runs/unet32_tiles256
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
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
from pipeline.models import BCEDiceLoss, UNet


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
    m = model.module if isinstance(model, nn.DataParallel) else model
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
    }, path)


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None, max_batches=None, desc=""):
    """One pass over ``loader``; trains when ``optimizer`` is given. Returns (mean loss, mean tile Dice)."""
    training = optimizer is not None
    model.train(training)
    use_amp = device.type == "cuda"
    total_loss = total_dice = seen = 0.0
    n_batches = min(len(loader), max_batches) if max_batches else len(loader)
    with torch.set_grad_enabled(training):
        for batch_idx, (imgs, masks) in enumerate(tqdm(loader, total=n_batches, desc=desc, mininterval=5), 1):
            if batch_idx > n_batches:
                break
            imgs = imgs.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
            masks = masks.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(imgs)
                loss = criterion(logits, masks)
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
    return total_loss / max(seen, 1), total_dice / max(seen, 1)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "runs" / "unet32_tiles256")
    p.add_argument("--cache-dir", type=Path, default=PROJECT_ROOT / "cache")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--base-ch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--neg-ratio", type=float, default=0.0, help="empty tiles per positive tile (0 = filament tiles only)")
    p.add_argument("--max-train-tiles", type=int)
    p.add_argument("--max-val-tiles", type=int, help="optional cap; defaults to all selected validation tiles")
    p.add_argument("--max-batches", type=int, help="cap batches per epoch (smoke tests)")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-fraction", type=data_fraction, default=1.0,
                   help="fraction of train/validation files to use, from 0 (skip) to 1 (all)")
    return p.parse_args(argv)


def main(argv=None) -> Path | None:
    args = parse_args(argv)
    if args.data_fraction == 0:
        print("Training skipped: data fraction is 0.")
        return None
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    args.out_dir.mkdir(parents=True, exist_ok=True)

    coco = load_coco()
    split = load_or_make_split(coco)
    split = {**split, **{key: fraction_subset(split[key], args.data_fraction, args.seed)
                        for key in ("train", "val")}}
    train_image_ids = image_ids_for_files(coco, split["train"])
    val_image_ids = image_ids_for_files(coco, split["val"])
    cache_path = default_cache_path(args.cache_dir, ANNOTATION_PATH, TILE_SIZE)
    print(json.dumps(build_cache(ANNOTATION_PATH, TRAIN_IMAGES, cache_path, tile_size=TILE_SIZE,
                                 source_image_ids=train_image_ids + val_image_ids)), flush=True)

    train_ids = tile_sample_ids(cache_path, train_image_ids,
                                args.neg_ratio, rng, args.max_train_tiles)
    val_ids = tile_sample_ids(cache_path, val_image_ids,
                              args.neg_ratio, rng, args.max_val_tiles)
    print(f"device={device} train tiles={len(train_ids)} val tiles={len(val_ids)}", flush=True)
    if not train_ids or not val_ids:
        raise ValueError("Selected data contains no positive training or validation tiles; increase --data-fraction.")

    loader_kwargs = dict(batch_size=args.batch_size, num_workers=args.num_workers,
                         pin_memory=device.type == "cuda", persistent_workers=args.num_workers > 0)
    train_loader = DataLoader(CachedFilamentTileDataset(cache_path, train_ids, transform=flip_rotate),
                              shuffle=True, **loader_kwargs)
    val_loader = DataLoader(CachedFilamentTileDataset(cache_path, val_ids), shuffle=False, **loader_kwargs)

    model = UNet(in_channels=1, out_channels=1, base_ch=args.base_ch).to(device)
    model = model.to(memory_format=torch.channels_last)
    if torch.cuda.device_count() > 1:  # e.g. Kaggle T4 x2
        model = nn.DataParallel(model)
    criterion = BCEDiceLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")

    meta = {"split": split, "neg_ratio": args.neg_ratio, "cache_path": str(cache_path),
            "data_fraction": args.data_fraction, "seed": args.seed}
    best_path, last_path = args.out_dir / "best_model.pth", args.out_dir / "last_model.pth"
    history, best_dice = [], -1.0
    for epoch in range(1, args.epochs + 1):
        start = time.time()
        train_loss, _ = run_epoch(model, train_loader, criterion, device, optimizer, scaler,
                                  args.max_batches, f"epoch {epoch:02d} train")
        val_loss, val_dice = run_epoch(model, val_loader, criterion, device,
                                       max_batches=args.max_batches, desc=f"epoch {epoch:02d} val")
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                        "val_dice": val_dice, "minutes": (time.time() - start) / 60})
        pd.DataFrame(history).to_csv(args.out_dir / "training_history.csv", index=False)
        save_checkpoint(last_path, model, epoch, args.base_ch, val_dice, meta)
        if val_dice > best_dice:
            best_dice = val_dice
            save_checkpoint(best_path, model, epoch, args.base_ch, val_dice, meta)
        print(f"epoch {epoch:02d} train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
              f"val_tile_dice={val_dice:.4f} best={best_dice:.4f}", flush=True)
    return best_path


if __name__ == "__main__":
    main()
