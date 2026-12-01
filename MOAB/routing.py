"""Learn which overlapping native-resolution tiles should reach the segmenters."""

from itertools import product

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from pipeline.bce_targets import shared_segmentation_target
from pipeline.cache import _rasterize_mask
from pipeline.data import (IMAGE_SIZE, TILE_SIZE, TRAIN_IMAGES, annotations_by_drawing,
                           drawings_by_file, load_gray)
from pipeline.predict import tile_starts

from MOAB.storage import save_torch


STRIDE = 192
DOWNSAMPLE = 4
THUMB_SIDE = IMAGE_SIZE // DOWNSAMPLE
PATCH_SIDE = TILE_SIZE // DOWNSAMPLE
COORDS = tuple(product(tile_starts(IMAGE_SIZE, TILE_SIZE, STRIDE), repeat=2))


def crop(array, coord, side=TILE_SIZE):
    y, x = coord
    return array[..., y:y + side, x:x + side]


def thumbnail(image):
    if image.shape != (IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(f"Expected {IMAGE_SIZE}×{IMAGE_SIZE} inputs, got {image.shape}")
    return cv2.resize(image, (THUMB_SIDE, THUMB_SIDE), interpolation=cv2.INTER_AREA)


def thumb_crop(image, index):
    y, x = COORDS[index]
    return crop(image, (y // DOWNSAMPLE, x // DOWNSAMPLE), PATCH_SIDE)


class DrawingTargets:
    def __init__(self, coco):
        self.drawings = drawings_by_file(coco)
        self.annotations = annotations_by_drawing(coco)

    def masks(self, name):
        return [_rasterize_mask(IMAGE_SIZE, IMAGE_SIZE, self.annotations.get(drawing, ()))
                for drawing in self.drawings[name]]

    def occupancy(self, name):
        mask = np.logical_or.reduce(self.masks(name))
        return np.array([crop(mask, coord).any() for coord in COORDS])

    def shared_target(self, name):
        return shared_segmentation_target(self.masks(name))


class TileRouter(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(2, 12, 5, stride=2, padding=2), nn.SiLU(),
            nn.Conv2d(12, 20, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(20, 24, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=1), nn.SiLU(),
        )
        self.classifier = nn.Sequential(nn.Linear(48, 24), nn.SiLU(), nn.Linear(24, 1))

    def forward(self, patches):
        contrast = (patches - F.avg_pool2d(patches, 9, stride=1, padding=4,
                                          count_include_pad=False)) * 12
        features = self.encoder(torch.cat((patches, contrast), dim=1))
        pooled = torch.cat((features.mean((2, 3)), features.amax((2, 3))), dim=1)
        return self.classifier(pooled).squeeze(1)


@torch.inference_mode()
def tile_scores(router, image, device):
    thumb = thumbnail(image)
    patches = np.stack([thumb_crop(thumb, index) for index in range(len(COORDS))])
    patches = torch.from_numpy(patches).to(device, dtype=torch.float32).unsqueeze(1).div_(255)
    return torch.cat([router(batch).sigmoid() for batch in patches.split(48)]).cpu().numpy()


def fit_router(run_dir, targets, cohorts, settings, device, emit):
    path = run_dir / "router.pth"
    torch.manual_seed(settings["seed"] + 10)
    router = TileRouter().to(device)
    if path.exists():
        saved = torch.load(path, map_location=device, weights_only=True)
        router.load_state_dict(saved["model"])
        return router.eval(), saved["threshold"]
    emit(run_dir, "router", "started", "Learning filament crop selection")
    names = cohorts["experts"]
    thumbs = np.empty((len(names), THUMB_SIDE, THUMB_SIDE), np.uint8)
    labels = np.empty((len(names), len(COORDS)), dtype=bool)
    for index, name in enumerate(names):
        thumbs[index] = thumbnail(load_gray(TRAIN_IMAGES / name))
        labels[index] = targets.occupancy(name)
    positive = int(labels.sum())
    if not 0 < positive < labels.size:
        raise ValueError("Router fitting needs both occupied and empty crops.")
    positive_weight = torch.tensor((labels.size - positive) / positive, device=device)
    optimizer = torch.optim.AdamW(router.parameters(), lr=.002)
    rng = np.random.default_rng(settings["seed"] + 10)
    for epoch in range(1 if settings["smoke"] else 8):
        order = rng.permutation(labels.size)
        if settings["smoke"]:
            order = order[:96]
        losses = []
        for offset in range(0, len(order), 48):
            indexes = order[offset:offset + 48]
            frames, tiles = np.divmod(indexes, len(COORDS))
            patches = np.stack([thumb_crop(thumbs[frame], index) for frame, index in zip(frames, tiles)])
            inputs = torch.from_numpy(patches).to(device, dtype=torch.float32).unsqueeze(1).div_(255)
            expected = torch.from_numpy(labels[frames, tiles]).to(device, dtype=torch.float32)
            optimizer.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(router(inputs), expected, pos_weight=positive_weight)
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
        print(f"Router epoch {epoch + 1}: loss {torch.stack(losses).mean().item():.5f}", flush=True)
    router.eval()
    scores = np.stack([tile_scores(router, load_gray(TRAIN_IMAGES / name), device)
                       for name in cohorts["calibration"]])
    truth = np.stack([targets.occupancy(name) for name in cohorts["calibration"]])
    if not truth.any() or not np.isfinite(scores).all():
        raise ValueError("Router calibration needs positive crops and finite scores.")
    # Use a lower order statistic so at least 99.5% of positive calibration crops are routed.
    threshold = float(np.quantile(scores[truth], .005, method="lower"))
    routed = scores >= threshold
    recall = float(routed[truth].mean())
    fraction = float(routed.mean())
    save_torch(path, dict(model=router.state_dict(), threshold=threshold,
                          calibration_tile_recall=recall, calibration_routed_fraction=fraction))
    emit(run_dir, "router", "completed",
         f"Calibration crop recall {recall:.2%}, selected {fraction:.2%} of crops")
    return router, threshold
