"""Learn a filament-spine heatmap and propose native expert crops from it."""

from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from MOAB.routing import COORDS
from pipeline.data import IMAGE_SIZE, TILE_SIZE


INPUT_SIDE = IMAGE_SIZE // 2
MAP_SIDE = INPUT_SIDE
MAP_STRIDE = IMAGE_SIZE // MAP_SIDE
TILE_MAP_SIDE = TILE_SIZE // MAP_STRIDE
TILE_ROWS, TILE_COLS = np.asarray(COORDS).T // MAP_STRIDE
DEFAULT_WIDTH = 16
SPINE_REGION_SETTINGS = dict(seed_threshold=0.002, growth_threshold=0.0000005, max_growth_px=32)


def preprocess(image):
    raw = cv2.resize(image, (INPUT_SIDE, INPUT_SIDE), interpolation=cv2.INTER_AREA)
    pixels = raw.astype(np.float32)
    dark = cv2.GaussianBlur(pixels, (0, 0), 8) - cv2.GaussianBlur(pixels, (0, 0), 1)
    texture = np.sqrt(cv2.boxFilter(dark**2, -1, (31, 31)) + 1.5)
    contrast = np.clip(128 + 32 * dark / texture, 0, 255).astype(np.uint8)
    return np.stack((raw, contrast))


def spine_target(spines):
    target = np.zeros((MAP_SIDE, MAP_SIDE), dtype=np.uint8)
    for spine in spines:
        points = np.rint(np.asarray(spine).reshape(-1, 2) / MAP_STRIDE).astype(np.int32)
        if len(points) == 1:
            cv2.circle(target, tuple(points[0]), 3, 1, -1)
        elif len(points) > 1:
            cv2.polylines(target, [points], False, 1, 7)
    return target


def block(inputs, outputs, stride=1):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, stride, 1, bias=False),
        nn.BatchNorm2d(outputs), nn.SiLU(),
        nn.Conv2d(outputs, outputs, 3, padding=1, bias=False),
        nn.BatchNorm2d(outputs), nn.SiLU(),
    )


class SpineProposal(nn.Module):
    def __init__(self, width=DEFAULT_WIDTH):
        super().__init__()
        first, second, third, context = (width * level for level in range(1, 5))
        self.encode1 = block(2, first, 2)
        self.encode2 = block(first, second, 2)
        self.encode3 = block(second, third, 2)
        self.context = block(third, context, 2)
        self.decode3 = block(context + third, third)
        self.decode2 = block(third + second, second)
        self.decode1 = block(second + first, first)
        self.output = nn.Conv2d(first, 4, 1)
        nn.init.constant_(self.output.bias, -4.)

    def forward(self, pixels):
        first = self.encode1(pixels)
        second = self.encode2(first)
        third = self.encode3(second)
        value = self.context(third)
        for decoder, skip in ((self.decode3, third), (self.decode2, second), (self.decode1, first)):
            value = F.interpolate(value, size=skip.shape[-2:], mode='bilinear', align_corners=False)
            value = decoder(torch.cat((value, skip), dim=1))
        return F.pixel_shuffle(self.output(value), 2)


def image_tensor(images, device):
    return torch.from_numpy(images).to(device=device, dtype=torch.float32,
                                       memory_format=torch.channels_last).div_(255)


@torch.inference_mode()
def predict_heatmap(model, pixels, device):
    batch = image_tensor(pixels[None], device)
    with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == 'cuda'):
        direct = model(batch)[0, 0].float().sigmoid()
        flipped = model(batch.flip(-1))[0, 0].float().sigmoid().flip(-1)
    return ((direct + flipped) / 2).cpu().numpy()


def grow_spine_regions(heatmap, image_shape, *, seed_threshold, growth_threshold, max_growth_px):
    """Yield (top, left, mask) for each independently grown spine seed."""
    height, width = image_shape
    full = cv2.resize(heatmap, (width, height), interpolation=cv2.INTER_LINEAR)
    _, seeds, stats, _ = cv2.connectedComponentsWithStats(
        (full >= seed_threshold).astype(np.uint8), connectivity=8
    )
    for index, (x, y, seed_width, seed_height, _) in enumerate(stats[1:], 1):
        left, top = max(0, x - max_growth_px), max(0, y - max_growth_px)
        right = min(width, x + seed_width + max_growth_px)
        bottom = min(height, y + seed_height + max_growth_px)
        region = np.s_[top:bottom, left:right]
        distance = cv2.distanceTransform((seeds[region] != index).astype(np.uint8), cv2.DIST_L2, 5)
        yield top, left, (distance <= max_growth_px) & (full[region] >= growth_threshold)


def predict_spine_regions(model, image, device, settings=None):
    """Predict potentially overlapping spine proposals from a native grayscale frame."""
    heatmap = predict_heatmap(model, preprocess(image), device)
    return grow_spine_regions(heatmap, image.shape, **(SPINE_REGION_SETTINGS if settings is None else settings))


def tile_support(response):
    # Score each tile by its strongest local support across a short spine segment.
    local_support = cv2.blur(response, (11, 11))
    return np.array([local_support[y:y + TILE_MAP_SIDE, x:x + TILE_MAP_SIDE].max()
                     for y, x in zip(TILE_ROWS, TILE_COLS, strict=True)])


def tile_scores(model, pixels, device):
    return tile_support(predict_heatmap(model, pixels, device))


def checkpoint_model(state, device):
    model = SpineProposal(state.get('width', DEFAULT_WIDTH)).to(device, memory_format=torch.channels_last)
    model.load_state_dict(state['model'])
    return model.eval().requires_grad_(False)


class SpineRouter:
    """Keep native router scoring and threshold, replacing its ridge candidates."""

    def __init__(self, native_router, checkpoint, device):
        state = torch.load(Path(checkpoint), map_location='cpu', weights_only=True)
        self.native_router = native_router
        self.model = checkpoint_model(state, device)
        self.spine_cutoff = state['spine_cutoff']
        self.last_count = None

    def select_indices(self, image, threshold, device):
        router = self.native_router
        if image.shape != (IMAGE_SIZE, IMAGE_SIZE) or image.dtype != np.uint8:
            raise ValueError('Expected native 2048x2048 uint8 input.')
        if float(threshold) != router.config['threshold']:
            raise ValueError('Expected the frozen native router cutoff.')
        spines = tile_scores(self.model, preprocess(image), device)
        probabilities = router.score_tiles(router.native, image, COORDS, device)
        selected = np.flatnonzero((spines >= self.spine_cutoff) & (probabilities >= threshold))
        self.last_count = len(selected)
        return selected
