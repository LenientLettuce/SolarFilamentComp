"""Native-resolution proposal, spine and mask experiment for the test notebook."""

from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
from importlib.util import find_spec
import json
import math
import os
from pathlib import Path
import random
from tempfile import NamedTemporaryFile
from time import monotonic

import cv2
import numpy as np
from pycocotools import mask as coco_mask
import torch
from torch import nn
from torch.nn import functional as F
from tqdm.auto import tqdm

from pipeline import data, evaluate
from pipeline.models import ConvBlock
from pipeline.predict import blend_window, selected_tile_coords
from pipeline.proposal_detector import loss_for as center_loss

# Keep the proposal key stable while changing spine and mask execution. Bump it when proposal fitting changes.
PROPOSAL_SOURCE_HASH = "9fb89aa58da538a75f572d29907a128d87f6e6382dfecf7f8aa3c7"
PRE_COMPILE_SOURCE_HASH = "d49d4c560d1b4335a5c098c6939f849561b0d3ecec8c14b992440f3106059e81"


@dataclass(frozen=True)
class Settings:
    proposal_channels: tuple = (12, 24, 40, 64)
    spine_channels: tuple = (12, 24, 48, 96)
    mask_channels: tuple = (16, 32, 64)
    epochs: tuple = (12, 8, 8)
    max_minutes: tuple = (None, None, None)
    batch_size: int = 8
    inference_batch: int = 8
    learning_rate: float = 1e-3
    core: int = 256
    halo: int = 64
    margin: int = 48
    tile: int = 256
    stride: int = 128
    proposal_threshold: float = 0.12
    max_proposals: int = 48
    spine_threshold: float = 0.30
    spine_scale: float = 0.75
    mask_threshold: float = 0.50
    mask_nms: float = 0.50
    min_area: int = 32
    spine_band: int = 32
    seed: int = 42
    max_steps: int | None = None
    compile_model: bool = True
    compile_mode: str = "default"

    def __post_init__(self):
        for widths in (self.proposal_channels, self.spine_channels, self.mask_channels):
            if not 2 <= len(widths) <= 6 or any(w < 1 for w in widths):
                raise ValueError("Give each stage 2–6 positive channel widths")
        if len(self.epochs) != 3 or min(self.epochs) < 1:
            raise ValueError("Set one positive epoch count per stage")
        if len(self.max_minutes) != 3 or any(
            limit is not None and (not math.isfinite(limit) or limit <= 0) for limit in self.max_minutes
        ):
            raise ValueError("Set each stage's time limit to None or positive finite minutes")
        if (self.core < 4 or self.core % 4 or self.halo < 0 or self.halo % 4
                or not 0 < self.stride <= self.tile or min(self.batch_size, self.inference_batch,
                self.max_proposals, self.min_area, self.learning_rate) <= 0
                or min(self.margin, self.spine_band) < 0
                or self.max_steps is not None and self.max_steps < 12):
            raise ValueError("Check tile geometry, batch sizes, learning rate and step limit (>=12)")
        if any(not 0 < p < 1 for p in (self.proposal_threshold, self.spine_threshold,
                                      self.mask_threshold, self.mask_nms)):
            raise ValueError("Thresholds must be strictly between zero and one")
        if not 0 < self.spine_scale <= 1:
            raise ValueError("Spine scale must be greater than zero and at most one")
        if self.compile_mode not in ("default", "max-autotune-no-cudagraphs"):
            raise ValueError("Use default or max-autotune-no-cudagraphs for Inductor compilation")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def file_digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def atomic_write(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = NamedTemporaryFile(dir=path.parent, delete=False)
    scratch = Path(temporary.name)
    try:
        with temporary:
            write(temporary)
        os.replace(scratch, path)
    finally:
        scratch.unlink(missing_ok=True)


def write_json(path, value):
    atomic_write(path, lambda handle: handle.write(json.dumps(value).encode()))


def json_rle(rle):
    return {"size": list(rle["size"]), "counts": rle["counts"].decode("ascii")}


def cache_annotation(annotation, shape):
    height, width = shape
    segmentation = annotation["segmentation"]
    if isinstance(segmentation, list):
        if not segmentation:
            return None
        rle = coco_mask.merge(coco_mask.frPyObjects(segmentation, height, width))
    elif isinstance(segmentation["counts"], list):
        rle = coco_mask.frPyObjects(segmentation, height, width)
    else:
        rle = dict(size=segmentation["size"], counts=segmentation["counts"].encode("ascii"))
    x, y, w, h = map(int, coco_mask.toBbox(rle))
    if not w or not h:
        return None
    points = np.array(annotation.get("spine", []), dtype=np.float32).reshape(-1, 2)
    if len(points):
        lengths = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        point = [np.interp(lengths[-1] / 2, lengths, axis) for axis in points.T]
    else:
        point = [x + (w - 1) / 2, y + (h - 1) / 2]
    center = [float(np.clip(point[0], x, x+w-1)), float(np.clip(point[1], y, y+h-1))]
    return dict(box=[x, y, x+w, y+h], center=center, spine=points.tolist(), rle=json_rle(rle))


class FrameCache:
    """Persist original pixels and per-drawing RLEs once per source image."""

    def __init__(self, directory, annotations, images):
        self.directory = Path(directory) / ("native_v1_" + file_digest(annotations)[:20])
        self.images = Path(images)
        self.coco = data.load_coco(annotations)
        self.drawings = data.drawings_by_file(self.coco)
        self.annotations = data.annotations_by_drawing(self.coco)

    def path(self, name):
        return self.directory / (name + ".npz")

    def prepare(self, names):
        signatures = {}
        for name in tqdm(sorted(set(names)), desc="Native frame cache"):
            image_path = self.images / name
            stat = image_path.stat()
            signature = [stat.st_size, stat.st_mtime_ns]
            signatures[name] = signature
            path = self.path(name)
            if path.is_file():
                try:
                    with np.load(path, allow_pickle=False) as stored:
                        if stored["signature"].tolist() == signature:
                            continue
                except (ValueError, OSError, EOFError, KeyError):
                    pass
            pixels = data.load_gray(image_path)
            drawings = []
            for drawing in self.drawings[name]:
                items = [cache_annotation(ann, pixels.shape)
                         for ann in self.annotations.get(drawing, [])]
                drawings.append([item for item in items if item is not None])
            atomic_write(path, lambda handle: np.savez_compressed(
                handle, image=pixels, drawings=json.dumps(drawings), signature=signature))
        return signatures

    def read(self, name):
        with np.load(self.path(name), allow_pickle=False) as stored:
            return stored["image"], json.loads(stored["drawings"].item())


class ProposalCNN(nn.Module):
    """Stride-four center heatmap and four center-to-box-edge distances."""

    def __init__(self, widths):
        super().__init__()
        inputs = 1
        blocks = []
        for index, width in enumerate(widths):
            blocks.extend([nn.Conv2d(inputs, width, 3, 2 if index < 2 else 1, 1),
                           nn.GroupNorm(1, width), nn.SiLU()])
            # Increasing dilations give the extent head more context for long filaments.
            dilation = 2 ** min(index, 4)
            blocks.extend([nn.Conv2d(width, width, 3, padding=dilation, dilation=dilation),
                           nn.GroupNorm(1, width), nn.SiLU()])
            inputs = width
        self.features = nn.Sequential(*blocks)
        self.center = nn.Conv2d(inputs, 1, 1)
        self.extent = nn.Conv2d(inputs, 4, 1)
        nn.init.constant_(self.center.bias, -4.2)
        nn.init.constant_(self.extent.bias, 2.0)

    def forward(self, pixels):
        features = self.features(pixels)
        return self.center(features), self.extent(features)


class SmallUNet(nn.Module):
    def __init__(self, widths):
        super().__init__()
        self.multiple = 2 ** (len(widths) - 1)
        self.encoder = nn.ModuleList(ConvBlock(a, b) for a, b in zip((2, *widths), widths))
        self.decoder = nn.ModuleList(ConvBlock(a+b, b) for a, b in zip(widths[:0:-1], widths[-2::-1]))
        self.output = nn.Conv2d(widths[0], 1, 1)

    def forward(self, pixels):
        h, w = pixels.shape[-2:]
        # Keep at least two pixels at the bottleneck for batch-size-one training.
        padded = [max(2 * self.multiple, n + (-n % self.multiple)) for n in (h, w)]
        padded_pixels = F.pad(pixels, (0, padded[1]-w, 0, padded[0]-h), mode="replicate")
        return self.forward_padded(padded_pixels)[..., :h, :w]

    def forward_padded(self, value):
        skips = []
        for block in self.encoder[:-1]:
            value = block(value)
            skips.append(value)
            value = F.max_pool2d(value, 2)
        value = self.encoder[-1](value)
        for block, skip in zip(self.decoder, reversed(skips)):
            up = F.interpolate(value, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            value = block(torch.cat((up, skip), dim=1))
        return self.output(value)


def proposal_tiles(image, cfg):
    height, width = image.shape
    core, halo = cfg.core, cfg.halo
    padded = np.pad(image, ((halo, halo + (-height % core)), (halo, halo + (-width % core))), mode="edge")
    side = core + 2 * halo
    return [(x, y, padded[y:y+side, x:x+side])
            for y in range(0, height, core) for x in range(0, width, core)]


def target_for_tile(shape, origin, instances, cfg):
    x, y = origin
    h, w = (n // 4 for n in shape)
    target = np.zeros((5, h, w), dtype=np.float32)
    for item in instances:
        cx, cy = item["center"]
        if not (x <= cx < x+cfg.core and y <= cy < y+cfg.core):
            continue
        ix, iy = int((cx-x+cfg.halo)//4), int((cy-y+cfg.halo)//4)
        x0, y0, x1, y1 = item["box"]
        anchor_x, anchor_y = x - cfg.halo + 4*ix + 2, y - cfg.halo + 4*iy + 2
        edges = np.maximum(0, [anchor_x-x0, anchor_y-y0, x1-anchor_x, y1-anchor_y])
        if target[0, iy, ix] < 1 or np.expm1(target[1:, iy, ix]).sum() < edges.sum()/4:
            target[1:, iy, ix] = np.log1p(edges / 4)
        gaussian_peak(target[0], ix, iy, 1.5)
    s = cfg.halo // 4
    return target[:, s:s+cfg.core//4, s:s+cfg.core//4]


def gaussian_peak(output, x, y, sigma):
    radius = int(np.ceil(3*sigma))
    x0, x1 = max(0, x-radius), min(output.shape[1], x+radius+1)
    y0, y1 = max(0, y-radius), min(output.shape[0], y+radius+1)
    yy, xx = np.ogrid[y0:y1, x0:x1]
    soft = np.exp(-((xx-x)**2 + (yy-y)**2) / (2*sigma**2))
    patch = output[y0:y1, x0:x1]
    np.maximum(patch, soft, out=patch)


def padded_crop(image, instance, margin, rng=None):
    height, width = image.shape
    x0, y0, x1, y1 = instance["box"]
    edges = np.full(4, margin)
    if rng is not None:
        edges = rng.integers(-max(1, margin//3), margin*2 + 1, size=4)
    cx, cy = instance["center"]
    return (max(0, min(int(cx), x0-edges[0])), max(0, min(int(cy), y0-edges[1])),
            min(width, max(int(cx)+1, x1+edges[2])), min(height, max(int(cy)+1, y1+edges[3])))


def spine_inputs(image, box, center):
    x0, y0, x1, y1 = box
    pixels = image[y0:y1, x0:x1].astype(np.float32) / 255
    hint = np.zeros_like(pixels)
    x, y = center
    gaussian_peak(hint, int(np.clip(round(x-x0), 0, x1-x0-1)),
                  int(np.clip(round(y-y0), 0, y1-y0-1)), 8)
    return np.stack([pixels, hint])


def spine_target(item, box):
    x0, y0, x1, y1 = box
    shape = (y1-y0, x1-x0)
    line = np.zeros(shape, dtype=np.uint8)
    points = np.rint(np.asarray(item["spine"] or [item["center"]]) - [x0, y0]).astype(np.int32)
    if len(points) > 1:
        cv2.polylines(line, [points], False, 1, thickness=1)
    else:
        cv2.circle(line, tuple(points[0]), 1, 1, -1)
    if not line.any():
        return line.astype(np.float32)
    distance = cv2.distanceTransform(1-line, cv2.DIST_L2, 3)
    return np.exp(-0.5 * (distance/2)**2)


def refinement_tiles(pixels, spine, cfg):
    band = spine >= cfg.spine_threshold
    if not band.any():
        return [], pixels, spine
    if cfg.spine_band:
        distance = cv2.distanceTransform((~band).astype(np.uint8), cv2.DIST_L2, 3)
        band = distance <= cfg.spine_band
    pad = tuple((0, max(0, cfg.tile-n)) for n in pixels.shape)
    return (selected_tile_coords(np.pad(band, pad), cfg.tile, cfg.stride),
            np.pad(pixels, pad, mode="edge"), np.pad(spine, pad))


def augment(arrays, rng):
    turns, flip = rng.integers(4), rng.integers(2)
    views = [np.rot90(a, turns, axes=(-2, -1)) for a in arrays]
    return [np.ascontiguousarray(a[..., ::-1] if flip else a) for a in views]


def mask_loss(logits, target):
    logits, target = logits.float(), target.float()
    probs = logits.sigmoid()
    bce = F.binary_cross_entropy_with_logits(logits, target)
    overlap = ((probs*target).sum((-2, -1)) + 0.5) / ((probs+target-probs*target).sum((-2, -1)) + 0.5)
    return 0.2*bce + 0.8*(1-overlap.mean())


def flip_proposal_frame(image, items, rng):
    # Box boundaries use exclusive max coordinates. Centers are pixel indices.
    horizontal, vertical = rng.integers(2, size=2)
    h, w = image.shape
    image = image[::(-1 if vertical else 1), ::(-1 if horizontal else 1)]
    flipped = []
    for item in items:
        x0, y0, x1, y1 = item["box"]
        x, y = item["center"]
        if horizontal:
            x0, x1, x = w-x1, w-x0, w-1-x
        if vertical:
            y0, y1, y = h-y1, h-y0, h-1-y
        flipped.append(dict(center=(x, y), box=(x0, y0, x1, y1)))
    return image, flipped


def tensor(array, device):
    return torch.from_numpy(np.ascontiguousarray(array)).to(device)


def amp(device):
    return torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda")


def resize_spine_input(value, scale):
    size = tuple(max(1, round(side*scale)) for side in value.shape[-2:])
    if size == value.shape[-2:]:
        return value
    return F.interpolate(value, size=size, mode="bilinear", align_corners=False, antialias=True)


@torch.no_grad()
def predict_spine(model, pixels, device, scale):
    inputs = resize_spine_input(tensor(pixels[None], device), scale)
    with amp(device):
        heatmap = model(inputs).float().sigmoid()
    if heatmap.shape[-2:] != pixels.shape[-2:]:
        heatmap = F.interpolate(heatmap, size=pixels.shape[-2:], mode="bilinear", align_corners=False)
    return heatmap[0, 0].cpu().numpy()


def examples(stage, cache, names, cfg, rng, device, spine_model):
    for name in rng.permutation(names):
        image, drawings = cache.read(name)
        if not drawings:
            continue
        # Choose one drawing of a frame per epoch so alternative IDs do not compete.
        items = drawings[rng.integers(len(drawings))]
        if stage == "proposal":
            image, items = flip_proposal_frame(image, items, rng)
            tiles = proposal_tiles(image, cfg)
            positives, negatives = [], []
            for x, y, tile in tiles:
                target = target_for_tile(tile.shape, (x, y), items, cfg)
                (positives if target[0].max() else negatives).append((tile, target))
            sample = rng.permutation(len(negatives))[:max(2, len(positives))]
            combined = positives + [negatives[i] for i in sample]
            for index in rng.permutation(len(combined)):
                tile, target = combined[index]
                yield tile[None].astype(np.float32)/255, target
            continue
        for index in rng.permutation(len(items)):
            item = items[index]
            box = padded_crop(image, item, cfg.margin, rng if rng.random() < 0.75 else None)
            pixels = spine_inputs(image, box, item["center"])
            if stage == "spine":
                yield augment((pixels, spine_target(item, box)[None]), rng)
                continue
            spine = predict_spine(spine_model, pixels, device, cfg.spine_scale) if rng.random() < 0.75 else None
            if spine is None or not (spine >= cfg.spine_threshold).any():
                spine = spine_target(item, box)
            coords, raw, hint = refinement_tiles(pixels[0], spine, cfg)
            if not coords:
                continue
            x0, y0, x1, y1 = box
            mask = coco_mask.decode(item["rle"])[y0:y1, x0:x1]
            mask = np.pad(mask, ((0, raw.shape[0]-mask.shape[0]), (0, raw.shape[1]-mask.shape[1])))
            for index in rng.permutation(len(coords)):
                y, x = coords[index]
                ys, xs = slice(y, y+cfg.tile), slice(x, x+cfg.tile)
                yield augment((np.stack([raw[ys, xs], hint[ys, xs]]), mask[None, ys, xs]), rng)


def batches(iterator, size):
    batch = []
    for sample in iterator:
        batch.append(sample)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


def fit_stage(stage, model, cache, names, cfg, device, path, spine_model=None):
    if path.is_file():
        report = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(report["state"])
        print(f"Reused {stage} checkpoint: {path.name}")
        return report["training"]
    index = ("proposal", "spine", "mask").index(stage)
    rng = np.random.default_rng(cfg.seed + index)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    history = []
    steps = []
    started = monotonic()
    limit = cfg.max_minutes[index]
    deadline = started + limit*60 if limit is not None else math.inf
    timed_out = False
    for epoch in range(cfg.epochs[index]):
        model.train()
        losses = []
        iterator = examples(stage, cache, names, cfg, rng, device, spine_model)
        size = 1 if stage == "spine" else cfg.batch_size
        progress = tqdm(batches(iterator, size), desc=f"{stage} epoch {epoch+1}/{cfg.epochs[index]}")
        for samples in progress:
            features, targets = (tensor(np.stack(values).astype(np.float32, copy=False), device)
                                 for values in zip(*samples))
            if stage == "spine":
                features = resize_spine_input(features, cfg.spine_scale)
                targets = resize_spine_input(targets, cfg.spine_scale)
            optimizer.zero_grad(set_to_none=True)
            with amp(device):
                if stage == "proposal":
                    center, extent = model(features)
                    s, n = cfg.halo//4, cfg.core//4
                    loss = center_loss(center[..., s:s+n, s:s+n], extent[..., s:s+n, s:s+n], targets)
                else:
                    loss = mask_loss(model(features), targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(loss.detach() if limit is None else float(loss.detach()))
            timed_out = monotonic() >= deadline
            if timed_out or (cfg.max_steps is not None and len(losses) >= cfg.max_steps):
                break
        progress.close()
        if limit is None and losses:
            losses = torch.stack(losses).cpu().tolist()
        if not losses or not np.isfinite(losses).all():
            raise RuntimeError(f"{stage} epoch {epoch+1} produced no finite training history")
        history.append(float(np.mean(losses)))
        steps.append(len(losses))
        print(f"{stage} epoch {epoch+1}: loss={history[-1]:.5f}, steps={len(losses)}")
        if timed_out:
            break
    training = dict(loss_by_epoch=history, steps_by_epoch=steps, epochs_run=len(history),
                    elapsed_minutes=(monotonic()-started)/60,
                    stop_reason="time_limit" if timed_out else "epoch_limit")
    if timed_out:
        print(f"{stage}: stopped after a batch at {training['elapsed_minutes']:.2f} minutes "
              f"(limit {limit:g} min)")
    atomic_write(path, lambda handle: torch.save({"state": model.state_dict(), "training": training}, handle))
    return training


@torch.no_grad()
def propose(image, model, cfg, device):
    height, width = image.shape
    proposals = []
    s, n = cfg.halo//4, cfg.core//4
    for tiles in batches(proposal_tiles(image, cfg), cfg.inference_batch):
        pixels = np.stack([tile for _, _, tile in tiles])[:, None].astype(np.float32)/255
        with amp(device):
            logits, offsets = model(tensor(pixels, device))
        heat = logits.float().sigmoid()
        peak = (heat >= cfg.proposal_threshold) & (heat == F.max_pool2d(heat, 5, 1, 2))
        heat = torch.where(peak, heat, 0)[..., s:s+n, s:s+n].cpu().numpy()
        distances = offsets[..., s:s+n, s:s+n].float().clamp(0, np.log1p(max(image.shape)/4))
        distances = (distances.expm1()*4).cpu().numpy()
        for (x, y, _), scores, extent in zip(tiles, heat[:, 0], distances):
            yy, xx = np.nonzero(scores)
            for iy, ix in zip(yy, xx):
                cx, cy = x+4*int(ix)+2, y+4*int(iy)+2
                if cx >= width or cy >= height:
                    continue
                left, top, right, bottom = extent[:, iy, ix]
                box = (max(0, int(np.floor(cx-left))), max(0, int(np.floor(cy-top))),
                       min(width, max(cx+1, int(np.ceil(cx+right)))),
                       min(height, max(cy+1, int(np.ceil(cy+bottom)))))
                proposals.append(dict(center=(cx, cy), box=box, score=float(scores[iy, ix])))
    keep = []
    for item in sorted(proposals, key=lambda item: -item["score"]):
        x, y = item["center"]
        if any((x-q["center"][0])**2+(y-q["center"][1])**2 <= 8**2 for q in keep):
            continue
        keep.append(item)
        if len(keep) == cfg.max_proposals:
            break
    return keep


@lru_cache(maxsize=8)
def window_for(tile, stride):
    return blend_window(tile, stride)


@torch.no_grad()
def refine(model, pixels, spine, cfg, device):
    h, w = pixels.shape
    coords, raw, hint = refinement_tiles(pixels, spine, cfg)
    if not coords:
        return np.zeros((h, w), dtype=bool), 0
    total = np.zeros_like(raw)
    weights = np.zeros_like(raw)
    window = window_for(cfg.tile, cfg.stride)
    for batch in batches(coords, cfg.inference_batch):
        regions = [(slice(y, y+cfg.tile), slice(x, x+cfg.tile)) for y, x in batch]
        features = np.stack([np.stack([raw[region], hint[region]]) for region in regions])
        with amp(device):
            logits = model(tensor(features, device))[:, 0].float().cpu().numpy()
        for region, logit in zip(regions, logits):
            total[region] += logit * window
            weights[region] += window
    threshold = np.log(cfg.mask_threshold / (1-cfg.mask_threshold))
    binary = (weights > 0) & (total >= threshold*weights)
    return binary[:h, :w], len(coords)


def predict_frame(image, models, cfg, device):
    detector, spine_model, mask_model = models
    proposals = propose(image, detector, cfg, device)
    predictions, boxes = [], []
    tile_count = 0
    for item in proposals:
        box = padded_crop(image, item, cfg.margin)
        boxes.append(box)
        inputs = spine_inputs(image, box, item["center"])
        spine = predict_spine(spine_model, inputs, device, cfg.spine_scale)
        support, count = refine(mask_model, inputs[0], spine, cfg, device)
        tile_count += count
        if np.count_nonzero(support) < cfg.min_area:
            continue
        x0, y0, x1, y1 = box
        canvas = np.zeros(image.shape, dtype=np.uint8, order="F")
        canvas[y0:y1, x0:x1] = support
        rle = coco_mask.encode(canvas)
        if predictions and np.any(coco_mask.iou([rle], predictions, [0]*len(predictions)) > cfg.mask_nms):
            continue
        predictions.append(rle)
    return [json_rle(rle) for rle in predictions], boxes, tile_count


def full_box_coverage(drawings, boxes):
    counts = dict(instances=0, covered_90=0, small_instances=0, small_covered_90=0)
    for drawing in drawings:
        for item in drawing:
            x0, y0, x1, y1 = item["box"]
            area = (x1-x0)*(y1-y0)
            intersections = [max(0, min(x1, r)-max(x0, l))*max(0, min(y1, b)-max(y0, t))
                             for l, t, r, b in boxes]
            covered = max(intersections, default=0) >= 0.9*area
            counts["instances"] += 1
            counts["covered_90"] += int(covered)
            if coco_mask.area(item["rle"]) < 475:
                counts["small_instances"] += 1
                counts["small_covered_90"] += int(covered)
    return counts


def evaluate_validation(cache, names, signatures, models, cfg, device, run_dir):
    predictions, truth = {}, {}
    frames = []
    for name in tqdm(names, desc="Validation PQ"):
        image, drawings = cache.read(name)
        path = run_dir / "frames" / f"{name}.json"
        row = json.loads(path.read_text()) if path.is_file() else {}
        if row.get("signature") != signatures[name]:
            prediction, boxes, tiles = predict_frame(image, models, cfg, device)
            row = dict(file=name, signature=signatures[name], predictions=prediction,
                       proposals=len(boxes), refinement_tiles=tiles,
                       **full_box_coverage(drawings, boxes))
            write_json(path, row)
        predictions[name] = row["predictions"]
        truth[name] = [[item["rle"] for item in drawing] for drawing in drawings]
        frames.append({key: value for key, value in row.items() if key not in ("predictions", "signature")})
    # The Nightmare Spell full-validation reports use this same scorer.
    report = evaluate.score(predictions, truth)
    report["val_pq"] = report["pq"]
    proposal_stats = {key: sum(row[key] for row in frames) for key in
                      ("proposals", "refinement_tiles", "instances", "covered_90",
                       "small_instances", "small_covered_90")}
    report.update(metric=evaluate.METRIC, validation_files=len(names), **proposal_stats)
    report["proposal_box_recall_90"] = report["covered_90"] / max(1, report["instances"])
    report["small_proposal_box_recall_90"] = report["small_covered_90"] / max(1, report["small_instances"])
    report["mean_refinement_tiles_per_file"] = report["refinement_tiles"] / len(names)
    write_json(run_dir / "metrics.json", report)
    write_json(run_dir / "validation_frames.json", frames)
    return report


def run_experiment(cache, train_files, val_files, cfg, output, device, proposal_checkpoint=None):
    train_files, val_files = sorted(train_files), sorted(val_files)
    if not train_files or not val_files or set(train_files) & set(val_files):
        raise ValueError("Use nonempty filename-disjoint training and validation cohorts")
    device = torch.device(device)
    if proposal_checkpoint is not None:
        proposal_checkpoint = Path(proposal_checkpoint).expanduser()
        if not proposal_checkpoint.is_file():
            raise FileNotFoundError(f"Saved proposal checkpoint is missing: {proposal_checkpoint}")
    compile_enabled = cfg.compile_model and device.type == "cuda"
    if compile_enabled and find_spec("triton") is None:
        raise RuntimeError("CUDA compilation requires Triton in this Python environment. "
                           "Set COMPILE_MODEL=False to run in eager mode.")
    if compile_enabled:
        print(f"Execution: proposal and mask use CUDA Inductor ({cfg.compile_mode}); spine uses eager CUDA")
    else:
        print("Execution: all stages use eager mode")
    signatures = cache.prepare(train_files + val_files)
    output = Path(output)
    data_key = digest([cache.directory.name, {name: signatures[name] for name in train_files}])
    code_key = file_digest(__file__)
    options = asdict(cfg)
    random.seed(cfg.seed)
    models = []
    for index, (factory, widths) in enumerate(((ProposalCNN, cfg.proposal_channels),
                                               (SmallUNet, cfg.spine_channels), (SmallUNet, cfg.mask_channels))):
        torch.manual_seed(cfg.seed + index)
        models.append(factory(widths))
    parameter_counts = {name: sum(p.numel() for p in model.parameters())
                        for name, model in zip(("proposal", "spine", "mask"), models)}
    print("Trainable parameters:", parameter_counts)
    stages = {}
    keys = {}
    execution = {}
    common = [data_key, code_key, cfg.seed, cfg.learning_rate, cfg.max_steps, device.type, torch.__version__]
    proposal_common = [data_key, PROPOSAL_SOURCE_HASH, *common[2:]]
    checkpoint_dir = output / "checkpoints"
    stage_settings = [
        (cfg.proposal_channels, cfg.batch_size, cfg.core, cfg.halo),
        (cfg.spine_channels, cfg.margin, cfg.spine_scale),
        (cfg.mask_channels, cfg.margin, cfg.batch_size, cfg.tile, cfg.stride, cfg.spine_threshold, cfg.spine_band),
    ]
    for index, (stage, model, settings) in enumerate(zip(parameter_counts, models, stage_settings)):
        dependency = keys.get("spine") if stage == "mask" else None
        stage_compile = compile_enabled and stage != "spine"
        backend = cfg.compile_mode if stage_compile else None
        stage_common = proposal_common if stage == "proposal" else common
        stage_config = [stage, settings, cfg.epochs[index], cfg.max_minutes[index]]
        key = digest([stage_common, *stage_config, dependency, backend])[:24]
        path = checkpoint_dir / f"{stage}_{key}.pth"
        if stage == "proposal" and proposal_checkpoint is not None:
            key, path = file_digest(proposal_checkpoint)[:24], proposal_checkpoint
        elif stage == "proposal" and not path.is_file():
            old_common = [data_key, PRE_COMPILE_SOURCE_HASH, *common[2:]]
            old_key = digest([old_common, *stage_config, None])[:24]
            old_path = checkpoint_dir / f"{stage}_{old_key}.pth"
            if old_path.is_file():
                key, path = old_key, old_path
        keys[stage] = key
        execution[stage] = "inductor" if stage_compile else "eager"
        model.to(device)
        if stage_compile:
            model.compile(backend="inductor", mode=cfg.compile_mode)
        stages[stage] = fit_stage(stage, model, cache, train_files, cfg, device, path, models[1])
        model.eval()
    run_dir = output / digest([keys, options, val_files])[:24]
    write_json(run_dir / "settings.json", dict(settings=options, parameters=parameter_counts,
               training_files=train_files, validation_files=val_files, checkpoints=keys,
               annotation_cache=cache.directory.name, source_hash=code_key, training=stages,
               execution_backends=execution,
               proposal_checkpoint=str(proposal_checkpoint) if proposal_checkpoint is not None else None))
    return evaluate_validation(cache, val_files, signatures, models, cfg, device, run_dir), run_dir
