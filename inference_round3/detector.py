"""Train a compact center-and-box proposal detector without mask prediction."""

import argparse
from collections import defaultdict
from hashlib import sha256
from time import perf_counter

import cv2
import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F

from inference_round2.evaluation import verify_split
from inference_round3.audit import CACHE
from inference_study.study import MODEL, TRAIN_IMAGES, load_coco, load_gray, read, save, validation_cohorts
from pipeline.proposal_training import ProposalTraining


ROOT = CACHE / "detector"
MODEL_FILE = ROOT / "center_proposals.pt"
WIDE_FILE = ROOT / "center_proposals_wide.pt"
SIDE = 1024
STRIDE = 4
CENTER_SIZE = SIDE // STRIDE


def preprocess(image):
    raw = cv2.resize(image, (SIDE, SIDE), interpolation=cv2.INTER_AREA)
    pixels = raw.astype(np.float32)
    dark = cv2.GaussianBlur(pixels, (0, 0), 8) - cv2.GaussianBlur(pixels, (0, 0), 1)
    texture = np.sqrt(cv2.boxFilter(dark**2, -1, (41, 41)) + 1.5)
    contrast = np.clip(128 + dark / texture * 32, 0, 255).astype(np.uint8)
    return np.stack((raw, contrast))


def point(annotation):
    x, y, w, h = annotation["bbox"]
    spine = np.asarray(annotation.get("spine", []), dtype=np.float32).reshape(-1, 2)
    if len(spine) > 1:
        length = np.r_[0, np.hypot(*np.diff(spine, axis=0).T).cumsum()]
        cx, cy = [np.interp(length[-1]/2, length, axis) for axis in spine.T]
    else:
        cx, cy = x+w/2, y+h/2
    return cx / 8, cy / 8, w / 8, h / 8


def make_targets(annotations, min_area=380):
    target = np.zeros((3, CENTER_SIZE, CENTER_SIZE), np.float32)
    for annotation in annotations:
        if not min_area <= annotation["area"] <= 4500:
            continue
        x, y, w, h = point(annotation)
        x, y = int(np.clip(round(x), 0, CENTER_SIZE-1)), int(np.clip(round(y), 0, CENTER_SIZE-1))
        sigma = np.clip(min(w, h) * .20, .85, 2.6)
        radius = int(np.ceil(3*sigma))
        y0, x0 = max(y-radius, 0), max(x-radius, 0)
        y1, x1 = min(y+radius+1, CENTER_SIZE), min(x+radius+1, CENTER_SIZE)
        yy, xx = np.ogrid[y0:y1, x0:x1]
        soft = np.exp(-((yy-y)**2+(xx-x)**2)/(2*sigma**2))
        patch = target[0, y0:y1, x0:x1]
        np.maximum(patch, soft, out=patch)
        target[1:, y, x] = np.log1p((w, h))
    return target


class Block(nn.Sequential):
    def __init__(self, inputs, outputs, stride=1):
        super().__init__(nn.Conv2d(inputs, outputs, 3, stride, 1, bias=False),
                         nn.BatchNorm2d(outputs), nn.SiLU(inplace=True),
                         nn.Conv2d(outputs, outputs, 3, 1, 1, bias=False),
                         nn.BatchNorm2d(outputs), nn.SiLU(inplace=True))


class CenterDetector(nn.Module):
    def __init__(self, wide=False):
        super().__init__()
        stem, local, near, context, output = (20, 32, 48, 64, 40) if wide else (16, 24, 36, 52, 28)
        self.stem = Block(2, stem, 2)
        self.local = Block(stem, local, 2)
        self.near = Block(local, near, 2)
        self.context = Block(near, context, 2)
        if wide:
            self.context.extend((nn.Conv2d(context, context, 3, 1, 2, dilation=2, bias=False),
                                 nn.BatchNorm2d(context), nn.SiLU(inplace=True)))
        self.decoder = Block(local+near+context, output)
        self.center = nn.Conv2d(output, 1, 1)
        self.size = nn.Conv2d(output, 2, 1)
        nn.init.constant_(self.center.bias, -4.2)

    def features(self, x):
        local = self.local(self.stem(x))
        near = self.near(local)
        context = self.context(near)
        inputs = torch.cat((local, F.interpolate(near, size=local.shape[-2:], mode="bilinear", align_corners=False),
                            F.interpolate(context, size=local.shape[-2:], mode="bilinear", align_corners=False)), dim=1)
        return self.decoder(inputs)

    def forward(self, x):
        encoded = self.features(x)
        return self.center(encoded), self.size(encoded)


def loss_for(center, size, target, world=1):
    center, size = center[:, 0].float(), size.float()
    positives = target[:, 0] == 1.
    p = center.sigmoid()
    hit = F.softplus(-center) * (1-p).square()
    miss = F.softplus(center) * p.square() * (1-target[:, 0]).pow(4)
    normalizer = positives.sum()
    if world > 1:
        dist.all_reduce(normalizer)
        # DDP averages gradients, so compensate when using the global count.
        normalizer = normalizer.clamp(min=1) / world
    else:
        normalizer = normalizer.clamp(min=1)
    localization = torch.where(positives, hit, miss).sum() / normalizer
    dimensions = (F.smooth_l1_loss(size, target[:, 1:], reduction="none") * positives[:, None]).sum() / normalizer
    return localization + .10*dimensions


def data_for(checkpoint, cohorts, root=ROOT, min_area=380, check_budget=None):
    names = sorted(checkpoint["split"]["train"])
    root.mkdir(exist_ok=True, parents=True)
    manifest = root / "training.json"
    if manifest.exists():
        cached = read(manifest)
        if cached["files"] != names or cached.get("min_area", 380) != min_area:
            raise ValueError("Proposal cache belongs to a different fitting split or area floor")
        return (np.load(root / "images.npy", mmap_mode="r"), np.load(root / "targets.npy", mmap_mode="r"))
    audit = verify_split(checkpoint, cohorts)
    coco = load_coco()
    image_name = {im["id"]: im["file_name"] for im in coco["images"]}
    by_frame = defaultdict(list)
    for ann in coco["annotations"]:
        by_frame[image_name[ann["image_id"]]].append(ann)
    images = np.lib.format.open_memmap(root / "images.npy", mode="w+", dtype=np.uint8, shape=(len(names), 2, SIDE, SIDE))
    targets = np.lib.format.open_memmap(root / "targets.npy", mode="w+", dtype=np.float16,
                                       shape=(len(names), 3, CENTER_SIZE, CENTER_SIZE))
    try:
        for i, name in enumerate(names):
            if check_budget is not None:
                check_budget()
            images[i] = preprocess(load_gray(TRAIN_IMAGES / name))
            targets[i] = make_targets(by_frame[name], min_area)
            if (i+1) % 100 == 0:
                print(f"prepared proposal data {i+1}/{len(names)}", flush=True)
        images.flush()
        targets.flush()
        save(manifest, dict(files=names, split_audit=audit, min_area=min_area))
    except BaseException:
        images._mmap.close()
        targets._mmap.close()
        raise
    return images, targets


def sample(images, targets, indexes, rng, crop=512):
    side = crop//STRIDE
    image_batch, target_batch = [], []
    for idx in indexes:
        y, x = rng.integers(0, CENTER_SIZE-side+1, size=2)
        img = images[idx, :, 4*y:4*y+crop, 4*x:4*x+crop]
        tgt = targets[idx, :, y:y+side, x:x+side]
        if rng.random() < .5:
            img, tgt = img[:, :, ::-1], tgt[:, :, ::-1]
        if rng.random() < .5:
            img, tgt = img[:, ::-1], tgt[:, ::-1]
        if rng.random() < .5:
            img, tgt = img.transpose(0, 2, 1), tgt[[0, 2, 1]].transpose(0, 2, 1)
        image_batch.append(img)
        target_batch.append(tgt)
    return np.stack(image_batch), np.stack(target_batch)


def fit_detector(images, targets, epochs, device, wide=False, deadline=float("inf"),
                 initial=None, rate=.0018, *, runtime=None):
    runtime = runtime or ProposalTraining(device)
    seed = 4903 if wide else 4901
    rng = np.random.default_rng(seed + runtime.rank)
    torch.manual_seed(seed)
    model = CenterDetector(wide=wide).to(device, memory_format=torch.channels_last)
    if initial is not None:
        model.load_state_dict(initial)
    forward = runtime.wrap(model)
    ema = None
    if wide:
        from copy import deepcopy
        ema = deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=.02, fused=device.type == "cuda")
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=rate * (.00025 / .0018))
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    crop, batch_size = (640, 9) if wide else (512, 12)
    batch_size = runtime.batch_size(batch_size)
    sampler = runtime.sampler(len(images), seed)
    steps = completed = 0
    for epoch in range(epochs):
        if sampler is None:
            order = rng.permutation(len(images))
        else:
            sampler.set_epoch(epoch)
            order = np.asarray(list(sampler))
        losses = []
        batches = np.array_split(order, int(np.ceil(len(order)/batch_size)))
        for indexes in batches:
            if runtime.expired(deadline, steps):
                break
            img, tgt = sample(images, targets, indexes, rng, crop=crop)
            batch = torch.from_numpy(img).to(device=device, dtype=torch.float32,
                                             memory_format=torch.channels_last).div_(255)
            target = torch.from_numpy(tgt).to(device=device, dtype=torch.float32)
            batch[:, :1].mul_(float(rng.uniform(.88, 1.12))).add_(float(rng.uniform(-.035, .035))).clamp_(0, 1)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                center, dimensions = forward(batch)
            loss = loss_for(center, dimensions, target, runtime.world)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if ema is not None:
                with torch.no_grad():
                    torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), .015)
            losses.append(loss.detach())
            steps += 1
        if not losses:
            break
        completed += int(len(losses) == len(batches))
        scheduler.step()
        mean_loss = torch.stack(losses).mean()
        if runtime.world > 1:
            dist.reduce(mean_loss, dst=0)
        if runtime.rank == 0:
            print(f"proposal detector epoch {epoch+1}/{epochs} loss {mean_loss.item()/runtime.world:.4f}", flush=True)
        if len(losses) != len(batches):
            break
    if ema is not None:
        for target, source in zip(ema.buffers(), model.buffers(), strict=True):
            target.copy_(source)
        model = ema
    return model.eval(), dict(epochs=completed, steps=steps)


def train(epochs, device, wide=False, limit_minutes=0.):
    checkpoint = torch.load(MODEL, map_location="cpu", weights_only=False)
    cohorts = validation_cohorts(checkpoint)
    images, targets = data_for(checkpoint, cohorts)
    started = perf_counter()
    deadline = started + limit_minutes * 60 if limit_minutes else float("inf")
    model, stats = fit_detector(images, targets, epochs, device, wide, deadline)
    out = WIDE_FILE if wide else MODEL_FILE
    tmp = out.with_suffix(".tmp")
    torch.save(model.cpu().eval().state_dict(), tmp)
    tmp.replace(out)
    save(out.with_suffix(".json"), dict(**stats, wide=wide, train_seconds=perf_counter()-started,
                                        checkpoint_sha256=sha256(out.read_bytes()).hexdigest()))
    print(f"Proposal verifier weights SHA-256 {sha256(out.read_bytes()).hexdigest()}", flush=True)


def heatmaps(model, x, embedding=False):
    encoded = model.features(x)
    flipped = model.features(x.flip(-1))
    center = (model.center(encoded).sigmoid() + model.center(flipped).flip(-1).sigmoid()) / 2
    size = (model.size(encoded) + model.size(flipped).flip(-1)) / 2
    if not embedding:
        return center, size, None
    indices = model.center.weight[0, :, 0, 0].abs().topk(12).indices
    features = (encoded.index_select(1, indices) + flipped.index_select(1, indices).flip(-1)) / 2
    return center, size, features[0]


@torch.inference_mode()
def detect(model, image, device, count=80, return_features=False):
    device = torch.device(device)
    x = torch.from_numpy(preprocess(image)).to(device=device, dtype=torch.float32).unsqueeze(0).div_(255)
    models = model if isinstance(model, tuple) else (model,)
    heat = [heatmaps(member, x, embedding=return_features and index == len(models)-1)
            for index, member in enumerate(models)]
    if len(heat) == 1:
        center, size, features = heat[0]
    else:
        old_center, old_size, _ = heat[0]
        wide_center, wide_size, features = heat[1]
        center = .35*old_center + .65*wide_center
        size = (.35*old_center*old_size + .65*wide_center*wide_size) / center.clamp_min(1e-6)
    peak = center == F.max_pool2d(center, 7, stride=1, padding=3)
    q, index = torch.topk((center*peak).flatten(), count)
    rows, cols = index // CENTER_SIZE, index % CENTER_SIZE
    dims = size[0, :, rows, cols].T.clamp(0., 5.).expm1() * 8
    proposals = torch.column_stack((rows*8, cols*8, q, dims)).cpu().numpy()
    return (proposals, features.cpu().numpy()) if return_features else proposals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=28)
    parser.add_argument("--wide", action="store_true")
    parser.add_argument("--limit-minutes", type=float, default=0.)
    args = parser.parse_args()
    out = WIDE_FILE if args.wide else MODEL_FILE
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    train(args.epochs, torch.device("cuda" if torch.cuda.is_available() else "cpu"),
          wide=args.wide, limit_minutes=args.limit_minutes)
