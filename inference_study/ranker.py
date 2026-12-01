"""Train a small image-only ranker for candidate crop centers."""
import argparse
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from inference_study.evidence import image_evidence
from inference_study.study import (
    MODEL, OUTPUT, TRAIN_IMAGES, ground_truth, load_coco, load_gray, save, unpack, validation_cohorts,
)
from pipeline.data import fraction_subset

RANKER_PATH = Path(__file__).with_name("proposal_ranker.pt")
TRAIN_FRACTION = .40
SEED = 20261109
FEATURE_COUNT = 22


def block_peaks(response, block=32):
    peaks = []
    height, width = response.shape
    for y in range(0, height, block):
        for x in range(0, width, block):
            _, value, _, (px, py) = cv2.minMaxLoc(response[y:y+block, x:x+block])
            if value > 0:
                peaks.append((y+py, x+px))
    return np.asarray(peaks, dtype=np.int32).reshape(-1, 2)


def proposals(image):
    dark, ridge = image_evidence(image)
    # Peaks of both filters catch short dark patches and narrow curving lines.
    candidate = np.maximum(ridge, 0) * np.maximum(dark - .35, 0)
    centers = np.unique(np.concatenate((block_peaks(ridge), block_peaks(candidate))), axis=0)
    y, x = centers.T
    gray = image.astype(np.float32)
    broad = cv2.GaussianBlur(gray, (0, 0), 38) - gray
    noise = np.sqrt(cv2.boxFilter(dark**2, -1, (65, 65)) + .01)
    lat = (y - .5*image.shape[0]) / (.5*image.shape[0])
    lon = (x - .5*image.shape[1]) / (.5*image.shape[1])
    features = [dark[y, x], ridge[y, x], broad[y, x], noise[y, x], np.abs(lat), np.hypot(lat, lon)]
    for signal in (dark, ridge, broad):
        for size in (11, 25, 49, 97):
            features.append(cv2.boxFilter(signal, -1, (size, size))[y, x])
    # Measure direction and spread of local darkness without a fixed orientation.
    offset = np.arange(-12, 13, dtype=np.int32)
    rows = np.clip(y[:, None]+offset, 0, image.shape[0]-1)
    cols = np.clip(x[:, None]+offset, 0, image.shape[1]-1)
    patch = np.maximum(dark[rows[:, :, None], cols[:, None, :]] - .8, 0)
    mass = patch.sum(axis=(1, 2)) + 1e-6
    px, py = patch.sum(axis=1), patch.sum(axis=2)
    mx, my = (px @ offset)/mass, (py @ offset)/mass
    xx, yy = (px @ offset**2)/mass-mx**2, (py @ offset**2)/mass-my**2
    xy = (np.einsum("nij,i,j->n", patch, offset, offset)/mass)-mx*my
    trace, gap = (xx+yy)/2, np.hypot((xx-yy)/2, xy)
    features.extend((mass/625, np.hypot(mx, my), trace+gap, np.maximum(trace-gap, 0)))
    return centers, np.column_stack(features).astype(np.float32)


def targets(centers, drawings, width):
    """A positive center is within 20px of a labeled 100–1200px mask."""
    positive = np.zeros(len(centers), dtype=bool)
    for drawing in drawings:
        for pixels in drawing:
            if 100 <= pixels.size <= 1200:
                y, x = np.divmod(pixels, width)
                positive |= np.linalg.norm(centers - [y.mean(), x.mean()], axis=1) <= 20
    return positive.astype(np.float32)


def ranker():
    # One logit per crop center. The ranker has no pixel or segmentation output.
    return nn.Sequential(nn.Linear(FEATURE_COUNT, 24), nn.ReLU(), nn.Linear(24, 12), nn.ReLU(), nn.Linear(12, 1))


@torch.inference_mode()
def rank_features(centers, features, state):
    model, mean, scale = state
    values = torch.from_numpy((features - mean) / scale).clamp(-8, 8)
    scores = model(values).squeeze(1).sigmoid().numpy()
    order = np.argsort(-scores, kind="stable")
    return centers[order], scores[order]


def rank(image, state):
    return rank_features(*proposals(image), state)


def load_ranker(path=RANKER_PATH):
    record = torch.load(path, map_location="cpu", weights_only=True)
    model = ranker()
    model.load_state_dict(record["weights"])
    return model.eval(), record["mean"].numpy(), record["scale"].numpy()


def fit():
    if RANKER_PATH.exists():
        raise FileExistsError(f"The fitted ranker already exists at {RANKER_PATH}")
    checkpoint = torch.load(MODEL, map_location="cpu", weights_only=True)
    cohorts = validation_cohorts(checkpoint)
    names = fraction_subset(checkpoint["split"]["train"], TRAIN_FRACTION, SEED)
    blocked = {name[:8] for group in cohorts.values() for name in group}
    if {name[:8] for name in names} & blocked:
        raise ValueError("Ranker training dates overlap with an evaluation group")
    work = OUTPUT / "ranker_training"
    work.mkdir(parents=True, exist_ok=True)
    truth = ground_truth(load_coco(), names)
    matrices, labels = [], []
    for i, name in enumerate(names, 1):
        path = work / f"{Path(name).stem}.npz"
        if not path.exists():
            image = load_gray(TRAIN_IMAGES / name)
            centers, matrix = proposals(image)
            y = targets(centers, unpack(truth[name]), image.shape[1])
            np.savez(path, features=matrix, labels=y)
        with np.load(path) as data:
            matrices.append(data["features"])
            labels.append(data["labels"])
        if i % 20 == 0 or i == len(names):
            print(f"ranker features {i}/{len(names)}", flush=True)
    x = np.concatenate(matrices)
    y = np.concatenate(labels)
    mean, scale = x.mean(axis=0), x.std(axis=0).clip(.001)
    features = torch.from_numpy((x-mean)/scale).clamp(-8, 8)
    labels = torch.from_numpy(y)
    torch.manual_seed(SEED)
    model = ranker()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.005)
    positives = np.flatnonzero(y)
    negatives = np.flatnonzero(y == 0)
    rng = np.random.default_rng(SEED)
    for _ in range(14):
        selected = rng.permutation(np.r_[positives, rng.choice(negatives, len(positives)*8, replace=False)])
        for idx in np.array_split(selected, max(1, len(selected)//512)):
            logits = model(features[idx]).squeeze(1)
            loss = nn.functional.binary_cross_entropy_with_logits(logits, labels[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    torch.save(dict(weights=model.state_dict(), mean=torch.from_numpy(mean), scale=torch.from_numpy(scale)), RANKER_PATH)
    save(work / "manifest.json", dict(files=names, positives=len(positives), negatives=len(negatives),
                                      checkpoint_sha256=sha256(MODEL.read_bytes()).hexdigest(),
                                      ranker_sha256=sha256(RANKER_PATH.read_bytes()).hexdigest()))


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    fit()
