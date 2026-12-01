"""Small verifier that scores masks emitted by the frozen checkpoint."""

import numpy as np
import torch
from torch import nn


def targets(frame):
    """Mean matched IoU and best overlapping IoU across separate drawings."""
    shape = (len(frame.bank.areas),)
    if not len(frame.drawing_sizes):
        return np.zeros((*shape, 2), np.float32)
    drawings = np.split(frame.iou, frame.drawing_sizes.cumsum()[:-1], axis=1)
    best = np.stack([drawing.max(axis=1, initial=0) for drawing in drawings], axis=1)
    return np.stack(((best * (best > .5)).mean(axis=1), best.mean(axis=1)), axis=1)


def inputs(frames, native_only, rank=False):
    features, labels, pairs = [], [], []
    offset = 0
    for frame in frames:
        keep = frame.bank.native if native_only else np.ones(len(frame.bank.areas), bool)
        x = frame.bank.features[keep]
        y = targets(frame)[keep]
        if rank:
            overlap = frame.containment[np.ix_(keep, keep)]
            better = y[:, 0, None] - y[None, :, 0] >= .08
            pairs.append(np.argwhere((overlap >= .55) & better) + offset)
        features.append(x)
        labels.append(y)
        offset += len(x)
    return np.concatenate(features), np.concatenate(labels), np.concatenate(pairs) if rank else None


class Verifier(nn.Module):
    def __init__(self, features, kind):
        super().__init__()
        self.register_buffer("center", torch.zeros(features))
        self.register_buffer("scale", torch.ones(features))
        self.kind = kind
        if kind in ("mlp", "pairwise"):
            self.layers = nn.Sequential(
                nn.Linear(features, 24), nn.SiLU(), nn.Dropout(.15),
                nn.Linear(24, 24), nn.SiLU(), nn.Dropout(.15), nn.Linear(24, 2),
            )
        else:
            self.register_buffer("knots", torch.tensor([-1., 0., 1.]))
            self.layers = nn.Linear(features * 4, 2)

    def forward(self, features):
        values = ((features - self.center) / self.scale).clamp(-8, 8)
        if self.kind == "additive":
            hinges = (values.unsqueeze(-1) - self.knots).relu().flatten(1)
            values = torch.cat((values, hinges), dim=1)
        return self.layers(values).sigmoid()


def fit(x, y, seed, kind, pairs=None):
    torch.manual_seed(seed)
    x = torch.from_numpy(x)
    y = torch.from_numpy(y)
    model = Verifier(x.shape[1], kind)
    model.center.copy_(x.mean(0))
    model.scale.copy_(x.std(0).clamp(min=.001))
    if pairs is not None:
        pairs = torch.from_numpy(pairs)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.03)
    for _ in range(65):
        for batch in torch.randperm(len(x)).split(384):
            loss = (model(x[batch]) - y[batch]).square().mean()
            if pairs is not None and len(pairs):
                high, low = pairs[torch.randint(len(pairs), (min(160, len(batch)),))].T
                predicted = model(x[high])[:, 0] - model(x[low])[:, 0]
                target = y[high, 0] - y[low, 0]
                loss = loss + .25 * (predicted - target).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return model.eval()


@torch.inference_mode()
def predict_score(model, x):
    if not len(x):
        return np.empty(0, np.float32)
    return model(torch.from_numpy(x)).numpy()[:, 0]


VERIFIERS = ("mlp", "additive", "pairwise")
BLEND = ("mlp", "additive")


def select(areas, containment, quality, rule, eligible):
    """Keep high-quality hypotheses first and suppress overlapping alternatives."""
    thresholds = np.where(areas < 400, rule["small_score"],
                          np.where(areas < 800, rule.get("medium_score", rule["score"]), rule["score"]))
    permitted = (areas >= rule["floor"]) & (quality >= thresholds) & eligible
    indexes = np.flatnonzero(permitted)
    order = indexes[np.argsort(-quality[indexes], kind="stable")]
    suppressed = np.zeros(len(areas), dtype=bool)
    keep = np.zeros_like(suppressed)
    for ident in order:
        if suppressed[ident]:
            continue
        keep[ident] = True
        suppressed |= containment[ident] >= rule["containment"]
    return keep
