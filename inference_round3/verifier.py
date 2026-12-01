"""Fit a verifier on existing mask hypotheses, with no segmentation training."""

import numpy as np
import torch
from torch import nn

from inference_round3.candidates import eligible_mid
from pipeline.proposal_training import ProposalTraining


class MidVerifier(nn.Module):
    def __init__(self, features, width=32):
        super().__init__()
        self.register_buffer("center", torch.zeros(features))
        self.register_buffer("scale", torch.ones(features))
        self.layers = nn.Sequential(nn.Linear(features, width), nn.SiLU(), nn.Dropout(.13),
                                    nn.Linear(width, width), nn.SiLU(), nn.Dropout(.13), nn.Linear(width, 3))

    def forward(self, features):
        return self.layers(((features - self.center) / self.scale).clamp(-7, 7)).sigmoid()


def examples(frames, max_source, group_weight=False):
    vectors, targets, pairs, sampling = [], [], [], []
    offset = 0
    for frame in frames:
        use = eligible_mid(frame.areas) & (frame.sources <= max_source)
        iou = frame.iou[use]
        drawings = np.split(iou, frame.drawing_sizes.cumsum()[:-1], axis=1)
        best = np.stack([drawing.max(axis=1, initial=0) for drawing in drawings], axis=1)
        match = best > .5
        target = np.stack([(best*match).mean(axis=1), match.mean(axis=1), best.mean(axis=1)], axis=1)
        vectors.append(frame.features[use])
        overlap = frame.containment[np.ix_(use, use)]
        if group_weight:
            areas = frame.areas[use]
            intersection = overlap * np.minimum(areas[:, None], areas[None, :])
            union = areas[:, None] + areas[None, :] - intersection
            neighbors = (intersection > .55*union).astype(np.float32)
            group = neighbors @ match
            target[:, 1] = (group > 0).mean(axis=1)
            sampling.append(1/np.sqrt(np.maximum(neighbors.sum(axis=1), 1)))
        targets.append(target)
        different = target[:, 0, None] - target[None, :, 0] > .10
        pairs.append(np.argwhere((overlap >= .45) & different) + offset)
        offset += len(target)
    data = tuple(np.concatenate(group) for group in (vectors, targets, pairs))
    if group_weight:
        weights = np.concatenate(sampling).astype(np.float32)
        data += (weights / weights.mean(),)
    return data


def fit(data, seed, epochs=85, ranking=.40, pretrain=None):
    torch.manual_seed(seed)
    x = torch.from_numpy(data[0])
    model = MidVerifier(x.shape[1])
    model.center.copy_(x.mean(0))
    model.scale.copy_(x.std(0).clamp(min=.005))
    if pretrain is not None:
        train_stage(model, pretrain, epochs=28, ranking=.24, lr=.0018)
    train_stage(model, data, epochs, ranking, lr=.0018 if pretrain is None else .0011)
    return model.eval()


def train_stage(model, data, epochs, ranking, lr, deadline=float("inf"), *, runtime=None):
    runtime = runtime or ProposalTraining(next(model.parameters()).device)
    device = runtime.device
    model.to(device).train()
    x, y, pairs = (torch.from_numpy(array).to(device) for array in data[:3])
    y = y.float()
    sampling = torch.from_numpy(data[3]).to(device) if len(data) > 3 else None
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.045)
    weights = torch.tensor([1.0, .45, .7], device=device)
    sampler = runtime.sampler(len(x), torch.initial_seed() - runtime.rank)
    batch_size = runtime.batch_size(384)
    pair_count = runtime.batch_size(192) if len(pairs) and ranking else 0
    forward = runtime.wrap(model)
    steps = 0
    for epoch in range(epochs):
        if sampler is None:
            order = torch.randperm(len(x), device=device)
        else:
            sampler.set_epoch(epoch)
            order = torch.as_tensor(list(sampler), dtype=torch.long, device=device)
        for indexes in order.split(batch_size):
            if runtime.expired(deadline, steps):
                return steps
            if pair_count and (runtime.world > 1 or runtime.compile_model):
                # One forward keeps DDP buffer broadcasts out of the ranking loss graph.
                better, worse = pairs[torch.randint(len(pairs), (pair_count,), device=device)].T
                guess, high, low = forward(x[torch.cat((indexes, better, worse))]).split(
                    (len(indexes), pair_count, pair_count))
                rank_delta = high[:, 0] - low[:, 0]
            else:
                guess = forward(x[indexes])
                if pair_count:
                    better, worse = pairs[torch.randint(len(pairs), (pair_count,), device=device)].T
                    rank_delta = forward(x[better])[:, 0] - forward(x[worse])[:, 0]
            errors = (guess - y[indexes]).square() * weights
            if sampling is not None:
                errors = errors * sampling[indexes, None]
            loss = errors.mean()
            if pair_count:
                target_delta = y[better, 0] - y[worse, 0]
                loss += ranking * (rank_delta - target_delta).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            steps += 1
    return steps


@torch.inference_mode()
def score(model, x):
    return model(torch.from_numpy(x)).numpy()


def mid_selection(areas, containment, sources, quality, original_keep, rule):
    """Keep outer-size predictions and select a nonduplicating middle group."""
    mid = eligible_mid(areas)
    protected = original_keep & ~mid
    cutoff = np.where(areas < 1000, rule["score_small_mid"], rule["score_large_mid"])
    value = quality + original_keep * rule["bonus"] - cutoff
    wanted = (value >= 0) & mid & (sources <= rule["max_source"])
    if protected.any():
        wanted &= containment[protected].max(axis=0) < .40
    choices = np.flatnonzero(wanted)
    choices = choices[np.argsort(-value[choices], kind="stable")]
    conflict = containment >= rule["overlap"]
    kept = protected.copy()
    suppressed = np.zeros(len(areas), dtype=bool)
    for idx in choices:
        if not suppressed[idx]:
            kept[idx] = True
            suppressed |= conflict[idx]
    if rule.get("replace"):
        # Two valid fragments can contribute more than a single broad alternative.
        for idx in np.flatnonzero(kept & mid):
            if not kept[idx]:
                continue
            alternative = choices[conflict[idx, choices] & ~kept[choices]]
            others = kept & mid
            others[idx] = False
            alternative = alternative[~conflict[np.ix_(others, alternative)].any(axis=0)]
            if len(alternative) < 2:
                continue
            a, b = np.triu_indices(len(alternative), 1)
            pair_values = value[alternative[a]] + value[alternative[b]]
            pair_values[conflict[alternative[a], alternative[b]]] = -np.inf
            best = np.argmax(pair_values)
            if pair_values[best] > value[idx] + .015:
                kept[idx] = False
                kept[alternative[[a[best], b[best]]]] = True
    return kept
