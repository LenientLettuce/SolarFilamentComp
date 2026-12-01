"""Learn the difference in utility between two overlapping candidate masks."""

from itertools import product

import numpy as np
import torch
from torch import nn

from inference_round2.tune import split_folds
from inference_round3.advanced import augment, grouped_predictions
from inference_round3.audit import CACHE, describe
from inference_round3.candidates import eligible_mid
from inference_round3.edits import Anchors, edit
from inference_round3.evaluation import development
from inference_round3.tune import fast_counts, precompute, qualify, raw_counts, reference
from inference_study.study import read, save


class Comparison(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.register_buffer("center", torch.zeros(features))
        self.register_buffer("scale", torch.ones(features))
        self.encode = nn.Sequential(nn.Linear(features, 24), nn.SiLU())
        self.compare = nn.Sequential(nn.Linear(49, 24), nn.SiLU(), nn.Linear(24, 2))

    def forward(self, left, right, overlap):
        a, b = self.encode(((torch.cat((left, right)) - self.center)/self.scale).clamp(-8, 8)).chunk(2)
        ab = self.compare(torch.cat((a, b, overlap), dim=1))
        ba = self.compare(torch.cat((b, a, overlap), dim=1))
        return (ab-ba).tanh()


def pairs_for(frame):
    mid = eligible_mid(frame.areas)
    left, right = np.nonzero((frame.containment >= .42) & mid[:, None] & mid[None, :])
    keep = (left < right) & (frame.sources[left] == 0)
    return left[keep], right[keep]


def examples(frames):
    xs, ys, ws, qs = [], [], [], []
    for f in frames:
        left, right = pairs_for(f)
        drawings = np.split(f.iou, f.drawing_sizes.cumsum()[:-1], axis=1)
        best = np.stack([drawing.max(axis=1, initial=0) for drawing in drawings], axis=1)
        outcomes = np.column_stack(((best * (best > .5)).mean(axis=1), best.mean(axis=1)))
        xs.append(f.features[left])
        ys.append(f.features[right])
        ws.append(f.containment[left, right, None])
        qs.append(outcomes[right]-outcomes[left])
    return tuple(torch.from_numpy(np.concatenate(a)).float() for a in (xs, ys, ws, qs))


def fit(train, seed):
    torch.manual_seed(seed)
    x, y, w, q = examples(train)
    model = Comparison(x.shape[1])
    model.center.copy_(torch.cat((x, y)).mean(0))
    model.scale.copy_(torch.cat((x, y)).std(0).clamp(min=.005))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.04)
    importance = 1 + (q[:, 0].abs() * 2)
    for _ in range(48):
        for idx in torch.randperm(len(x)).split(512):
            prediction = model(x[idx], y[idx], w[idx])
            error = prediction-q[idx]
            loss = ((error[:, 0]**2 + .6*error[:, 1]**2) * importance[idx]).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return model.eval()


@torch.inference_mode()
def gains(model, frame):
    left, right = pairs_for(frame)
    q = model(torch.from_numpy(frame.features[left]), torch.from_numpy(frame.features[right]),
              torch.from_numpy(frame.containment[left, right, None])).numpy()[:, 0]
    result = np.full(frame.containment.shape, -np.inf, dtype=np.float32)
    result[left, right] = q
    result[right, left] = -q
    return result


def crossfit(frames):
    path = CACHE / "oof_pairs_v1.npz"
    if path.exists():
        with np.load(path) as data:
            return [data[f"f{i}"] for i in range(len(frames))]
    result = [None] * len(frames)
    for i, fold in enumerate(split_folds(frames)):
        model = fit([f for f in frames if f.name[:8] not in fold], 981+i)
        for j, frame in enumerate(frames):
            if frame.name[:8] in fold:
                result[j] = gains(model, frame)
        print(f"pair utility fold {i+1}/5", flush=True)
    np.savez_compressed(path, **{f"f{i}": values for i, values in enumerate(result)})
    return result


def swap(anchors, gain, minimum, quality):
    incumbent = anchors.incumbent
    keep = incumbent.copy()
    left, right = np.nonzero((gain >= minimum) & (anchors.mid & incumbent)[:, None]
                             & (anchors.candidates & (quality >= .14))[None, :])
    order = np.argsort(-gain[left, right], kind="stable")
    for index in order:
        previous, candidate = left[index], right[index]
        conflict = keep & anchors.conflict[candidate]
        if keep[previous] and conflict.sum() == 1 and conflict[previous]:
            keep[previous] = False
            keep[candidate] = True
    return keep


def main():
    frames = augment(development())
    baseline = reference(frames)
    ref = describe(np.sum([raw_counts(f, b) for f, b in zip(frames, baseline)], axis=0))
    scores = grouped_predictions(frames, "graph")
    comparisons = crossfit(frames)
    anchors = [Anchors(f.areas, f.containment, f.sources, b) for f, b in zip(frames, baseline)]
    terms = [precompute(f) for f in frames]
    rows = []
    for limit in (.03, .06, .10, .15, .22):
        swapped = [swap(a, g, limit, q[:, 0]) for a, g, q in zip(anchors, comparisons, scores)]
        updated = [Anchors(f.areas, f.containment, f.sources, b) for f, b in zip(frames, swapped)]
        for add, large, drop in product((.32, .43, 1.1), (.20, .29, .39, 1.1), (.0, .075, .13, .18)):
            rule = dict(add=add, add_large=large, drop=drop, drop_large=0., margin=1., swap_floor=1.1, extra=True)
            total = sum(fast_counts(edit(a, q[:, 0], rule), term) for a, q, term in zip(updated, scores, terms))
            rows.append(dict(rule=rule, pair_limit=limit, **describe(total)))
    rows.sort(key=lambda r: r["overall"]["pq"], reverse=True)
    save(CACHE / "pair_grid_v1.json", rows)
    for name, row in (("best", rows[0]), ("qualified", next((r for r in rows if qualify(r, ref)), None))):
        print(name, row, flush=True)


if __name__ == "__main__":
    main()
