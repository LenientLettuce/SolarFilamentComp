"""Train a mask scorer to prefer the best contour in an overlap group."""

import argparse
from itertools import product

import numpy as np
import torch
from torch import nn

from inference_round2.tune import split_folds
from inference_round3.candidates import eligible_mid
from inference_round4.data import CACHE, acceptable, development
from inference_round4.joint import sweep
from inference_round4.patches import target_scores
from inference_study.study import save


SCORES = CACHE / "listwise_oof_v1.npz"
NEIGHBORS = 13


class ContourVerifier(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.register_buffer("center", torch.zeros(features))
        self.register_buffer("scale", torch.ones(features))
        self.body = nn.Sequential(nn.Linear(features, 56), nn.SiLU(), nn.Dropout(.17),
                                  nn.Linear(56, 36), nn.SiLU(), nn.Dropout(.15), nn.Linear(36, 4))

    def forward(self, features):
        return self.body(((features-self.center)/self.scale).clamp(-7, 7)).sigmoid()


def make_examples(frames, device):
    x, y, groups = [], [], []
    offset = 0
    for f in frames:
        use = eligible_mid(f.areas)
        iou = f.iou[use]
        q = target_scores(iou, f.drawing_sizes)
        mid = eligible_mid(f.truth_areas)
        target = target_scores(iou * mid, f.drawing_sizes)[:, :1]
        overlap = f.containment[np.ix_(use, use)]
        areas = f.areas[use]
        intersection = overlap * np.minimum(areas[:, None], areas[None, :])
        shape_iou = intersection / (areas[:, None]+areas[None, :]-intersection)
        neighbors = np.argsort(-shape_iou, axis=1, kind="stable")[:, :NEIGHBORS]
        allowed = np.take_along_axis(overlap, neighbors, axis=1) >= .46
        padded = np.full((len(q), NEIGHBORS), -1, dtype=np.int64)
        padded[:, :neighbors.shape[1]] = np.where(allowed, neighbors+offset, -1)
        x.append(f.features[use])
        y.append(np.column_stack((q, target)))
        groups.append(padded)
        offset += len(q)
    tensors = [torch.from_numpy(np.concatenate(arr)).to(device) for arr in (x,y,groups)]
    return tensors


def fit(frames, device, seed):
    torch.manual_seed(seed)
    x, y, neighborhoods = make_examples(frames, device)
    model = ContourVerifier(x.shape[1]).to(device)
    model.center.copy_(x.mean(0))
    model.scale.copy_(x.std(0).clamp(min=.005))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0018, weight_decay=.04, fused=device.type=="cuda")
    weights = y.new_tensor([1., .40, .65, .55])
    for epoch in range(66):
        for inds in torch.randperm(len(x), device=device).split(384):
            single = model(x[inds])
            mse = ((single-y[inds]).square()*weights).mean()
            groups = neighborhoods[inds[:112]]
            use = groups >= 0
            indices = groups.clamp_min(0)
            local = model(x[indices])[:, :, 0]
            target = y[indices, 0]
            # The empty choice pays no instance cost. Equal-quality shapes share credit.
            def logits(values, temperature):
                logits = ((values-.20)/temperature).masked_fill(~use, -100.)
                return torch.cat((logits, logits.new_zeros((len(logits), 1))), dim=1)
            distribution = logits(target, .075).softmax(dim=1)
            preference = -(distribution*logits(local, .075).log_softmax(dim=1)).sum(dim=1).mean()
            loss = mse + .040*preference
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return model.eval()


@torch.inference_mode()
def score(model, features):
    device = next(model.parameters()).device
    return model(torch.from_numpy(features).to(device)).cpu().numpy()


def crossfit(frames, device):
    if SCORES.exists():
        with np.load(SCORES) as cache:
            return [cache[f"q{i}"] for i in range(len(frames))]
    output = [None] * len(frames)
    for idx, days in enumerate(split_folds(frames)):
        model = fit([f for f in frames if f.name[:8] not in days], device, 8119+idx)
        for i, f in enumerate(frames):
            if f.name[:8] in days:
                output[i] = score(model, f.features)
        print(f"listwise fold {idx+1}/5", flush=True)
    np.savez_compressed(SCORES, **{f"q{i}": q for i,q in enumerate(output)})
    return output


def grid():
    for small, large, anchor, alpha, local in product(
            (.26, .33, .40, .47), (.16, .23, .30), (.08, .14, .20), (.25, .50), (False, True)):
        yield dict(small=small, large=large, anchor=anchor, alpha=alpha, overlap=.42, refine=local)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-only", action="store_true")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    frames, prior, detector, previous = development()
    local = crossfit(frames, device)
    if args.fit_only:
        return
    all_rows = []
    for weight in (.30,.60,1.):
        estimates = [(1-weight)*b[:,0] + weight*q[:,0] for b,q in zip(prior,local)]
        rows, ref = sweep(frames, estimates, detector, previous, grid())
        all_rows.extend(dict(weight=weight, **r) for r in rows)
    all_rows.sort(key=lambda r:r["overall"]["pq"], reverse=True)
    save(CACHE / "listwise_development.json", dict(reference=ref, rows=all_rows))
    best = next((r for r in all_rows if acceptable(r,ref)), None)
    for name,row in (("best",all_rows[0]),("qualifying",best)):
        print(name, None if row is None else (row["weight"], row["rule"], row["overall"], row["500_3000"]), flush=True)


if __name__ == "__main__":
    main()
