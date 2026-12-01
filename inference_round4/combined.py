"""Use independent quality evidence to add, reject, or replace existing masks."""

import argparse
from itertools import product

import numpy as np
import torch

from inference_round3.audit import describe
from inference_round3.edits import Anchors
from inference_round3.guided import apply
from inference_round3.tune import fast_counts, precompute, raw_counts
from inference_round4.appearance import crossfit
from inference_round4.data import CACHE, acceptable, development
from inference_round4.joint import sweep as joint_sweep
from inference_round4.listwise import crossfit as contour_crossfit
from inference_study.study import save


def rules():
    for small, large, drop, margin, alpha in product(
            (.28, .39, .50), (.14, .22, .30), (.08, .16, .23), (.06, .14, .25), (.30, .60)):
        yield dict(add=small, add_large=large, drop=drop, drop_large=drop*.42,
                   margin=margin, swap_floor=.20, extra=True, alpha=alpha, split=0.,
                   guard_below=550)


def joint_rules():
    for small, large, anchor, alpha, exclusive in product(
            (.29,.37,.45), (.17,.24,.31), (.07,.14,.21), (.28,.55), (False,True)):
        yield dict(small=small, large=large, anchor=anchor, alpha=alpha, overlap=.42,
                   refine=True, peak=exclusive)


def residual_sweep(frames, q, detector, previous):
    terms = [precompute(f) for f in frames]
    anchors = [Anchors(f.areas, f.containment, f.sources, b) for f,b in zip(frames, previous)]
    rows = []
    for rule in rules():
        total = np.zeros((5,4))
        for anchor, score, d, term in zip(anchors, q, detector, terms, strict=True):
            total += fast_counts(apply(anchor, score, d, rule), term)
        rows.append(dict(rule=rule, **describe(total)))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--listwise", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    frames, prior, detector, previous = development()
    candidates = contour_crossfit(frames, device) if args.listwise else crossfit(frames, device)
    reference = describe(sum(raw_counts(f,k) for f,k in zip(frames, previous)))
    rows = []
    for weight in (.25,.45,.65, .85):
        q = [(1-weight)*b[:,0] + weight*s[:,0] for b,s in zip(prior, candidates)]
        results = residual_sweep(frames, q, detector, previous)
        rows.extend(dict(method="residual", weight=weight, **r) for r in results)
        results, _ = joint_sweep(frames, q, detector, previous, joint_rules())
        rows.extend(dict(method="joint", weight=weight, **r) for r in results)
        print(f"score blend {weight} complete", flush=True)
    rows.sort(key=lambda r: r["overall"]["pq"], reverse=True)
    stem = "contour_combined" if args.listwise else "appearance_combined"
    save(CACHE / (stem + ".json"), dict(reference=reference, rows=rows))
    best = next((r for r in rows if acceptable(r, reference)), None)
    for name, row in (("best", rows[0]), ("qualifying", best)):
        print(name, None if row is None else (row["method"], row["weight"], row["rule"],
                                              row["overall"], row["500_3000"]), flush=True)


if __name__ == "__main__":
    main()
