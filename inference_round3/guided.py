"""Targeted rescue and rejection with independently localized detector evidence."""

import argparse
from itertools import product

import numpy as np

from inference_round3.advanced import augment, grouped_predictions
from inference_round3.audit import CACHE, describe
from inference_round3.detector_study import cohort_frames, mix_with_context, mode_for
from inference_round3.edits import Anchors, edit
from inference_round3.tune import fast_counts, precompute, qualify, raw_counts, reference
from inference_study.study import save


def support(features):
    return np.maximum(features[:, 81], .80*features[:, 82])


def guided_scores(scores, detector, alpha):
    return scores + alpha*(detector-.25)


def split_existing(anchors, keep, quality, detector, tolerance):
    """Replace a merged mask only when two distinct, supported masks win."""
    available = anchors.candidates & (detector >= .17) & (quality >= .17)
    for idx in np.flatnonzero(keep & anchors.mid & (anchors.areas >= 1000)):
        if not keep[idx]:
            continue
        nearby = np.flatnonzero(available & ~keep & anchors.conflict[idx])
        if len(nearby) < 2:
            continue
        other = keep.copy()
        other[idx] = False
        valid = nearby[~anchors.conflict[np.ix_(other, nearby)].any(axis=0)]
        if len(valid) < 2:
            continue
        a, b = np.triu_indices(len(valid), 1)
        pair = quality[valid[a]] + quality[valid[b]]
        pair[anchors.conflict[valid[a], valid[b]]] = -np.inf
        best = np.argmax(pair)
        if pair[best] >= quality[idx] + tolerance:
            keep[idx] = False
            keep[valid[[a[best], b[best]]]] = True
    return keep


def apply(anchors, raw_score, detector_support, rule):
    quality = guided_scores(raw_score, detector_support, rule["alpha"])
    selected = edit(anchors, quality, rule)
    if rule["split"]:
        selected = split_existing(anchors, selected, quality, detector_support, rule["split"])
    return selected


def rules():
    for add, large, drop, drop_large, margin, alpha, split in product(
            (.23, .31, .39), (.14, .20, .28), (.05, .12, .18), (0., .08),
            (.11, .20, 1.), (0., .35, .65), (0., .24)):
        yield dict(add=add, add_large=large, drop=drop, drop_large=drop_large, margin=margin,
                   swap_floor=.20 if margin < 1 else 1.1, extra=True, alpha=alpha, split=split)


def sweep_guided(frames, baseline, scores, grid=None):
    terms = [precompute(f) for f in frames]
    anchors = [Anchors(f.areas, f.containment, f.sources, b) for f, b in zip(frames, baseline)]
    detector_support = [support(f.features) for f in frames]
    rows = []
    for rule in rules() if grid is None else grid:
        total = np.zeros((5, 4))
        for anchor, prediction, detector, term in zip(anchors, scores, detector_support, terms):
            selected = apply(anchor, prediction[:, 0], detector, rule)
            total += fast_counts(selected, term)
        rows.append(dict(rule=rule, **describe(total)))
    return sorted(rows, key=lambda row: row["overall"]["pq"], reverse=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("short", "wide", "ensemble"), default="short")
    parser.add_argument("--guard", action="store_true", help="Protect original masks near the small-size boundary")
    args = parser.parse_args()
    frames = augment(cohort_frames(variant=args.variant))
    baseline = reference(frames)
    ref = describe(np.sum([raw_counts(f, b) for f, b in zip(frames, baseline)], axis=0))
    detector = grouped_predictions(frames, mode_for(args.variant))
    for blend in ((.45,) if args.guard else (0., .45, 1.)):
        scores = mix_with_context(detector, frames, blend) if blend else detector
        grid = None
        if args.guard:
            grid = (dict(add=add, add_large=large, drop=drop, drop_large=0., margin=margin,
                         swap_floor=.2 if margin < 1 else 1.1, extra=True, alpha=alpha, split=0.,
                         guard_below=guard)
                    for add, large, drop, alpha, margin, guard in product(
                        (.31, .39, .47), (.17, .20, .23), (.12, .16, .20), (.35, .65),
                        (.09, .17, 1.), (0, 550, 650, 750)))
        rows = sweep_guided(frames, baseline, scores, grid)
        suffix = "_guard" if args.guard else ""
        save(CACHE / f"guided_{args.variant}_{blend:.2f}{suffix}.json", rows)
        row = next((r for r in rows if qualify(r, ref) and r["500_3000"]["recall"] > ref["500_3000"]["recall"]
                    and r["500_3000"]["precision"] > ref["500_3000"]["precision"]), None)
        for label, item in (("best", rows[0]), ("qualifying", row)):
            print(blend, label, None if not item else (item["rule"], {
                k: item[k] for k in ("overall", "500_3000", "under_500", "over_3000")}), flush=True)


if __name__ == "__main__":
    main()
