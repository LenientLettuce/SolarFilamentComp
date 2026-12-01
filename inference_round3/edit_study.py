"""Evaluate anchored rules using precomputed, out-of-fold candidate scores."""

import argparse

import numpy as np

from inference_round2.tune import split_folds
from inference_round3.audit import CACHE, describe
from inference_round3.edits import Anchors, edit, rules
from inference_round3.evaluation import development
from inference_round3.tune import fast_counts, oof_scores, precompute, qualify, raw_counts, reference
from inference_study.study import read, save


def sweep(frames, baseline, scores, rule_grid):
    anchors = [Anchors(f.areas, f.containment, f.sources, b) for f, b in zip(frames, baseline)]
    terms = [precompute(f) for f in frames]
    rows = []
    for rule in rule_grid:
        total = np.zeros((5, 4))
        for anchor, prediction, term in zip(anchors, scores, terms):
            keep = edit(anchor, prediction[:, 0], rule)
            total += fast_counts(keep, term)
        rows.append(dict(rule=rule, **describe(total)))
    return sorted(rows, key=lambda row: row["overall"]["pq"], reverse=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    frames = development()
    baseline = reference(frames)
    ref = describe(np.sum([raw_counts(f, b) for f, b in zip(frames, baseline)], axis=0))
    scores = oof_scores(frames, split_folds(frames))
    cache = CACHE / "edit_grid_v1.json"
    if cache.exists():
        rows = read(cache)
    else:
        rows = sweep(frames, baseline, scores, rules())
        save(cache, rows)
    print("baseline", ref, flush=True)
    print("best", rows[0], flush=True)
    qualified = next((row for row in rows if qualify(row, ref)), None)
    print("qualified", qualified, flush=True)


if __name__ == "__main__":
    main()
