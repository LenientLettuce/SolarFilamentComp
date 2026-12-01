"""Optimize compatible mask choices jointly within small overlap groups."""

from itertools import product

import numpy as np

from inference_round3.audit import describe
from inference_round3.tune import fast_counts, precompute, raw_counts
from inference_round4.data import CACHE, acceptable, development
from inference_study.study import save


def refine(order, conflict, value, keep):
    for index in order:
        if keep[index]:
            continue
        clashes = keep & conflict[index]
        if value[index] > value[clashes].sum() + .0001:
            keep[clashes] = False
            keep[index] = True
    for index in np.flatnonzero(keep):
        if not keep[index]:
            continue
        neighbors = order[conflict[index, order] & ~keep[order]]
        if len(neighbors) < 2:
            continue
        others = keep.copy()
        others[index] = False
        neighbors = neighbors[~conflict[np.ix_(others, neighbors)].any(axis=0)]
        if len(neighbors) < 2:
            continue
        row, col = np.triu_indices(len(neighbors), 1)
        i, j = neighbors[row], neighbors[col]
        gains = value[i] + value[j]
        gains[conflict[i, j]] = -np.inf
        best = gains.argmax()
        if gains[best] > value[index] + .0001:
            keep[index] = False
            keep[[i[best], j[best]]] = True
    return keep


class Selection:
    def __init__(self, areas, containment, previous, overlap, peak=None):
        self.areas = areas
        self.previous = previous
        # Protect the low-size boundary guard from the previous experiment.
        self.protected = previous & ((areas < 550) | (areas > 3000))
        self.conflict = containment >= overlap
        if peak is not None:
            same_center = (peak[:, None] == peak[None, :]) & (peak[:, None] >= .15)
            self.conflict |= same_center & (containment >= .26)
        self.eligible = ((areas >= 500) & (areas <= 3000)
                         & ~(containment[self.protected] >= .42).any(axis=0))
        self.eligible &= ~self.protected

    def select(self, quality, detector, rule):
        cutoff = np.where(self.areas < 1000, rule["small"], rule["large"])
        value = quality + rule["alpha"]*(detector-.25) + rule["anchor"]*self.previous - cutoff
        indexes = np.flatnonzero(self.eligible & (value > 0))
        order = indexes[np.argsort(-value[indexes], kind="stable")]
        keep = np.zeros(len(self.areas), dtype=bool)
        suppressed = np.zeros_like(keep)
        for index in order:
            if not suppressed[index]:
                keep[index] = True
                suppressed |= self.conflict[index]
        if rule["refine"]:
            refine(order, self.conflict, value, keep)
        return keep | self.protected


def rules():
    for small, large, anchor, alpha, overlap, local in product(
            (.23, .30, .37, .44), (.16, .23, .30), (.05, .11, .17),
            (.35, .65), (.42, .53), (False, True)):
        yield dict(small=small, large=large, anchor=anchor, alpha=alpha,
                   overlap=overlap, refine=local)


def sweep(frames, predictions, detector, previous, grid):
    terms = [precompute(f) for f in frames]
    reference = describe(sum(raw_counts(f, k) for f,k in zip(frames, previous, strict=True)))
    cases = {}
    results = []
    for rule in grid:
        overlap, exclusive = rule["overlap"], rule.get("peak", False)
        key = overlap, exclusive
        if key not in cases:
            cases[key] = [Selection(f.areas, f.containment, k, overlap, f.features[:,80] if exclusive else None)
                          for f,k in zip(frames, previous)]
        total = np.zeros((5, 4))
        for case, prediction, d, term in zip(cases[key], predictions, detector, terms, strict=True):
            total += fast_counts(case.select(prediction, d, rule), term)
        results.append(dict(rule=rule, **describe(total)))
    return sorted(results, key=lambda r: r["overall"]["pq"], reverse=True), reference


def main():
    frames, q, d, previous = development()
    rows, reference = sweep(frames, [p[:, 0] for p in q], d, previous, rules())
    CACHE.mkdir(parents=True, exist_ok=True)
    save(CACHE / "joint_development.json", dict(reference=reference, rows=rows))
    best = next((r for r in rows if acceptable(r, reference)), None)
    for name, row in (("best", rows[0]), ("qualifying", best)):
        print(name, None if row is None else (row["rule"], row["overall"], row["500_3000"]), flush=True)


if __name__ == "__main__":
    main()
