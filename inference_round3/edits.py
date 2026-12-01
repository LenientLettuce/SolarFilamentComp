"""Add, replace, and remove mid-size masks relative to the round-two output."""

from itertools import product

import numpy as np

from inference_round3.candidates import eligible_mid


class Anchors:
    def __init__(self, areas, containment, sources, incumbent):
        self.areas = areas
        self.incumbent = incumbent
        self.mid = eligible_mid(areas)
        self.protected = incumbent & ~self.mid
        self.original_mid = np.flatnonzero(incumbent & self.mid)
        self.conflict = containment >= .42
        self.native = sources <= 1
        self.candidates = self.mid & ~incumbent & ~self.conflict[self.protected].any(axis=0)


def edit(anchors, quality, rule):
    keep = anchors.incumbent.copy()
    if not rule["extra"]:
        choices = anchors.candidates & anchors.native
    else:
        choices = anchors.candidates
    original_mid = anchors.original_mid
    if floor := rule.get("guard_below", 0):
        protected = anchors.incumbent & (anchors.areas < floor)
        choices = choices & ~anchors.conflict[protected].any(axis=0)
        original_mid = original_mid[anchors.areas[original_mid] >= floor]
    add = np.where(anchors.areas < 1000, rule["add"], rule.get("add_large", rule["add"]))
    drop = np.where(anchors.areas < 1000, rule["drop"], rule.get("drop_large", rule["drop"]))
    indexes = np.flatnonzero(choices & (quality >= np.minimum(add, rule["swap_floor"])))
    indexes = indexes[np.argsort(-quality[indexes], kind="stable")]
    # A replacement can repair the contour or combine overlapping fragments.
    for index in indexes[quality[indexes] >= rule["swap_floor"]]:
        conflicts = keep & anchors.conflict[index]
        if not conflicts.any() or np.any(conflicts & ~anchors.incumbent):
            continue
        other = quality[conflicts]
        gain = quality[index] - np.maximum(other - .17, .025).sum() - .17
        if gain >= rule["margin"]:
            keep[conflicts] = False
            keep[index] = True
    # Drop the weakest original proposals before admitting new instances.
    keep[original_mid] &= quality[original_mid] >= drop[original_mid]
    suppressed = anchors.conflict[keep].any(axis=0)
    for index in indexes[quality[indexes] >= add[indexes]]:
        if not suppressed[index]:
            keep[index] = True
            suppressed |= anchors.conflict[index]
    return keep


def rules():
    for add, drop, margin, extra in product((.18, .23, .28, .33, .40, .47, .54),
                                            (.00, .07, .11, .15, .19, .23),
                                            (.02, .06, .11, .17), (False, True)):
        yield dict(add=add, drop=drop, margin=margin, swap_floor=.20, extra=extra)
