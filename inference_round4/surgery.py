"""Calibrate rejection and rescue separately using detector and contour evidence."""

from itertools import product

import numpy as np

from inference_round3.audit import describe
from inference_round3.candidates import eligible_mid
from inference_round3.tune import fast_counts, precompute, raw_counts
from inference_round4.data import CACHE, acceptable, development
from inference_study.study import save


class Surgery:
    def __init__(self, areas, containment, current, peaks):
        self.areas = areas
        self.current = current
        self.eligible = eligible_mid(areas)
        self.editable = current & self.eligible & (areas >= 550)
        same_peak = (peaks[:, None] == peaks[None, :]) & (peaks[:, None] >= .15)
        self.conflict = (containment >= .42) | (same_peak & (containment >= .26))
        self.novel = ~current & self.eligible
        self.small = areas < 1000

    def apply(self, quality, detector, rule):
        keep = self.current.copy()
        drop_d = rule["drop_d"] + .04*self.small
        drop_q = rule["drop_q"] * np.where(self.small, 1., rule["drop_large"])
        keep[self.editable & (detector < drop_d) & (quality < drop_q)] = False
        qualify = self.novel & (detector >= rule["add_d"]) & (quality >= rule["add_q"])
        order = np.flatnonzero(qualify)
        value = quality + .45*detector
        order = order[np.argsort(-value[order], kind="stable")]
        blocked = self.conflict[keep].any(axis=0)
        for index in order:
            if not blocked[index]:
                keep[index] = True
                blocked |= self.conflict[index]
        return keep


def main():
    frames, prior, detector, current = development()
    with np.load(CACHE/"patch_oof_v1.npz") as source:
        patch = [source[f"q{i}"][:,0] for i in range(len(frames))]
    cases = [Surgery(f.areas,f.containment,k,f.features[:,80]) for f,k in zip(frames,current)]
    terms = [precompute(f) for f in frames]
    reference = describe(sum(raw_counts(f,k) for f,k in zip(frames,current)))
    rows = []
    for blend in (0.,.35,.65):
        q = [(1-blend)*p[:,0]+blend*s for p,s in zip(prior,patch)]
        for drop_d,drop_q,large,add_d,add_q in product(
                (.22,.28,.34,.40), (.16,.24,.32,.40), (.55,1.),
                (.27,.36,.45,.54), (.13,.21,.29)):
            rule = dict(drop_d=drop_d,drop_q=drop_q,drop_large=large,add_d=add_d,add_q=add_q)
            total = np.zeros((5,4))
            for case,p,d,term in zip(cases,q,detector,terms):
                total += fast_counts(case.apply(p,d,rule),term)
            rows.append(dict(weight=blend,rule=rule,**describe(total)))
        print(f"detector surgery blend {blend} complete",flush=True)
    rows.sort(key=lambda r:r["overall"]["pq"],reverse=True)
    save(CACHE/"surgery_development.json",dict(reference=reference,rows=rows))
    best = next((r for r in rows if acceptable(r,reference)),None)
    for label,row in (("best",rows[0]),("qualifying",best)):
        print(label,None if row is None else (row["weight"],row["rule"],row["overall"],row["500_3000"]),flush=True)


if __name__ == "__main__":
    main()
