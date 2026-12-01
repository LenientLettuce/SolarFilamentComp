"""Measure contour refinement with a conservative rejection pass."""

from itertools import product
from pathlib import Path

import numpy as np

from inference_round3.audit import describe
from inference_round3.tune import raw_counts
from inference_round4.contours import replace
from inference_round4.data import CACHE, acceptable, development
from inference_round4.surgery import Surgery
from inference_study.study import save


def main():
    frames, prior, detector, current = development()
    with np.load(CACHE/"patch_oof_v1.npz") as source:
        patch = [source[f"q{i}"][:,0] for i in range(len(frames))]
    templates = []
    for f in frames:
        path = CACHE/"consensus_tune"/(Path(f.name).stem+".npz")
        with np.load(path) as data:
            templates.append({k:data[k] for k in data.files})
    cases = [Surgery(f.areas,f.containment,k,f.features[:,80]) for f,k in zip(frames,current)]
    reference = describe(sum(raw_counts(f,k) for f,k in zip(frames,current)))
    rows = []
    contour_rules = [dict(variant=variant,minimum=threshold) for variant in (None,1,2,3)
                     for threshold in (-.01,.015,.04)]
    for weight in (0.,.45,.65):
        q = [(1-weight)*p[:,0]+weight*s for p,s in zip(prior,patch)]
        for drop_d, drop_q, large in product((.18,.24,.30,.36,.42),(.16,.22,.28,.34),(.55,1.)):
            rule = dict(drop_d=drop_d,drop_q=drop_q,drop_large=large,add_d=1.1,add_q=1.1)
            kept = [c.apply(s,d,rule) for c,s,d in zip(cases,q,detector)]
            for shape_rule in contour_rules:
                total = sum(replace(f,k,a,shape_rule) for f,k,a in zip(frames,kept,templates))
                rows.append(dict(weight=weight,prune=rule,contour=shape_rule,**describe(total)))
        print(f"contour and rejection blend {weight} complete",flush=True)
    rows.sort(key=lambda r:r["overall"]["pq"],reverse=True)
    save(CACHE/"contour_prune_development.json",dict(reference=reference,rows=rows))
    best = next((r for r in rows if acceptable(r,reference)),None)
    for label,row in (("best",rows[0]),("qualifying",best)):
        print(label,None if row is None else (row["weight"],row["prune"],row["contour"],
                                               row["overall"],row["500_3000"]),flush=True)


if __name__ == "__main__":
    main()
