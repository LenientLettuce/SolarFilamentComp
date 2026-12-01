"""Audit recoverable misses and compare boundary choices on development frames."""

from itertools import product
from pathlib import Path

import numpy as np

from inference_round3.audit import band_counts, describe
from inference_round4.data import acceptable, development
from inference_round5.geometry import CACHE, choose_shapes
from inference_study.study import save


def cached(frames):
    data = []
    for frame in frames:
        path = CACHE/"geometry_tune"/(Path(frame.name).stem+".npz")
        if not path.exists():
            raise ValueError(f"Prepare development geometry for {frame.name}")
        with np.load(path) as fields:
            data.append({key:fields[key] for key in fields.files})
    return data


def score(frame, data, keep, alt, rescue=None):
    iou = np.r_[data["base_iou"][keep],data["alt_iou"][alt]]
    areas = np.r_[data["base_areas"][keep],data["sizes"][alt]]
    if rescue is not None:
        iou = np.r_[iou,frame.iou[rescue]]
        areas = np.r_[areas,frame.areas[rescue]]
    return band_counts(iou,areas,frame.truth_areas,frame.drawing_sizes)


def reference_for(frames,data):
    return describe(sum(band_counts(a["base_iou"],a["base_areas"],f.truth_areas,f.drawing_sizes)
                        for f,a in zip(frames,data,strict=True)))


def audit(frames,data):
    counts = np.zeros((3,5),int)
    for f,a in zip(frames,data,strict=True):
        editable = (a["base_areas"]>=550)&(a["base_areas"]<=3000)
        conflicts = a["base_conflict"]>=.42
        mid = (f.truth_areas>=500)&(f.truth_areas<=3000)
        missed = mid & ~(a["base_iou"]>.5).any(axis=0)
        for ident in np.flatnonzero(missed):
            band = np.searchsorted((1000,2000),f.truth_areas[ident],side="right")
            good = (f.iou[:,ident]>.5)&(f.areas>=500)&(f.areas<=3000)
            if not good.any():
                category = 0
            else:
                eligible = good & ~conflicts[:,~editable].any(axis=1)
                if not eligible.any():
                    category = 1
                else:
                    category = 2+min(2,int(conflicts[eligible].sum(axis=1).min()))
            counts[band,category] += 1
    return dict(rows=["500-999","1000-1999","2000-3000"],
                columns=["no qualifying candidate","protected conflict","can add without conflict",
                         "can replace one mask","requires multiple replacements"],counts=counts.tolist())


def main():
    frames,*_ = development()
    data = cached(frames)
    baseline = reference_for(frames,data)
    audit_results = audit(frames,data)
    rows = []
    families = (1,2,4,8,16,32,56,63)
    for group,threshold,soft in product(families,(.003,.010,.022,.045), (0.,.45)):
        rule = dict(families=group,minimum=threshold,soft=soft)
        total = np.zeros((5,4))
        for f,a in zip(frames,data,strict=True):
            kept,alt = choose_shapes(len(a["base_areas"]),a,rule)
            total += score(f,a,kept,alt)
        rows.append(dict(rule=rule,**describe(total)))
    rows.sort(key=lambda row:row["overall"]["pq"],reverse=True)
    save(CACHE/"boundaries_development.json",dict(reference=baseline,audit=audit_results,rows=rows))
    print("Round four reconstruction",baseline["overall"],flush=True)
    print(audit_results,flush=True)
    best = next((r for r in rows if acceptable(r,baseline)),None)
    for label,row in (("best",rows[0]),("qualifying",best)):
        print(label,None if row is None else (row["rule"],row["overall"],row["500_3000"]),flush=True)


if __name__ == "__main__":
    main()
