"""Cross-fit a region scorer for strong detector centers with no emitted mask."""

from itertools import product
from pathlib import Path

import numpy as np

from inference_round2.tune import split_folds
from inference_round3.audit import band_counts, describe
from inference_round3.candidates import eligible_mid
from inference_round4.data import CACHE, acceptable, development
from inference_round4.fusion import select
from inference_round4.lock import PRESET
from inference_round4.patches import target_scores
from inference_round4.surgery import Surgery
from inference_study.study import read, save


def make_groups(frame):
    peak = frame.features[:, 80]
    eligible = eligible_mid(frame.areas) & (peak>=.095)
    vectors, indexes, targets = [], [], []
    for value in np.unique(peak[eligible]):
        ids = np.flatnonzero(eligible & (peak == value))
        cols = [0,3,4,21,25,26,28,33,38,52,58,64,85,86,88,90]
        x = frame.features[np.ix_(ids,cols)]
        sources = np.unique(frame.sources[ids])
        geometry = np.r_[value,np.log1p(len(ids)),len(sources),np.mean(frame.areas[ids])/1500]
        vectors.append(np.r_[geometry,x.mean(axis=0),x.max(axis=0),x.std(axis=0)])
        indexes.append(ids)
        best_iou = frame.iou[ids].max(axis=0,initial=0)
        target = target_scores(best_iou[None,:],frame.drawing_sizes)[0,0]
        targets.append(target)
    count = 4+3*16
    return np.asarray(vectors,np.float64).reshape(-1,count), indexes, np.asarray(targets,np.float64)


def crossfit(frames,groups,regularization):
    predictions = [None]*len(frames)
    for days in split_folds(frames):
        train = [data for f,data in zip(frames,groups) if f.name[:8] not in days]
        x = np.concatenate([data[0] for data in train])
        y = np.concatenate([data[2] for data in train])
        center = x.mean(axis=0)
        scale = x.std(axis=0).clip(min=.005)
        x = ((x-center)/scale).clip(-5,5)
        weights = np.linalg.solve(x.T@x+regularization*np.eye(x.shape[1]),x.T@(y-y.mean()))
        for i, frame in enumerate(frames):
            if frame.name[:8] in days:
                predictions[i] = y.mean() + ((groups[i][0]-center)/scale).clip(-5,5)@weights
    return predictions


def compute_candidates(frame, groups, previous, quality, patch, use_patch):
    vectors, indexes, _ = groups
    peak = frame.features[:,80]
    peaks_in_use = np.unique(peak[previous])
    protected = (frame.containment[previous]>=.24).any(axis=0)
    rank = quality if not use_patch else .75*quality+.25*patch
    out = []
    for v, ids in zip(vectors,indexes,strict=True):
        if v[0] in peaks_in_use:
            out.append(-1)
            continue
        ids = ids[~protected[ids]]
        out.append(int(ids[rank[ids].argmax()]) if len(ids) else -1)
    return np.asarray(out,int)


def choose(frame, ids, group_q, quality, raw_d, threshold, minimum_d, minimum_q):
    valid = ids >= 0
    inds, q = ids[valid], group_q[valid]
    keep = (q>=threshold)&(raw_d[inds]>=minimum_d)&(quality[inds]>=minimum_q)
    inds,q = inds[keep],q[keep]
    order = np.argsort(-q,kind="stable")
    selected = []
    for i in inds[order]:
        if not np.any(frame.containment[i,selected]>=.42):
            selected.append(i)
    return np.asarray(selected,int)


def main():
    config = read(PRESET)["selection"]
    frames, prior, detector, previous = development()
    groups = [make_groups(f) for f in frames]
    q = [p[:,0] for p in prior]
    with np.load(CACHE/"patch_oof_v1.npz") as cache:
        patch = [cache[f"q{i}"][:,0] for i in range(len(frames))]
    chosen = []
    for f,k,s,d in zip(frames,previous,q,detector):
        pruned = Surgery(f.areas,f.containment,k,f.features[:,80]).apply(s,d,config["prune"])
        path = CACHE/"fusion_tune"/(Path(f.name).stem+".npz")
        with np.load(path) as template:
            retained, added = select(pruned,template,config["minimum"],config["profile"])
            chosen.append((np.r_[f.iou[retained],template["iou"][added]],
                           np.r_[f.areas[retained],template["areas"][added]]))
    reference = describe(sum(band_counts(iou,areas,f.truth_areas,f.drawing_sizes)
                            for f,(iou,areas) in zip(frames,chosen)))
    rows = []
    for penalty, use_patch in product((15.,50.,125.),(False,True)):
        group_scores = crossfit(frames,groups,penalty)
        rescue = [compute_candidates(f,g,k,s,p,use_patch) for f,g,k,s,p in zip(frames,groups,previous,q,patch)]
        for score, d, qual in product((.17,.24,.31,.38,.45),(.23,.31,.39,.47),(.12,.20,.28)):
            total = np.zeros((5,4))
            for f,(iou,areas),ids,g,s,raw in zip(frames,chosen,rescue,group_scores,q,detector):
                add = choose(f,ids,g,s,raw,score,d,qual)
                total += band_counts(np.r_[iou,f.iou[add]],np.r_[areas,f.areas[add]],f.truth_areas,f.drawing_sizes)
            rows.append(dict(rule=dict(penalty=penalty,use_patch=use_patch,score=score,
                                       detector=d,quality=qual),**describe(total)))
    rows.sort(key=lambda r:r["overall"]["pq"],reverse=True)
    save(CACHE/"unclaimed_development.json",dict(reference=reference,rows=rows))
    best = next((r for r in rows if acceptable(r,reference)),None)
    for name,row in (("best",rows[0]),("qualifying",best)):
        print(name,None if row is None else (row["rule"],row["overall"],row["500_3000"]),flush=True)


if __name__ == "__main__":
    main()
