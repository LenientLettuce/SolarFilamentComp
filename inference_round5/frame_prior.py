"""Cross-fit a frame-level reliability prior from detector and mask evidence."""

from itertools import product
from pathlib import Path

import numpy as np
import torch

from inference_round2.tune import split_folds
from inference_round3.audit import CACHE as ROUND3_CACHE, describe
from inference_round4.data import acceptable, development
from inference_round4.patches import target_scores
from inference_round5.agreement import features, load_models, predict
from inference_round5.boundaries import cached, reference_for
from inference_round5.center_study import Editor, assign_peak, shape_choices
from inference_round5.geometry import CACHE
from inference_study.study import save


def canonical(frame):
    x = frame.features
    use = np.flatnonzero((frame.areas>=500)&(frame.areas<=3000)&(x[:,81]>=.14))
    priority = .65*x[:,81]+.35*x[:,28]
    order = use[np.argsort(-priority[use],kind="stable")]
    selected = []
    blocked = np.zeros(len(x),bool)
    for idx in order:
        if not blocked[idx]:
            selected.append(idx)
            blocked |= frame.containment[idx]>=.42
    return np.asarray(selected,int)


def frame_features(frame,peaks,selected):
    q = peaks[:,2]
    x = frame.features[selected]
    quantiles = np.quantile(q,[.50,.72,.86,.94],axis=0)
    counts = [(q>cutoff).sum() for cutoff in (.14,.26,.38,.50)]
    if len(x):
        columns = (0,3,19,20,21,25,28,38,52,81,85)
        med = np.median(x[:,columns],axis=0)
    else:
        med = np.zeros(11)
    return np.r_[quantiles,counts,len(selected),med]


def fit(x,y,weights,reg):
    center = x.mean(axis=0)
    scale = x.std(axis=0).clip(min=.005)
    avg = np.average(y,weights=weights)
    a = ((x-center)/scale).clip(-4,4)
    coefficients = np.linalg.solve(a.T@(a*weights[:,None])+reg*np.eye(a.shape[1]),a.T@((y-avg)*weights))
    return center,scale,avg,coefficients


def crossfit(frames,x,y,w,reg):
    out = np.zeros(len(frames))
    for fold in split_folds(frames):
        use = np.array([f.name[:8] in fold for f in frames])
        center,scale,avg,coef = fit(x[~use],y[~use],w[~use],reg)
        out[use] = ((x[use]-center)/scale).clip(-4,4)@coef
    return out


def main():
    frames,prior,*_ = development()
    data = cached(frames)
    baseline = reference_for(frames,data)
    models = load_models("cuda" if torch.cuda.is_available() else "cpu")
    x,y,w,agreement = [],[],[],[]
    for f in frames:
        with np.load(ROUND3_CACHE/"tune"/Path(f.name).stem/"detector_view_wide.npz") as source:
            peaks = source["proposals"]
            evidence = features(peaks,source["embedding"].astype(np.float32))
        select = canonical(f)
        x.append(frame_features(f,peaks,select))
        target = target_scores(f.iou[select],f.drawing_sizes)[:,0]
        y.append(target.mean() if len(target) else .23)
        w.append(max(.15,np.sqrt(len(select))/3))
        q = np.mean([predict(m,evidence) for m in models],axis=0)
        agreement.append(assign_peak(peaks,f.features,q))
    x,y,w = map(np.asarray,(x,y,w))
    choices = shape_choices(frames,data,None)
    editors = [Editor(f,c,q[:,0],*e) for f,c,q,e in zip(frames,choices,prior,agreement)]
    rows = []
    for reg in (18,70):
        offsets = crossfit(frames,x,y,w,reg)
        print("frame prior correlation",reg,float(np.corrcoef(offsets,y)[0,1]),flush=True)
        for factor,drop,drop_q,add,add_q in product((.45,.9,1.35),(.16,.26,.36,.44),(.20,.30),
                                                    (.34,.47,.60,.74),(.15,.25)):
            rule = dict(drop=drop,drop_q=drop_q,drop_large=.55,add=add,add_q=add_q)
            total = np.zeros((5,4))
            for editor,offset in zip(editors,offsets,strict=True):
                bias = np.clip(factor*offset,-.15,.15)
                total += editor.counts({**rule,"drop":drop-bias,"add":add-bias})
            rows.append(dict(rule=rule,reg=reg,factor=factor,**describe(total)))
    rows.sort(key=lambda r:r["overall"]["pq"],reverse=True)
    save(CACHE/"frame_development.json",dict(reference=baseline,rows=rows))
    best = next((r for r in rows if acceptable(r,baseline)),None)
    for label,row in (("best",rows[0]),("qualifying",best)):
        print(label,None if row is None else (row["reg"],row["factor"],row["rule"],
                                               row["overall"],row["500_3000"]),flush=True)


if __name__ == "__main__":
    main()
