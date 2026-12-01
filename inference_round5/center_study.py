"""Evaluate cross-drawing center confidence for safe mid-size edits."""

from itertools import product
from pathlib import Path

import numpy as np
import torch

from inference_round3.audit import CACHE as ROUND3_CACHE, band_counts, describe
from inference_round4.data import acceptable, development
from inference_round5.agreement import features, load_models, predict
from inference_round5.boundaries import cached, reference_for
from inference_round5.geometry import CACHE, choose_shapes
from inference_study.study import read, save


def assign_peak(peaks, features_array, scores):
    raw = peaks[:,2]
    order = np.argsort(raw)
    ids = np.full(len(features_array),-1,int)
    center = features_array[:,80].copy()
    evidence = center>0
    bbox = (center==0)&(features_array[:,81]>0)
    center[bbox] = features_array[bbox,81]
    near = (center==0)&(features_array[:,82]>0)
    center[near] = features_array[near,82]
    keep = center>0
    values = center[keep]
    pos = np.searchsorted(raw[order],values).clip(max=len(raw)-1)
    found = np.isclose(raw[order[pos]],values,atol=1e-7,rtol=1e-6)
    ids[np.flatnonzero(keep)[found]] = order[pos[found]]
    estimates = np.zeros((len(ids),3),np.float32)
    estimates[ids>=0] = scores[ids[ids>=0]]
    estimates[bbox] *= .88
    estimates[near] *= .72
    return ids,estimates,evidence


def shape_choices(frames,data,shape):
    results = []
    for frame,a in zip(frames,data,strict=True):
        kept,alt = (choose_shapes(len(a["base_areas"]),a,shape) if shape is not None else
                    (np.ones(len(a["base_areas"]),bool),np.zeros(len(a["sizes"]),bool)))
        areas = np.r_[a["base_areas"][kept],a["sizes"][alt]]
        iou = np.r_[a["base_iou"][kept],a["alt_iou"][alt]]
        owners = np.r_[a["base_owners"][kept],a["base_owners"][a["owners"][alt]]]
        conflicts = np.column_stack((a["base_conflict"][:,kept],a["alt_conflict"][:,alt]))>=.42
        results.append((areas,iou,owners,conflicts))
    return results


class Editor:
    def __init__(self, frame, choice, scores, center_id, estimates, inside):
        self.areas,self.iou,self.owners,self.conflicts = choice
        self.mid = (self.areas>=550)&(self.areas<=3000)
        self.quality = scores
        self.ids = center_id
        self.agreement = estimates
        self.frame = frame
        self.eligible = (frame.areas>=500)&(frame.areas<=3000)&inside
        self.eligible[self.owners] = False

    def select(self, rule):
        owners = self.owners
        center = self.agreement[owners,0]
        raw = self.frame.features[owners,81]
        reliability = .70*center+.30*raw
        cutoff = rule["drop"] + .045*(self.areas<1000)
        quality = rule["drop_q"]*np.where(self.areas<1000,1.,rule["drop_large"])
        pruned = self.mid & (reliability<cutoff) & (self.quality[owners]<quality)
        keep = ~pruned
        available = self.eligible & (self.agreement[:,1]>=rule["add"])
        available &= (self.quality>=rule["add_q"]) & (self.frame.features[:,80]>=.20)
        blocked = self.conflicts[:,keep].any(axis=1)
        used = set(self.ids[owners[keep]])-{-1}
        priorities = self.quality + .40*self.agreement[:,1] + .10*self.agreement[:,2]
        candidates = np.flatnonzero(available&~blocked)
        order = candidates[np.argsort(-priorities[candidates],kind="stable")]
        rescued = []
        for idx in order:
            peak = self.ids[idx]
            if not blocked[idx] and peak not in used:
                rescued.append(idx)
                used.add(peak)
                blocked |= self.frame.containment[idx]>=.42
        return keep,np.asarray(rescued,int)

    def counts(self, rule):
        keep,rescued = self.select(rule)
        return band_counts(np.r_[self.iou[keep],self.frame.iou[rescued]],
                           np.r_[self.areas[keep],self.frame.areas[rescued]],
                           self.frame.truth_areas,self.frame.drawing_sizes)


def main():
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = load_models(device)
    frames,prior,*_ = development()
    data = cached(frames)
    baseline = reference_for(frames,data)
    boundary = read(CACHE/"boundaries_development.json")
    finalist = next((r for r in boundary["rows"] if acceptable(r,baseline)),None)
    shapes = [None,boundary["rows"][0]["rule"]]
    if finalist and finalist["rule"] not in shapes:
        shapes.append(finalist["rule"])
    evidence = []
    for frame in frames:
        path = ROUND3_CACHE/"tune"/Path(frame.name).stem/"detector_view_wide.npz"
        with np.load(path) as cache:
            peaks = cache["proposals"]
            x = features(peaks,cache["embedding"].astype(np.float32))
        q = np.mean([predict(model,x) for model in models],axis=0)
        evidence.append(assign_peak(peaks,frame.features,q))
    rows = []
    for shape in shapes:
        choices = shape_choices(frames,data,shape)
        editors = [Editor(f,c,p[:,0],*e) for f,c,p,e in zip(frames,choices,prior,evidence,strict=True)]
        for drop,drop_q,large,add,add_q in product((0.,.18,.26,.34,.42),(.16,.23,.31),(.45,.75),
                                                 (.31,.43,.55,.67,1.1),(.14,.22,.30)):
            rule = dict(drop=drop,drop_q=drop_q,drop_large=large,add=add,add_q=add_q)
            metrics = describe(sum(editor.counts(rule) for editor in editors))
            rows.append(dict(shape=shape,rule=rule,**metrics))
        print(f"Center agreement sweep with boundary rule {shape}",flush=True)
    rows.sort(key=lambda row:row["overall"]["pq"],reverse=True)
    save(CACHE/"center_development.json",dict(reference=baseline,rows=rows))
    best = next((r for r in rows if acceptable(r,baseline)),None)
    for label,row in (("best",rows[0]),("qualifying",best)):
        print(label,None if row is None else (row["shape"],row["rule"],row["overall"],row["500_3000"]),flush=True)


if __name__ == "__main__":
    main()
