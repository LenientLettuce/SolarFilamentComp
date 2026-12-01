"""Refine the development operating point around the strongest compatible edits."""

from itertools import product

import numpy as np
import torch

from inference_round3.audit import describe
from inference_round3.evaluation import Frame
from inference_round3.tune import fast_counts, precompute
from inference_round4.data import acceptable, development
from inference_round5.boundaries import cached, reference_for
from inference_round5.center_study import Editor, shape_choices
from inference_round5.combine import alternatives, center_inputs, rank_replacements, replace
from inference_round5.frame_prior import crossfit
from inference_round5.geometry import CACHE
from inference_study.study import save


def main():
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    frames,prior,*_ = development()
    base = cached(frames)
    reference = reference_for(frames,base)
    geometry = alternatives(frames,"relative")
    choices = shape_choices(frames,base,None)
    evidence,x,y,w = center_inputs(frames,device)
    editors = [Editor(f,c,q[:,0],*e) for f,c,q,e in zip(frames,choices,prior,evidence)]
    terms = []
    for f,b,a in zip(frames,base,geometry,strict=True):
        iou = np.r_[b["base_iou"],a["iou"],f.iou]
        areas = np.r_[b["base_areas"],a["areas"],f.areas]
        terms.append(precompute(Frame(f.name,areas,None,0,None,None,iou,f.drawing_sizes,f.truth_areas)))
    orders = []
    for limit,soft in product((.048,.065,.080,.10),(0.,.40)):
        rule = dict(kind=2,minimum=limit,soft=soft,prior=0.)
        orders.append((rule,[rank_replacements(a,"relative",rule) for a in geometry]))
    rows = []
    for reg in (18,70):
        offsets = crossfit(frames,x,y,w,reg)
        for factor,drop,drop_q,large,add in product((.35,.60,.85),(.22,.25,.28),(.17,.20,.23),
                                                   (.45,.55),(.31,.36,.42)):
            rule = dict(drop=drop,drop_q=drop_q,drop_large=large,add=add,add_q=.15)
            bias = np.clip(factor*offsets,-.15,.15)
            edits = [editor.select({**rule,"drop":drop-d,"add":add-d})
                     for editor,d in zip(editors,bias)]
            for shape,order in orders:
                total = np.zeros((5,4))
                for f,a,(keep,rescue),rank,term in zip(frames,geometry,edits,order,terms,strict=True):
                    keep,alt = replace(keep,a,rank)
                    take = np.zeros(len(f.areas),bool)
                    if not alt.any():
                        take[rescue] = True
                    total += fast_counts(np.r_[keep,alt,take],term)
                rows.append(dict(center="frame",center_config=dict(rule=rule,reg=reg,factor=factor),
                                 shape="relative",shape_rule=shape,**describe(total)))
        print(f"Refined frame calibration {reg} complete",flush=True)
    rows.sort(key=lambda row:row["overall"]["pq"],reverse=True)
    save(CACHE/"refined_development.json",dict(reference=reference,rows=rows))
    best = next((row for row in rows if acceptable(row,reference)),None)
    for label,row in (("best",rows[0]),("qualifying",best)):
        print(label,None if row is None else {k:row[k] for k in
              ("center_config","shape_rule","overall","500_3000","under_500","over_3000")},flush=True)


if __name__ == "__main__":
    main()
