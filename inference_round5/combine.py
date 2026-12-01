"""Compare compatible contour and center edits on the locked round-four output."""

from pathlib import Path

import numpy as np
import torch

from inference_round3.audit import CACHE as ROUND3_CACHE, band_counts, describe
from inference_round4.data import acceptable, development
from inference_round4.patches import target_scores
from inference_round5.agreement import features, load_models, predict
from inference_round5.boundaries import cached, reference_for
from inference_round5.center_study import Editor, assign_peak, shape_choices
from inference_round5.frame_prior import canonical, crossfit, frame_features
from inference_round5.geometry import CACHE
from inference_study.study import read, save


def center_inputs(frames,device):
    models = load_models(device)
    arrays, x, y, w = [],[],[],[]
    for f in frames:
        path = ROUND3_CACHE/"tune"/Path(f.name).stem/"detector_view_wide.npz"
        with np.load(path) as z:
            peaks = z["proposals"]
            inputs = features(peaks,z["embedding"].astype(np.float32))
        probabilities = np.mean([predict(m,inputs) for m in models],axis=0)
        arrays.append(assign_peak(peaks,f.features,probabilities))
        use = canonical(f)
        x.append(frame_features(f,peaks,use))
        target = target_scores(f.iou[use],f.drawing_sizes)[:,0]
        y.append(target.mean() if len(target) else .23)
        w.append(max(.15,np.sqrt(len(use))/3))
    return arrays,np.asarray(x),np.asarray(y),np.asarray(w)


def best_rows(report,base,n=5):
    rows = report["rows"]
    matching = [r for r in rows if r["500_3000"]["recall"]>=base["500_3000"]["recall"]]
    higher = [r for r in rows if r["500_3000"]["recall"]>base["500_3000"]["recall"]]
    result = []
    for row in rows[:n]+matching[:n]+higher[:n]:
        if row not in result:
            result.append(row)
    return result


def alternatives(frames,method):
    arrays = []
    for frame in frames:
        path = CACHE/f"{method}_tune"/(Path(frame.name).stem+".npz")
        with np.load(path) as z:
            arrays.append({key:z[key] for key in z.files})
    return arrays


def rank_replacements(fields,method,rule):
    g = fields["gain"][:,0]+rule["soft"]*fields["gain"][:,1]
    if method=="relative":
        g += rule["prior"]*fields["prior"]
        valid = (fields["kind"]&rule["kind"])!=0
    elif method=="fragments":
        valid = fields["support"]>=rule["support"]
    else:
        raise ValueError(method)
    ids = np.flatnonzero(valid&(g>=rule["minimum"]))
    return ids[np.argsort(-g[ids],kind="stable")]


def replace(keep,fields,order):
    keep = keep.copy()
    alternate = np.zeros(len(fields["owners"]),bool)
    blocked = np.zeros_like(alternate)
    for index in order:
        anchor = fields["owners"][index]
        if keep[anchor] and not blocked[index]:
            keep[anchor] = False
            alternate[index] = True
            blocked |= fields["conflict"][index]
    return keep,alternate


def main():
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    frames,prior,*_ = development()
    base = cached(frames)
    reference = reference_for(frames,base)
    choices = shape_choices(frames,base,None)
    center,x,y,w = center_inputs(frames,device)
    editors = [Editor(f,c,q[:,0],*e) for f,c,q,e in zip(frames,choices,prior,center)]
    center_configs = [(None,None,[(np.ones(len(a["base_areas"]),bool),np.empty(0,int)) for a in base])]
    for family in ("center","frame"):
        report = read(CACHE/f"{family}_development.json")
        for config in best_rows(report,reference,6):
            rule = config["rule"]
            if family=="frame":
                offset = crossfit(frames,x,y,w,config["reg"])
                adjust = np.clip(config["factor"]*offset,-.15,.15)
            else:
                adjust = np.zeros(len(frames))
            edits = [editor.select({**rule,"add":rule["add"]-bias,"drop":rule["drop"]-bias})
                     for editor,bias in zip(editors,adjust)]
            metadata = dict(rule=rule,reg=config.get("reg"),factor=config.get("factor"))
            center_configs.append((family,metadata,edits))
    shape_configs = [(None,None,None,None)]
    for family in ("relative","fragments"):
        report_path = CACHE/f"{family}_development.json"
        if not report_path.exists():
            continue
        fields = alternatives(frames,family)
        for row in best_rows(read(report_path),reference,7):
            rule = row["rule"]
            order = [rank_replacements(a,family,rule) for a in fields]
            shape_configs.append((family,rule,fields,order))
    rows = []
    for center_method,center_config,edits in center_configs:
        for shape_method,shape_rule,fields,orders in shape_configs:
            total = np.zeros((5,4))
            for j,(frame,a,(keep,rescue)) in enumerate(zip(frames,base,edits,strict=True)):
                if fields is None:
                    iou,areas = a["base_iou"][keep],a["base_areas"][keep]
                else:
                    f = fields[j]
                    keep,alt = replace(keep,f,orders[j])
                    iou = np.r_[a["base_iou"][keep],f["iou"][alt]]
                    areas = np.r_[a["base_areas"][keep],f["areas"][alt]]
                    # These two candidate families have no precomputed cross-overlaps.
                    if alt.any():
                        rescue = np.empty(0,int)
                total += band_counts(np.r_[iou,frame.iou[rescue]],np.r_[areas,frame.areas[rescue]],
                                     frame.truth_areas,frame.drawing_sizes)
            rows.append(dict(center=center_method,center_config=center_config,
                             shape=shape_method,shape_rule=shape_rule,**describe(total)))
    rows.sort(key=lambda r:r["overall"]["pq"],reverse=True)
    save(CACHE/"combined_development.json",dict(reference=reference,rows=rows))
    winner = next((r for r in rows if acceptable(r,reference)),None)
    for label,row in (("best",rows[0]),("qualifying",winner)):
        print(label,None if row is None else {k:row[k] for k in
              ("center","center_config","shape","shape_rule","overall","500_3000","under_500","over_3000")},flush=True)


if __name__ == "__main__":
    main()
