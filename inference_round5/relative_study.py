"""Test pairwise contour scoring on candidates near emitted mid-size masks."""

from itertools import product
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as coco
import torch

from inference_round2.candidates import Bank, pairwise_containment
from inference_round2.evaluation import overlaps
from inference_round3.audit import band_counts, describe
from inference_round3.detector_study import bank_for
from inference_round4.data import acceptable, development
from inference_round4.patches import atomic_npz, image_planes
from inference_round4.predict import load_locked
from inference_round5.boundaries import cached, reference_for
from inference_round5.geometry import CACHE, areas_of, containment, inputs, round4_masks, variants
from inference_round5.relative import PAIR_MODEL, RelativeContour, pair_patch, score
from inference_study.study import MODEL, ground_truth, load_coco, save
from pipeline.models import load_checkpoint


def pair_bank(info, base, origins, quality, image, probability, model):
    sizes = areas_of(base)
    left = containment(info.bank.rles,base,info.bank.areas,sizes)
    intersection = left*np.minimum(info.bank.areas[:,None],sizes[None,:])
    iou = intersection/(info.bank.areas[:,None]+sizes[None,:]-intersection)
    planes = image_planes(image)
    pairs = {}
    for owner in np.flatnonzero((sizes>=550)&(sizes<=3000)):
        old = origins[owner]
        eligible = (info.bank.areas>=500)&(info.bank.areas<=3000)
        eligible &= (iou[:,owner]>=.35)&(iou[:,owner]<.995)
        other = np.arange(len(base))!=owner
        eligible &= ~(left[:,other]>=.42).any(axis=1)
        alternatives = []
        for source in np.unique(info.sources[eligible]):
            ids = np.flatnonzero(eligible&(info.sources==source))
            best = ids[np.argmax(quality[ids]+.18*iou[ids,owner])]
            alternatives.append(best)
        for i in alternatives:
            mask = info.bank.rles[i]
            pairs[(owner,mask["counts"])] = (mask,1,quality[i]-quality[old])
        for _,mask in variants(base[owner],probability,planes[1]):
            key = owner,mask["counts"]
            if key in pairs:
                old_mask,kind,prior = pairs[key]
                pairs[key] = old_mask,kind|2,prior
            else:
                pairs[key] = mask,2,0.
    owners = np.asarray([i for i,_ in pairs],int)
    rles = [rle for rle,_,_ in pairs.values()]
    kinds = np.array([k for _,k,_ in pairs.values()],int)
    prior = np.array([p for _,_,p in pairs.values()],np.float32)
    areas = areas_of(rles)
    overlaps = containment(rles,base,areas,sizes)
    safe = ~((overlaps>=.42)&(owners[:,None]!=np.arange(len(base)))).any(axis=1)
    rles = [mask for mask,use in zip(rles,safe,strict=True) if use]
    owners,kinds,prior,areas = owners[safe],kinds[safe],prior[safe],areas[safe]
    if rles:
        patches = np.stack([pair_patch(planes,base[owner],mask) for owner,mask in zip(owners,rles)])
        gain = score(model,patches)
    else:
        gain = np.zeros((0,2),np.float32)
    conflict = pairwise_containment(Bank(rles,areas,None,None,None,None))>=.42
    return rles,dict(owners=owners,kind=kinds,prior=prior,areas=areas,gain=gain,conflict=conflict)


def pick(n, fields, rule):
    gain = fields["gain"][:,0]+rule["soft"]*fields["gain"][:,1]+rule["prior"]*fields["prior"]
    valid = (gain>=rule["minimum"])&((fields["kind"]&rule["kind"])!=0)
    use = np.flatnonzero(valid)
    order = use[np.argsort(-gain[use],kind="stable")]
    keep = np.ones(n,bool)
    accept = np.zeros(len(gain),bool)
    blocked = np.zeros_like(accept)
    for i in order:
        owner = fields["owners"][i]
        if keep[owner] and not blocked[i]:
            keep[owner] = False
            accept[i] = True
            blocked |= fields["conflict"][i]
    return keep,accept


def prepare(frames,prior,current):
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = load_locked(device)
    _,(_,_,_,models),_ = state
    model,_ = load_checkpoint(MODEL,device)
    paired = RelativeContour().to(device)
    paired.load_state_dict(torch.load(PAIR_MODEL,map_location=device,weights_only=True))
    paired.eval()
    truth = ground_truth(load_coco(),[f.name for f in frames])
    data = []
    for i,(f,q,k) in enumerate(zip(frames,prior,current,strict=True),1):
        path = CACHE/"relative_tune"/(Path(f.name).stem+".npz")
        if path.exists():
            with np.load(path) as z:
                fields = {key:z[key] for key in z.files}
        else:
            info = bank_for(f.name,model,models["proposal"],device,"tune","wide")
            image,p = inputs(f.name,model,device,"tune")
            base,origins = round4_masks(info,image,k,q[:,0],state)
            rles,fields = pair_bank(info,base,origins,q[:,0],image,p,paired)
            iou,sizes,actual = overlaps(Bank(rles,fields["areas"],None,None,None,None),truth[f.name])
            np.testing.assert_array_equal(actual,f.truth_areas)
            np.testing.assert_array_equal(sizes,f.drawing_sizes)
            fields["iou"] = iou
            atomic_npz(path,**fields)
        data.append(fields)
        if i%5==0 or i==len(frames):
            print(f"paired contour candidates {i}/{len(frames)}",flush=True)
    return data


def main():
    frames,prior,_,current = development()
    base = cached(frames)
    baseline = reference_for(frames,base)
    alternatives = prepare(frames,prior,current)
    rows = []
    for kind,minimum,soft,prior in product((1,2,3),(.008,.020,.038,.065,.10),(0.,.40),(.0,.35)):
        rule = dict(kind=kind,minimum=minimum,soft=soft,prior=prior)
        total = np.zeros((5,4))
        for f,b,a in zip(frames,base,alternatives,strict=True):
            kept,selected = pick(len(b["base_areas"]),a,rule)
            total += band_counts(np.r_[b["base_iou"][kept],a["iou"][selected]],
                                 np.r_[b["base_areas"][kept],a["areas"][selected]],
                                 f.truth_areas,f.drawing_sizes)
        rows.append(dict(rule=rule,**describe(total)))
    rows.sort(key=lambda r:r["overall"]["pq"],reverse=True)
    save(CACHE/"relative_development.json",dict(reference=baseline,rows=rows))
    best = next((r for r in rows if acceptable(r,baseline)),None)
    for label,row in (("best",rows[0]),("qualifying",best)):
        print(label,None if row is None else (row["rule"],row["overall"],row["500_3000"]),flush=True)


if __name__ == "__main__":
    main()
