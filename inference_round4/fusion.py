"""Build and safely select alternative contours around established detections."""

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
from inference_round3.predict import load_preset
from inference_round3.tune import raw_counts
from inference_round4.appearance import predict, pretrained
from inference_round4.contours import check_conflicts, contours
from inference_round4.data import CACHE, acceptable, development
from inference_round4.patches import atomic_npz, crop_patch, image_planes
from inference_round4.surgery import Surgery
from inference_study.study import MODEL, TRAIN_IMAGES, ground_truth, load_coco, load_gray, save
from pipeline.models import load_checkpoint


PROFILES = ((.44,.40,0.),(.32,.34,.65),(.53,.43,.75),(.44,.64,.65))


def proposals(info, image, current, quality, model, profiles=range(len(PROFILES))):
    bank = info.bank
    packed = {}
    for profile in profiles:
        neighbor, anchor, smooth = PROFILES[profile]
        rles, owners, _ = contours(bank,info.sources,info.containment,current,quality,
                                   neighbor,anchor,smooth,offsets=(0.,))
        for rle, owner in zip(rles,owners,strict=True):
            key = (int(owner),rle["counts"])
            if key not in packed:
                packed[key] = (rle,1<<profile)
            else:
                old,bits = packed[key]
                packed[key] = (old,bits|(1<<profile))
    rles = [rle for rle,_ in packed.values()]
    owners = np.array([owner for owner,_ in packed],int)
    profile_bits = np.array([bits for _,bits in packed.values()],int)
    valid = check_conflicts(bank,rles,owners,current)
    rles = [rle for rle,use in zip(rles,valid,strict=True) if use]
    owners = owners[valid]
    profile_bits = profile_bits[valid]
    if not rles:
        return rles, dict(owners=owners, bits=profile_bits, areas=np.empty(0,int),
                          gain=np.empty(0,np.float32), conflict=np.zeros((0,0),bool))
    unique, positions = np.unique(owners,return_inverse=True)
    planes = image_planes(image)
    patches, dims = zip(*(crop_patch(planes,rle) for rle in [bank.rles[i] for i in unique]+rles))
    q = predict(model,np.stack(patches),np.asarray(dims,np.float32))[:,0]
    areas = np.array([int(coco.area(rle)) for rle in rles])
    conflict = pairwise_containment(Bank(rles,areas,None,None,None,None)) >= .42
    return rles,dict(owners=owners,bits=profile_bits,areas=areas,
                     gain=q[len(unique):]-q[positions],conflict=conflict)


def select(current, templates, minimum, profile):
    owners = templates["owners"]
    gain = templates["gain"]
    valid = current[owners] & (gain>=minimum)
    if profile is not None:
        valid &= (templates["bits"] & (1<<profile)) != 0
    candidates = np.flatnonzero(valid)
    order = candidates[np.argsort(-gain[candidates],kind="stable")]
    kept = current.copy()
    selected = np.zeros(len(owners),bool)
    suppressed = np.zeros_like(selected)
    for index in order:
        if kept[owners[index]] and not suppressed[index]:
            kept[owners[index]] = False
            selected[index] = True
            suppressed |= templates["conflict"][index]
    return kept,selected


def prepare(frames, quality, current):
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model,_ = load_checkpoint(MODEL,device)
    _,_,_,models = load_preset(device)
    patch = pretrained(device)
    truth = ground_truth(load_coco(),[f.name for f in frames])
    templates = []
    for i,(frame,q,k) in enumerate(zip(frames,quality,current,strict=True),1):
        path = CACHE/"fusion_tune"/(Path(frame.name).stem+".npz")
        if path.exists():
            with np.load(path) as data:
                fields = {key:data[key] for key in data.files}
        else:
            info = bank_for(frame.name,model,models["proposal"],device,"tune","wide")
            np.testing.assert_array_equal(info.bank.areas,frame.areas)
            rles,fields = proposals(info,load_gray(TRAIN_IMAGES/frame.name),k,q,patch)
            iou, sizes, actual = overlaps(Bank(rles,fields["areas"],None,None,None,None),truth[frame.name])
            np.testing.assert_array_equal(sizes,frame.drawing_sizes)
            np.testing.assert_array_equal(actual,frame.truth_areas)
            fields["iou"] = iou
            atomic_npz(path,**fields)
        templates.append(fields)
        if i%10==0 or i==len(frames):
            print(f"fusion candidate frames {i}/{len(frames)}",flush=True)
    return templates


def evaluate(frames,templates,current,threshold,profile):
    rows = []
    for frame,a,k in zip(frames,templates,current,strict=True):
        kept, alt = select(k,a,threshold,profile)
        rows.append(band_counts(np.r_[frame.iou[kept],a["iou"][alt]],np.r_[frame.areas[kept],a["areas"][alt]],
                                frame.truth_areas,frame.drawing_sizes))
    return describe(sum(rows))


def main():
    frames, prior, detector, current = development()
    quality = [p[:,0] for p in prior]
    templates = prepare(frames,quality,current)
    reference = describe(sum(raw_counts(f,k) for f,k in zip(frames,current)))
    cases = [Surgery(f.areas,f.containment,k,f.features[:,80]) for f,k in zip(frames,current)]
    rows = []
    for drop_d,drop_q,large in product((.26,.28,.30,.32,.34),(.24,.28,.32),(.45,.55,.65)):
        prune = dict(drop_d=drop_d,drop_q=drop_q,drop_large=large,add_d=1.1,add_q=1.1)
        retained = [case.apply(q,d,prune) for case,q,d in zip(cases,quality,detector)]
        for profile,minimum in product((None,*range(len(PROFILES))),(.005,.015,.030,.055)):
            outcome = evaluate(frames,templates,retained,minimum,profile)
            rows.append(dict(prune=prune,profile=profile,minimum=minimum,**outcome))
    rows.sort(key=lambda r:r["overall"]["pq"],reverse=True)
    save(CACHE/"fusion_development.json",dict(reference=reference,rows=rows))
    best = next((r for r in rows if acceptable(r,reference)),None)
    for label,row in (("best",rows[0]),("qualifying",best)):
        print(label,None if row is None else (row["prune"],row["profile"],row["minimum"],
                                               row["overall"],row["500_3000"]),flush=True)


if __name__ == "__main__":
    main()
