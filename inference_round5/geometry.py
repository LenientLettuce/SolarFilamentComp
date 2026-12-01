"""Generate conservative local boundary alternatives for round-four masks."""

from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as coco
import torch

from inference_round2.candidates import Bank, encode_region, pairwise_containment
from inference_round2.evaluation import overlaps
from inference_round2.views import load_or_generate
from inference_round3.audit import CACHE as ROUND3_CACHE
from inference_round3.candidates import blend_supported
from inference_round3.detector_study import bank_for
from inference_round3.guided import support
from inference_round3.views import cache_views
from inference_round4.appearance import predict
from inference_round4.data import development
from inference_round4.fusion import proposals, select
from inference_round4.patches import atomic_npz, crop_patch, image_planes
from inference_round4.predict import load_locked
from inference_round4.surgery import Surgery
from inference_study.study import MODEL, ground_truth, load_coco
from pipeline.data import PROJECT_ROOT
from pipeline.models import load_checkpoint


DIR = Path(__file__).resolve().parent
CACHE = PROJECT_ROOT / "runs/inference_round5"


def areas_of(rles):
    return np.array([int(coco.area(rle)) for rle in rles], dtype=int)


def containment(left, right, left_areas, right_areas):
    if not left or not right:
        return np.zeros((len(left),len(right)),np.float32)
    iou = np.asarray(coco.iou(left,right,[0]*len(right)))
    intersection = np.rint(iou*(left_areas[:,None]+right_areas[None,:])/(1+iou))
    return (intersection/np.minimum(left_areas[:,None],right_areas[None,:])).astype(np.float32)


def round4_masks(info, image, current, quality, state):
    config,_,model = state
    bank = info.bank
    rule = config["selection"]
    filtered = Surgery(bank.areas,info.containment,current,info.features[:,80]).apply(
        quality,support(info.features),rule["prune"])
    profile = rule["profile"]
    rles,templates = proposals(info,image,current,quality,model,
                               profiles=range(4) if profile is None else (profile,))
    keep, alternate = select(filtered,templates,rule["minimum"],profile)
    final = [bank.rles[i] for i in np.flatnonzero(keep)] + [rles[i] for i in np.flatnonzero(alternate)]
    owners = np.r_[np.flatnonzero(keep),templates["owners"][alternate]]
    return final,owners


def variants(rle, probability, contrast):
    x,y,w,h = map(int,coco.toBbox(rle))
    ih,iw = rle["size"]
    x0,y0 = max(0,x-12),max(0,y-12)
    region = np.s_[y0:min(ih,y+h+12),x0:min(iw,x+w+12)]
    base = coco.decode(rle)[region]
    d = cv2.distanceTransform(base,cv2.DIST_L2,3)-cv2.distanceTransform(1-base,cv2.DIST_L2,3)
    p = probability[region]
    c = contrast[region].astype(np.float32)/36
    edge = (d>0)&(d<=1.5)
    p_delta = np.clip(p-np.median(p[edge]),-.45,.45)
    c_delta = np.clip(c-np.median(c[edge]),-1.3,1.3)
    smoothed = cv2.GaussianBlur(d,(0,0),1.35)
    fields = ((0,smoothed,0.),(1,smoothed,.9),(1,smoothed,1.7),
              (2,smoothed,-.9),(2,smoothed,-1.7),
              (3,smoothed+3.4*p_delta,0.),(3,smoothed+6*p_delta,0.),
              (4,smoothed+.9*c_delta,0.),(4,smoothed+1.6*c_delta,0.),
              (5,smoothed+3.4*p_delta+1.1*c_delta,0.))
    for family,field,cutoff in fields:
        _,labels = cv2.connectedComponents((field>cutoff).astype(np.uint8))
        counts = np.bincount(labels[base>0])
        if len(counts)<2 or counts[1:].max()==0:
            continue
        mask = labels == (1+counts[1:].argmax())
        if not 500<=mask.sum()<=3000:
            continue
        if (mask&(base>0)).sum() < .61*(mask|(base>0)).sum():
            continue
        candidate = encode_region(mask,x0,y0,(ih,iw))
        if candidate["counts"] != rle["counts"]:
            yield family,candidate


def shape_bank(rles,image,probability,model):
    areas = areas_of(rles)
    planes = image_planes(image)
    candidates = {}
    for index in np.flatnonzero((areas>=550)&(areas<=3000)):
        for family,rle in variants(rles[index],probability,planes[1]):
            key = (index,rle["counts"])
            if key in candidates:
                original,bits = candidates[key]
                candidates[key] = original,bits|(1<<family)
            else:
                candidates[key] = rle,1<<family
    owners = np.array([i for i,_ in candidates],int)
    masks = [m for m,_ in candidates.values()]
    family = np.array([bits for _,bits in candidates.values()],int)
    sizes = areas_of(masks)
    conflicts = containment(masks,rles,sizes,areas)
    valid = ~((conflicts>=.42)&(owners[:,None]!=np.arange(len(rles)))).any(axis=1)
    masks = [m for m,use in zip(masks,valid,strict=True) if use]
    owners,sizes,family = owners[valid],sizes[valid],family[valid]
    gains = np.empty(0,np.float32)
    if masks:
        unique,pos = np.unique(owners,return_inverse=True)
        patches,geometry = zip(*(crop_patch(planes,m) for m in [rles[i] for i in unique]+masks))
        q = predict(model,np.stack(patches),np.asarray(geometry,np.float32))
        gains = (q[len(unique):]-q[pos]).astype(np.float32)
    else:
        gains = gains.reshape(0,3)
    conflict = pairwise_containment(Bank(masks,sizes,None,None,None,None))>=.42
    return masks,dict(owners=owners,sizes=sizes,family=family,gain=gains,conflict=conflict)


def choose_shapes(size,alternatives,rule):
    gain = alternatives["gain"][:,0]+rule["soft"]*alternatives["gain"][:,2]
    allowed = (gain>=rule["minimum"]) & ((alternatives["family"]&rule["families"])!=0)
    use = np.flatnonzero(allowed)
    order = use[np.argsort(-gain[use],kind="stable")]
    keep = np.ones(size,bool)
    selected = np.zeros(len(gain),bool)
    blocked = np.zeros_like(selected)
    for j in order:
        anchor = alternatives["owners"][j]
        if keep[anchor] and not blocked[j]:
            keep[anchor] = False
            selected[j] = True
            blocked |= alternatives["conflict"][j]
    return keep,selected


def inputs(name, model, device, cohort):
    image,native,centered,weight,*_ = load_or_generate(name,model,device,cohort)
    wide,contrast = cache_views(name,model,device,cohort,(image,native,centered,weight))
    path = ROUND3_CACHE/cohort/Path(name).stem/"detector_view_wide.npz"
    with np.load(path) as data:
        detected = data["probability"].astype(np.float32)
    return image,blend_supported(native,wide,contrast,detected)


def prepare(frames, quality, current):
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = load_locked(device)
    _,(_,_,_,models),appearance = state
    model,_ = load_checkpoint(MODEL,device)
    truth = ground_truth(load_coco(),[f.name for f in frames])
    results = []
    for i,(f,q,k) in enumerate(zip(frames,quality,current,strict=True),1):
        path = CACHE/"geometry_tune"/(Path(f.name).stem+".npz")
        if path.exists():
            with np.load(path) as data:
                fields = {key:data[key] for key in data.files}
        else:
            info = bank_for(f.name,model,models["proposal"],device,"tune","wide")
            np.testing.assert_array_equal(f.areas,info.bank.areas)
            image,p = inputs(f.name,model,device,"tune")
            base,owners = round4_masks(info,image,k,q,state)
            masks,fields = shape_bank(base,image,p,appearance)
            base_areas = areas_of(base)
            iou,sizes,actual = overlaps(Bank(base,base_areas,None,None,None,None),truth[f.name])
            np.testing.assert_array_equal(sizes,f.drawing_sizes)
            np.testing.assert_array_equal(actual,f.truth_areas)
            alt_iou,_,_ = overlaps(Bank(masks,fields["sizes"],None,None,None,None),truth[f.name])
            fields.update(base_areas=base_areas,base_iou=iou,base_owners=owners,
                          alt_iou=alt_iou,base_conflict=containment(info.bank.rles,base,f.areas,base_areas),
                          alt_conflict=containment(info.bank.rles,masks,f.areas,fields["sizes"]))
            atomic_npz(path,**fields)
        results.append(fields)
        if i%5==0 or i==len(frames):
            print(f"round-five boundary candidates {i}/{len(frames)}",flush=True)
    return results


if __name__ == "__main__":
    frames,prior,_,previous = development()
    prepare(frames,[p[:,0] for p in prior],previous)
