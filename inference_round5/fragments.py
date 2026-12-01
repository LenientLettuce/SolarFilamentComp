"""Build larger hypotheses by joining aligned fragments across frozen views."""

from itertools import product
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as coco
import torch

from inference_round2.candidates import Bank, encode_region, pairwise_containment
from inference_round2.evaluation import overlaps
from inference_round3.audit import band_counts, describe
from inference_round3.detector_study import bank_for
from inference_round4.data import acceptable, development
from inference_round4.patches import atomic_npz, image_planes
from inference_round4.predict import load_locked
from inference_round5.boundaries import cached, reference_for
from inference_round5.bridges import aligned
from inference_round5.geometry import CACHE, areas_of, containment, inputs, round4_masks
from inference_round5.relative import PAIR_MODEL, RelativeContour, pair_patch, score
from inference_study.study import MODEL, ground_truth, load_coco, save
from pipeline.bridge_postprocessing import supported_path
from pipeline.models import load_checkpoint


def info_for(rle):
    x,y,w,h = map(int,coco.toBbox(rle))
    binary = coco.decode(rle)[y:y+h,x:x+w].copy()
    pixels = np.argwhere(binary)
    center = pixels.mean(axis=0)
    d = pixels-center
    values,vectors = np.linalg.eigh(d.T@d/len(pixels))
    edge = binary & ~cv2.erode(binary,np.ones((3,3),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)
    points = (np.argwhere(edge)+(y,x)).astype(np.float32)
    return (x,y,w,h),binary,points,(center+(y,x),vectors[:,1],np.sqrt(np.maximum(values,1)))


def union_mask(a,b,evidence):
    box_a,ma,edge_a,shape_a = a
    box_b,mb,edge_b,shape_b = b
    if not aligned(shape_a,shape_b):
        return None
    ax,ay,aw,ah = box_a
    bx,by,bw,bh = box_b
    if np.hypot(max(0,ax-bx-bw,bx-ax-aw),max(0,ay-by-bh,by-ay-ah))>49:
        return None
    distance,inds = cv2.batchDistance(edge_a,edge_b,cv2.CV_32F,normType=cv2.NORM_L2,K=1)
    pos = int(distance.argmin())
    gap = float(distance[pos,0])
    if not 1<=gap<=49:
        return None
    start = tuple(edge_a[pos].astype(int))
    end = tuple(edge_b[inds[pos,0]].astype(int))
    ly,lx = np.rint(np.linspace(start,end,20)).astype(int).T
    if evidence[ly,lx].mean()<.19:
        return None
    path = supported_path(evidence,start,end,.095,35)
    if path is None or len(path)>1.75*gap+6:
        return None
    y,x = np.maximum(np.minimum((min(ay,by),min(ax,bx)),path.min(axis=0))-8,0)
    ey,ex = np.minimum(np.maximum((max(ay+ah,by+bh),max(ax+aw,bx+bw)),path.max(axis=0)+1)+8,evidence.shape)
    binary = np.zeros((ey-y,ex-x),np.uint8)
    binary[ay-y:ay-y+ah,ax-x:ax-x+aw] |= ma
    binary[by-y:by-y+bh,bx-x:bx-x+bw] |= mb
    seam = np.zeros_like(binary)
    local = path-(y,x)
    seam[local[:,0],local[:,1]] = 1
    width = int(np.clip(round(min(shape_a[2][0],shape_b[2][0])),2,7))
    thick = cv2.dilate(seam,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*width+1,)*2))
    binary |= seam | ((thick>0)&(evidence[y:ey,x:ex]>=.145))
    if not 500<=binary.sum()<=3000:
        return None
    return encode_region(binary,x,y,evidence.shape)


def fragment_bank(info,base,owners,quality,image,probability,model):
    bank = info.bank
    sizes = areas_of(base)
    overlaps = containment(bank.rles,base,bank.areas,sizes)
    detector = np.maximum(info.features[:,81],.8*info.features[:,82])
    priority = quality+.40*detector
    fragment = (bank.areas>=200)&(bank.areas<=2000)&((quality>=.12)|(detector>=.18))
    ids = np.flatnonzero(fragment)
    order = ids[np.argsort(-priority[ids],kind="stable")]
    prototypes = []
    suppressed = np.zeros(len(bank.areas),bool)
    for i in order:
        if not suppressed[i]:
            prototypes.append(i)
            suppressed |= info.containment[i]>=.57
        if len(prototypes)>=48:
            break
    planes = image_planes(image)
    evidence = .78*probability+.22*np.clip((planes[1].astype(np.float32)-128)/55,0,1)
    memo = {}
    seen = {}
    for owner in np.flatnonzero((sizes>=550)&(sizes<=2670)):
        anchor = info_for(base[owner])
        keep = np.arange(len(base))!=owner
        for i in prototypes:
            if overlaps[i,owner]>=.44 or (overlaps[i,keep]>=.42).any() or bank.areas[i]+sizes[owner]>3030:
                continue
            x,y,w,h = map(int,coco.toBbox(bank.rles[i]))
            ax,ay,aw,ah = anchor[0]
            dx = max(0,ax-x-w,x-ax-aw)
            dy = max(0,ay-y-h,y-ay-ah)
            if dx*dx+dy*dy>49**2:
                continue
            if i not in memo:
                memo[i] = info_for(bank.rles[i])
            mask = union_mask(anchor,memo[i],evidence)
            if mask is not None:
                seen[(owner,mask["counts"])] = (mask,float(detector[i]))
    alt = [rle for rle,_ in seen.values()]
    anchor = np.array([i for i,_ in seen],int)
    support = np.array([q for _,q in seen.values()],np.float32)
    area = areas_of(alt)
    clash = containment(alt,base,area,sizes)>=.42
    safe = ~(clash & (anchor[:,None]!=np.arange(len(base)))).any(axis=1)
    alt = [r for r,use in zip(alt,safe,strict=True) if use]
    anchor,support,area = anchor[safe],support[safe],area[safe]
    gain = (score(model,np.stack([pair_patch(planes,base[i],rle) for i,rle in zip(anchor,alt)]))
            if alt else np.zeros((0,2),np.float32))
    conflict = pairwise_containment(Bank(alt,area,None,None,None,None))>=.42
    return alt,dict(owners=anchor,areas=area,gain=gain,support=support,conflict=conflict)


def pick(n,fields,rule):
    gain = fields["gain"][:,0]+rule["soft"]*fields["gain"][:,1]
    ids = np.flatnonzero((gain>=rule["minimum"])&(fields["support"]>=rule["support"]))
    order = ids[np.argsort(-gain[ids],kind="stable")]
    keep = np.ones(n,bool)
    use = np.zeros(len(gain),bool)
    blocked = np.zeros_like(use)
    for i in order:
        anchor = fields["owners"][i]
        if keep[anchor] and not blocked[i]:
            keep[anchor] = False
            use[i] = True
            blocked |= fields["conflict"][i]
    return keep,use


def main():
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    frames,prior,_,current = development()
    cached_base = cached(frames)
    baseline = reference_for(frames,cached_base)
    state = load_locked(device)
    _,(_,_,_,models),_ = state
    model,_ = load_checkpoint(MODEL,device)
    relative = RelativeContour().to(device)
    relative.load_state_dict(torch.load(PAIR_MODEL,map_location=device,weights_only=True))
    relative.eval()
    truth = ground_truth(load_coco(),[f.name for f in frames])
    all_fields = []
    for i,(f,q,k) in enumerate(zip(frames,prior,current,strict=True),1):
        path = CACHE/"fragments_tune"/(Path(f.name).stem+".npz")
        if path.exists():
            with np.load(path) as cache:
                fields = {key:cache[key] for key in cache.files}
        else:
            info = bank_for(f.name,model,models["proposal"],device,"tune","wide")
            image,prob = inputs(f.name,model,device,"tune")
            masks,owners = round4_masks(info,image,k,q[:,0],state)
            rles,fields = fragment_bank(info,masks,owners,q[:,0],image,prob,relative)
            iou,sizes,actual = overlaps(Bank(rles,fields["areas"],None,None,None,None),truth[f.name])
            np.testing.assert_array_equal(actual,f.truth_areas)
            np.testing.assert_array_equal(sizes,f.drawing_sizes)
            fields["iou"] = iou
            atomic_npz(path,**fields)
        all_fields.append(fields)
        if i%5==0 or i==len(frames):
            print(f"cross-view fragment candidates {i}/{len(frames)}",flush=True)
    rows = []
    for minimum,soft,support in product((.005,.025,.045,.075,.11), (0.,.45),(.0,.16,.27)):
        rule = dict(minimum=minimum,soft=soft,support=support)
        total = np.zeros((5,4))
        for f,a,b in zip(frames,cached_base,all_fields):
            keep,alt = pick(len(a["base_areas"]),b,rule)
            total += band_counts(np.r_[a["base_iou"][keep],b["iou"][alt]],
                                 np.r_[a["base_areas"][keep],b["areas"][alt]],f.truth_areas,f.drawing_sizes)
        rows.append(dict(rule=rule,**describe(total)))
    rows.sort(key=lambda r:r["overall"]["pq"],reverse=True)
    save(CACHE/"fragments_development.json",dict(reference=baseline,rows=rows))
    best = next((r for r in rows if acceptable(r,baseline)),None)
    for label,row in (("best",rows[0]),("qualifying",best)):
        print(label,None if row is None else (row["rule"],row["overall"],row["500_3000"]),flush=True)


if __name__ == "__main__":
    main()
