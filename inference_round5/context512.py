"""Probe the frozen segmenter at native resolution with a larger field of view."""

from pathlib import Path

import cv2
import numpy as np
import torch

from inference_round2.candidates import Bank, encode_region
from inference_round2.evaluation import overlaps
from inference_round3.audit import CACHE as ROUND3_CACHE
from inference_round4.data import development
from inference_round4.patches import atomic_npz
from inference_round5.geometry import CACHE, inputs
from inference_study.study import MODEL, ground_truth, load_coco, save
from pipeline.models import load_checkpoint
from pipeline.predict import blend_window


SIDE = 512


def coordinates(peaks, shape):
    h,w = shape
    out = []
    for y,x,q,_,_ in peaks[np.argsort(-peaks[:,2],kind="stable")]:
        if q < .14:
            break
        yy,xx = min(max(int(y)-SIDE//2,0),h-SIDE),min(max(int(x)-SIDE//2,0),w-SIDE)
        if any(np.hypot(yy-a,xx-b)<100 for a,b in out):
            continue
        out.append((yy,xx))
        if len(out)>=22:
            break
    return out


@torch.inference_mode()
def large_view(model,image,peaks,device):
    coords = coordinates(peaks,image.shape)
    total = np.zeros(image.shape,np.float32)
    weights = np.zeros_like(total)
    window = blend_window(SIDE,SIDE//2)
    for i in range(0,len(coords),2):
        positions = coords[i:i+2]
        batch = torch.from_numpy(np.stack([image[y:y+SIDE,x:x+SIDE] for y,x in positions]))
        batch = batch.to(device=device,dtype=torch.float32).div_(255).unsqueeze(1)
        with torch.autocast(device.type,dtype=torch.float16,enabled=device.type=="cuda"):
            prob = model(batch).float().sigmoid()
            prob += model(batch.flip(-1)).float().sigmoid().flip(-1)
            prob += model(batch.flip(-2)).float().sigmoid().flip(-2)
            prob /= 3
        for (y,x),p in zip(positions,prob[:,0].cpu().numpy(),strict=True):
            region = np.s_[y:y+SIDE,x:x+SIDE]
            total[region] += p*window
            weights[region] += window
    np.divide(total,weights,out=total,where=weights>0)
    total[weights<.13] = 0
    return total


def components(probability,base):
    variants = {}
    fused = np.where(probability>0, .64*probability+.36*base,0)
    for source, p in enumerate((probability,fused)):
        for t in (.39,.52,.65,.78,.87):
            _,labels,stats,_ = cv2.connectedComponentsWithStats((p>=t).astype(np.uint8))
            valid = (stats[1:,4]>=500)&(stats[1:,4]<=3000)
            for ident in np.flatnonzero(valid)+1:
                x,y,w,h,area = map(int,stats[ident])
                mask = encode_region(labels[y:y+h,x:x+w]==ident,x,y,p.shape)
                variants[mask["counts"]] = (mask,area,source,t)
    return list(variants.values())


def main():
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    frames,*_ = development()
    model,_ = load_checkpoint(MODEL,device)
    truth = ground_truth(load_coco(),[f.name for f in frames])
    counts = np.zeros((3,3),int)
    for i,frame in enumerate(frames,1):
        name = Path(frame.name).stem
        path = CACHE/"context512_tune"/(name+".npz")
        if path.exists():
            with np.load(path) as data:
                iou = data["iou"]
        else:
            image,base = inputs(frame.name,model,device,"tune")
            with np.load(ROUND3_CACHE/"tune"/name/"detector_view_wide.npz") as data:
                peaks = data["proposals"]
            p = large_view(model,image,peaks,device)
            choices = components(p,base)
            rles = [mask for mask,*_ in choices]
            areas = np.array([area for _,area,*_ in choices],int)
            iou,_,truth_areas = overlaps(Bank(rles,areas,None,None,None,None),truth[frame.name])
            np.testing.assert_array_equal(truth_areas,frame.truth_areas)
            atomic_npz(path,iou=iou,areas=areas,counts=np.array([r["counts"] for r in rles],dtype="S"),
                       probability=p.astype(np.float16))
        old = (frame.iou>.5).any(axis=0)
        new = (iou>.5).any(axis=0)
        for j,(a,b) in enumerate(((500,999),(1000,1999),(2000,3000))):
            band = (frame.truth_areas>=a)&(frame.truth_areas<=b)
            counts[j] += [band.sum(),(old&band).sum(),((old|new)&band).sum()]
        if i%5==0 or i==len(frames):
            print(f"512-pixel views {i}/{len(frames)} {counts.sum(axis=0).tolist()}",flush=True)
    save(CACHE/"context512_coverage.json",dict(columns=["annotations","previous coverage","larger context coverage"],
                                               counts=counts.tolist()))


if __name__ == "__main__":
    main()
