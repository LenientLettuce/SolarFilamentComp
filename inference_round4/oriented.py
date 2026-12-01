"""Probe rotated, detector-centered crops with the frozen segmenter."""

from pathlib import Path

import cv2
import numpy as np
import torch

from inference_round2.candidates import Bank, encode_region
from inference_round2.evaluation import overlaps
from inference_round2.views import load_or_generate
from inference_round3.audit import CACHE as PREVIOUS_CACHE
from inference_round3.candidates import blend_supported
from inference_round3.views import cache_views
from inference_round4.data import CACHE, development
from inference_round4.patches import atomic_npz
from inference_study.study import MODEL, ground_truth, load_coco, save
from pipeline.models import load_checkpoint
from pipeline.predict import blend_window


TILE = 256


def local_orientation(probability, x, y, span):
    radius = min(92, max(35, round(span*.65)))
    y0, x0 = max(y-radius,0), max(x-radius,0)
    patch = probability[y0:y+radius+1, x0:x+radius+1]
    row, col = np.indices(patch.shape)
    distance = (row+y0-y)**2+(col+x0-x)**2
    weights = (patch-.31).clip(min=0)**2*np.exp(-distance/(.8*radius**2))
    total = weights.sum()
    if total < 2:
        return 0.
    coordinates = np.column_stack((col.ravel(),row.ravel()))
    w = weights.ravel()
    xy = coordinates-(coordinates*w[:,None]).sum(axis=0)/total
    eigenvalue, axes = np.linalg.eigh((xy*w[:,None]).T@xy/total)
    if eigenvalue[1] < 1.35*max(eigenvalue[0],1):
        return 0.
    vx, vy = axes[:,1]
    angle = np.rad2deg(np.arctan2(vy,vx))
    return (angle+90.)%180.-90.


def transformations(detections, probability):
    strongest = []
    for y,x,confidence,w,h in detections:
        if confidence < .105 or any(np.hypot(y-a,x-b) < 34 for a,b in strongest):
            continue
        strongest.append((y,x))
        span = np.hypot(w,h)
        angle = local_orientation(probability,int(x),int(y),span)
        size = np.clip(1.65*span,210,340)
        matrix = cv2.getRotationMatrix2D((float(x),float(y)),angle,TILE/size)
        matrix[:,2] += np.array([(TILE-1)/2-x,(TILE-1)/2-y])
        yield matrix
        if len(strongest) >= 28:
            break


def paste(matrix, weighted, weight, total, weights):
    inverse = cv2.invertAffineTransform(matrix)
    corners = cv2.transform(np.float64([[[0,0],[0,TILE-1],[TILE-1,0],[TILE-1,TILE-1]]]),inverse)[0]
    x0,y0 = np.maximum(np.floor(corners.min(axis=0)).astype(int)-2,0)
    x1,y1 = np.minimum(np.ceil(corners.max(axis=0)).astype(int)+3,total.shape[::-1])
    inverse[:,2] -= (x0,y0)
    total[y0:y1,x0:x1] += cv2.warpAffine(weighted,inverse,(x1-x0,y1-y0),flags=cv2.INTER_LINEAR)
    weights[y0:y1,x0:x1] += cv2.warpAffine(weight,inverse,(x1-x0,y1-y0),flags=cv2.INTER_LINEAR)


@torch.inference_mode()
def oriented_view(model, image, device, detections, probability):
    matrices = list(transformations(detections,probability))
    total = np.zeros(image.shape,np.float32)
    weights = np.zeros_like(total)
    window = blend_window(TILE,TILE//2)
    for start in range(0,len(matrices),4):
        chunk = matrices[start:start+4]
        patches = [cv2.warpAffine(image,m,(TILE,TILE),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
                   for m in chunk]
        batch = torch.from_numpy(np.stack(patches)).to(device=device,dtype=torch.float32).div_(255).unsqueeze(1)
        with torch.autocast(device.type,dtype=torch.float16,enabled=device.type=="cuda"):
            p = model(batch).float().sigmoid()
            p += model(batch.flip(-1)).float().sigmoid().flip(-1)
            p += model(batch.flip(-2)).float().sigmoid().flip(-2)
        for matrix,prediction in zip(chunk,p[:,0].cpu().numpy()/3,strict=True):
            paste(matrix,prediction*window,window,total,weights)
    np.divide(total,weights,out=total,where=weights>0)
    total[weights<.13] = 0
    return total


def masks(probability, rotated):
    bank = {}
    for p in (rotated,np.where(rotated>0,.68*rotated+.32*probability,0)):
        for threshold in (.44,.57,.70,.83):
            _,labels,stats,_ = cv2.connectedComponentsWithStats((p>=threshold).astype(np.uint8))
            for ident in np.flatnonzero((stats[1:,4]>=500)&(stats[1:,4]<=3000))+1:
                x,y,w,h,area = map(int,stats[ident])
                rle = encode_region(labels[y:y+h,x:x+w]==ident,x,y,p.shape)
                bank[rle["counts"]] = (rle,area)
    return list(bank.values())


def main():
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    frames,*_ = development()
    model,_ = load_checkpoint(MODEL,device)
    truth = ground_truth(load_coco(),[f.name for f in frames])
    counts = np.zeros((3,3),int)
    for i,f in enumerate(frames,1):
        name = Path(f.name).stem
        inputs = load_or_generate(f.name,model,device,"tune")[:4]
        image,native,_,_ = inputs
        wide,contrast = cache_views(f.name,model,device,"tune",inputs)
        prior = blend_supported(native,wide,contrast)
        path = CACHE/"oriented_tune"/(name+".npz")
        if path.exists():
            with np.load(path) as data:
                oriented = data["probability"].astype(np.float32)
        else:
            with np.load(PREVIOUS_CACHE/"tune"/name/"detector_view_wide.npz") as data:
                detections = data["proposals"]
            oriented = oriented_view(model,image,device,detections,prior)
            atomic_npz(path,probability=oriented.astype(np.float16))
        proposals = masks(prior,oriented)
        rles = [rle for rle,_ in proposals]
        areas = np.asarray([area for _,area in proposals],int)
        iou,_,actual = overlaps(Bank(rles,areas,None,None,None,None),truth[f.name])
        np.testing.assert_array_equal(actual,f.truth_areas)
        old = (f.iou>.5).any(axis=0)
        new = (iou>.5).any(axis=0)
        for j,(a,b) in enumerate(((500,999),(1000,1999),(2000,3000))):
            band = (actual>=a)&(actual<=b)
            counts[j] += [band.sum(),(old&band).sum(),((old|new)&band).sum()]
        if i%5==0 or i==len(frames):
            print(f"oriented crops {i}/{len(frames)} {counts.sum(axis=0).tolist()}",flush=True)
    save(CACHE/"oriented_coverage.json",dict(columns=["annotations","previous coverage","rotated coverage"],
                                           counts=counts.tolist()))


if __name__ == "__main__":
    main()
