"""Probe directionally aligned, image-supported bridges between frozen fragments."""

from pathlib import Path

import cv2
import numpy as np
import torch

from inference_round2.candidates import Bank, encode_region
from inference_round2.evaluation import overlaps
from inference_round4.data import development
from inference_round4.patches import atomic_npz, image_planes
from inference_round5.geometry import CACHE, inputs
from inference_study.study import MODEL, ground_truth, load_coco, save
from pipeline.bridge_postprocessing import candidate_bridges, supported_path
from pipeline.models import load_checkpoint


def moments(labels, stats, i):
    x,y,w,h,_ = stats[i]
    pixels = np.argwhere(labels[y:y+h,x:x+w]==i)
    center = pixels.mean(axis=0)
    offset = pixels-center
    values,axes = np.linalg.eigh((offset.T@offset)/len(pixels))
    return center+(y,x),axes[:,1],np.sqrt(np.maximum(values,1))


def aligned(a,b):
    direction = b[0]-a[0]
    direction /= np.linalg.norm(direction).clip(min=1.)
    aligned_axes = abs(a[1]@b[1])>=.66
    aligned_path = abs(a[1]@direction)>=.67 and abs(b[1]@direction)>=.67
    return aligned_axes and aligned_path and min(a[2][1]/a[2][0],b[2][1]/b[2][0])>=1.35


def bridge_masks(p,image):
    contrast = (image_planes(image)[1].astype(np.float32)-128)/36
    evidence = .77*p+.23*np.clip(contrast/1.6,0,1)
    rles = {}
    for threshold in (.53,.64,.74):
        high,pairs = candidate_bridges(p,threshold,max_gap=54,seed_min_area=130)
        _,labels,stats,_ = cv2.connectedComponentsWithStats(high.astype(np.uint8))
        summary = {}
        for _,left,right,_ in pairs:
            a,b = labels[left],labels[right]
            area = stats[a,4]+stats[b,4]
            if a==b or not 440<=area<=2940:
                continue
            if a not in summary:
                summary[a] = moments(labels,stats,a)
            if b not in summary:
                summary[b] = moments(labels,stats,b)
            if not aligned(summary[a],summary[b]):
                continue
            line_y,line_x = np.rint(np.linspace(left,right,18)).astype(int).T
            if evidence[line_y,line_x].mean()<.22:
                continue
            path = supported_path(evidence,left,right,.105,40)
            if path is None or len(path)>1.7*np.hypot(*(np.subtract(left,right)))+6:
                continue
            boxes = stats[[a,b],:4]
            start = np.minimum(boxes[:,:2].min(axis=0),path[:,::-1].min(axis=0))
            end = np.maximum((boxes[:,:2]+boxes[:,2:]).max(axis=0),path[:,::-1].max(axis=0)+1)
            x,y = np.maximum(start-9,0)
            ex,ey = np.minimum(end+9,p.shape[::-1])
            region = np.s_[y:ey,x:ex]
            pixels = labels[region]
            seam = np.zeros(pixels.shape,np.uint8)
            local = path-(y,x)
            seam[local[:,0],local[:,1]] = 1
            r = int(np.clip(round(.9*min(summary[a][2][0],summary[b][2][0])),2,6))
            wide = cv2.dilate(seam,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,)*2))
            binary = (pixels==a)|(pixels==b)|(seam>0)|((wide>0)&(evidence[region]>=.16))
            size = int(binary.sum())
            if 500<=size<=3000:
                mask = encode_region(binary,x,y,p.shape)
                rles[mask["counts"]] = mask,size
    return list(rles.values())


def main():
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    frames,*_ = development()
    model,_ = load_checkpoint(MODEL,device)
    truth = ground_truth(load_coco(),[f.name for f in frames])
    counts = np.zeros((3,3),int)
    for i,f in enumerate(frames,1):
        path = CACHE/"bridges_tune"/(Path(f.name).stem+".npz")
        if path.exists():
            with np.load(path) as cache:
                iou = cache["iou"]
        else:
            image,p = inputs(f.name,model,device,"tune")
            choices = bridge_masks(p,image)
            rles = [mask for mask,_ in choices]
            areas = np.array([area for _,area in choices],int)
            iou,_,actual = overlaps(Bank(rles,areas,None,None,None,None),truth[f.name])
            np.testing.assert_array_equal(actual,f.truth_areas)
            atomic_npz(path,iou=iou,areas=areas,counts=np.array([r["counts"] for r in rles],dtype="S"))
        old = (f.iou>.5).any(axis=0)
        new = (iou>.5).any(axis=0)
        for j,(lo,hi) in enumerate(((500,999),(1000,1999),(2000,3000))):
            band = (f.truth_areas>=lo)&(f.truth_areas<=hi)
            counts[j] += [band.sum(),(old&band).sum(),((old|new)&band).sum()]
        if i%5==0 or i==len(frames):
            print(f"aligned bridges {i}/{len(frames)} {counts.sum(axis=0).tolist()}",flush=True)
    save(CACHE/"bridge_coverage.json",dict(columns=["annotations","previous coverage","bridge coverage"],
                                           counts=counts.tolist()))


if __name__ == "__main__":
    main()
