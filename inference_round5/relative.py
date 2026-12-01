"""Learn relative contour quality from paired masks on the original training split."""

import argparse
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as coco
import torch
from torch import nn

from inference_round2.candidates import Bank, encode_region
from inference_round2.evaluation import overlaps
from inference_round4.data import CACHE as ROUND4_CACHE
from inference_round4.patches import atomic_npz, frozen_candidates, image_planes, target_scores
from inference_round5.geometry import CACHE, areas_of
from inference_study.study import MODEL, TRAIN_IMAGES, ground_truth, load_coco, load_gray, read


SIDE = 48
PAIR_MODEL = CACHE/"relative_contour_v1.pt"


def pair_patch(planes, left, right):
    boxes = np.array([coco.toBbox(left),coco.toBbox(right)],int)
    xy = boxes[:,:2].min(axis=0)
    end = (boxes[:,:2]+boxes[:,2:]).max(axis=0)
    padding = np.maximum(11,np.rint((end-xy)*.32).astype(int))
    x,y = np.maximum(xy-padding,0)
    ex,ey = np.minimum(end+padding,planes[0].shape[::-1])
    region = np.s_[y:ey,x:ex]
    channels = [cv2.resize(p[region],(SIDE,SIDE),interpolation=cv2.INTER_AREA) for p in planes]
    for rle in (left,right):
        mask = coco.decode(rle)[region].astype(np.float32)
        channels.append((255*cv2.resize(mask,(SIDE,SIDE),interpolation=cv2.INTER_AREA)).astype(np.uint8))
    return np.stack(channels)


def perturb(rle,rng):
    x,y,w,h = map(int,coco.toBbox(rle))
    ih,iw = rle["size"]
    px,py = max(x-14,0),max(y-14,0)
    mask = coco.decode(rle)[py:min(ih,y+h+14),px:min(iw,x+w+14)]
    d = cv2.distanceTransform(mask,cv2.DIST_L2,3)-cv2.distanceTransform(1-mask,cv2.DIST_L2,3)
    smooth = cv2.GaussianBlur(d,(0,0),.85)
    proposals = [rle]
    for step in (-2.1,-.85,.85,2.1):
        binary = smooth>step
        if 330<=binary.sum()<=4200:
            proposals.append(encode_region(binary,px,py,(ih,iw)))
    for _ in range(2):
        shift = rng.integers(-7,8,2)
        matrix = np.float32([[1,0,shift[0]],[0,1,shift[1]]])
        binary = cv2.warpAffine(mask,matrix,(mask.shape[1],mask.shape[0]),flags=cv2.INTER_NEAREST)
        if 330<=binary.sum()<=4200:
            proposals.append(encode_region(binary,px,py,(ih,iw)))
    return list({p["counts"]:p for p in proposals}.values())


def write_source(name,truth,path):
    rng = np.random.default_rng(int(name[:12]))
    gt = [rle for drawing in truth for rle in drawing if 400<=coco.area(rle)<=3800]
    actual = list({rle["counts"]:rle for rle in frozen_candidates(name)}.values())
    if len(actual)>15:
        actual = [actual[i] for i in rng.choice(len(actual),15,replace=False)]
    centers = gt+actual
    proposals,groups = [],[]
    for rle in centers:
        group = perturb(rle,rng)
        if len(group)<2:
            continue
        start = len(proposals)
        proposals.extend(group)
        groups.append((start,len(group)))
    if not groups:
        return
    areas = areas_of(proposals)
    iou,drawings,_ = overlaps(Bank(proposals,areas,None,None,None,None),truth)
    outcomes = target_scores(iou,drawings)
    planes = image_planes(load_gray(TRAIN_IMAGES/name))
    examples,delta = [],[]
    for start,size in groups:
        choices = np.array([(a,b) for a in range(size) for b in range(a+1,size)])
        if len(choices)>6:
            choices = choices[rng.choice(len(choices),6,replace=False)]
        for a,b in choices+start:
            examples.append(pair_patch(planes,proposals[a],proposals[b]))
            delta.append(outcomes[b,[0,2]]-outcomes[a,[0,2]])
    atomic_npz(path,patches=np.stack(examples),target=np.asarray(delta,np.float32))


class RelativeContour(nn.Module):
    def __init__(self):
        super().__init__()
        self.convs = nn.Sequential(
            nn.Conv2d(4,16,5,2,2),nn.GroupNorm(4,16),nn.SiLU(),
            nn.Conv2d(16,24,3,2,1),nn.GroupNorm(4,24),nn.SiLU(),
            nn.Conv2d(24,32,3,2,1),nn.GroupNorm(4,32),nn.SiLU(),
            nn.Conv2d(32,32,3,1,1),nn.GroupNorm(4,32),nn.SiLU(),
            nn.AdaptiveAvgPool2d((2,2)),nn.Flatten(),
            nn.Linear(128,32),nn.SiLU(),nn.Linear(32,2))

    def forward(self,x):
        x = x-.5
        forward,reverse = self.convs(torch.cat((x,x[:,[0,1,3,2]]))).chunk(2)
        return (forward-reverse).tanh()


@torch.inference_mode()
def score(model,patches):
    device = next(model.parameters()).device
    results = []
    for p in torch.from_numpy(patches).to(device).split(160):
        x = p.float()/255
        guess = torch.stack((model(x),model(x.flip(-1)),model(x.flip(-2)))).mean(0)
        results.append(guess.cpu().numpy())
    return np.concatenate(results)


def train(x,y,device):
    torch.manual_seed(5026)
    model = RelativeContour().to(device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=.0017,weight_decay=.03,
                                 fused=device.type=="cuda")
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,30,eta_min=.0002)
    rng = np.random.default_rng(5026)
    for epoch in range(30):
        total = 0.
        for ids in torch.randperm(len(x),device=device).split(160):
            patch = x[ids].float()/255
            if rng.random()<.5:
                patch = patch.flip(-1)
            if rng.random()<.5:
                patch = patch.flip(-2)
            if rng.random()<.5:
                patch = patch.transpose(-1,-2)
            with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=="cuda"):
                out = model(patch)
            targets = y[ids]
            error = (out.float()-targets).square()
            loss = (error[:,0]+.6*error[:,1]).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.detach()
        schedule.step()
        if epoch in (0,9,19,29):
            print(f"relative contour epoch {epoch+1}/30 loss {total.item():.4f}",flush=True)
    return model.cpu().eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    if PAIR_MODEL.exists():
        raise FileExistsError(PAIR_MODEL)
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(MODEL,map_location="cpu",weights_only=False)
    names = read(ROUND4_CACHE/"patch_source"/"manifest.json")["names"]
    if not set(names)<=set(checkpoint["split"]["train"]):
        raise ValueError("Contour fitting frames are outside the frozen checkpoint training split")
    truth = ground_truth(load_coco(),names)
    arrays = []
    for i,name in enumerate(names,1):
        path = CACHE/"relative_source"/(Path(name).stem+".npz")
        if not path.exists():
            write_source(name,truth[name],path)
        if path.exists():
            with np.load(path) as fields:
                arrays.append((fields["patches"],fields["target"]))
        if i%40==0 or i==len(names):
            print(f"relative contour source {i}/{len(names)}",flush=True)
    x,y = [torch.from_numpy(np.concatenate(arr)).to(device) for arr in zip(*arrays)]
    print(f"Relative contour training pairs {len(x)}",flush=True)
    model = train(x,y,device)
    torch.save(model.state_dict(),PAIR_MODEL)


if __name__ == "__main__":
    main()
