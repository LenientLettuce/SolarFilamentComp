"""Calibrate detector peaks against agreement across annotator drawings."""

import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from inference_round2.evaluation import verify_split
from inference_round3.detector import detect, point
from inference_round4.patches import atomic_npz
from inference_round4.predict import load_locked
from inference_round5.geometry import CACHE
from inference_study.study import MODEL, TRAIN_IMAGES, load_coco, load_gray, read, save, validation_cohorts
from pipeline.proposal_training import ProposalTraining


MODEL_PATH = CACHE/"center_agreement_v1.pt"


def features(peaks, embedding):
    y,x,confidence,w,h = peaks.T
    hmap,wmap = embedding.shape[-2:]
    iy = np.clip(np.round(y/8).astype(int),0,hmap-1)
    ix = np.clip(np.round(x/8).astype(int),0,wmap-1)
    at_peak = embedding[:,iy,ix].T
    pooled = np.stack([cv2.boxFilter(channel,-1,(5,5))[iy,ix] for channel in embedding],axis=1)
    radius = np.hypot((y-1024)/1024,(x-1024)/1024)
    distance = np.hypot(y[:,None]-y,x[:,None]-x)
    near = (distance<150)&(distance>0)
    neighbors = near.sum(axis=1)
    strongest = np.where(near,confidence[None,:],0).max(axis=1,initial=0)
    frame_density = np.array([(confidence>=level).sum() for level in (.12,.24,.36,.48)],np.float32)/16
    tile = np.broadcast_to(frame_density,(len(peaks),len(frame_density)))
    raw = np.column_stack((confidence,np.log1p(w),np.log1p(h),np.log1p(w*h),radius,
                           np.abs(y-1024)/1024,neighbors/10,strongest))
    return np.column_stack((raw,tile,at_peak,at_peak-pooled)).astype(np.float32)


def labels(peaks, drawings):
    target = np.zeros((len(peaks),3),np.float32)
    used = [drawing for drawing in drawings if drawing]
    if not used:
        return target
    y,x,_,w,h = peaks.T
    for drawing in used:
        score = np.zeros_like(target)
        for annotation in drawing:
            gx,gy,gw,gh = annotation["bbox"]
            px,py,_,_ = point(annotation)
            distance = np.hypot(x-8*px,y-8*py)
            extent = max(gw,gh)
            # Accept a point near the annotated middle or within the box with an aligned extent.
            intersection = (np.maximum(0,np.minimum(x+w/2,gx+gw)-np.maximum(x-w/2,gx))*
                            np.maximum(0,np.minimum(y+h/2,gy+gh)-np.maximum(y-h/2,gy)))
            iou = intersection/np.maximum(w*h+gw*gh-intersection,1)
            close = (distance<=np.clip(.26*extent,20,38)) | ((iou>=.34)&(distance<=.56*extent))
            score[:,0] = np.maximum(score[:,0],close)
            if 500<=annotation["area"]<=3000:
                score[:,1] = np.maximum(score[:,1],close)
                score[:,2] = np.maximum(score[:,2],iou*close)
        target += score
    return target/len(used)


def drawings_for(names):
    coco = load_coco()
    wanted = set(names)
    result = defaultdict(list)
    mapping = {}
    for image in coco["images"]:
        if image["file_name"] in wanted:
            drawing = []
            result[image["file_name"]].append(drawing)
            mapping[image["id"]] = drawing
    for annotation in coco["annotations"]:
        if annotation["image_id"] in mapping:
            mapping[annotation["image_id"]].append(annotation)
    return result


class Agreement(nn.Module):
    def __init__(self, columns=36):
        super().__init__()
        self.register_buffer("center",torch.zeros(columns))
        self.register_buffer("scale",torch.ones(columns))
        self.body = nn.Sequential(nn.Linear(columns,40),nn.SiLU(),nn.Dropout(.14),
                                  nn.Linear(40,24),nn.SiLU(),nn.Dropout(.10),nn.Linear(24,3))

    def forward(self, x):
        return self.body(((x-self.center)/self.scale).clamp(-7,7)).sigmoid()


@torch.inference_mode()
def predict(model,x):
    device = next(model.parameters()).device
    return model(torch.from_numpy(x).to(device)).cpu().numpy()


def fit(model, data, device, seed, epochs=54, rate=.002, deadline=float("inf"), *, runtime=None):
    runtime = runtime or ProposalTraining(device)
    x,y = [torch.from_numpy(arr).to(device) for arr in data]
    torch.manual_seed(seed + runtime.rank)
    if model is None:
        model = Agreement(x.shape[1]).to(device)
        model.center.copy_(x.mean(0))
        model.scale.copy_(x.std(0).clamp(min=.003))
    model.train()
    forward = runtime.wrap(model)
    optimizer = torch.optim.AdamW(model.parameters(),lr=rate,weight_decay=.04,
                                 fused=device.type=="cuda")
    weight = (.25 + x[:,0].clamp(.02,.7)*2)
    sampler = runtime.sampler(len(x), seed)
    batch_size = runtime.batch_size(512)
    steps = 0
    for epoch in range(epochs):
        if sampler is None:
            order = torch.randperm(len(x), device=device)
        else:
            sampler.set_epoch(epoch)
            order = torch.as_tensor(list(sampler), dtype=torch.long, device=device)
        for ids in order.split(batch_size):
            if runtime.expired(deadline, steps):
                return model.eval(), steps
            guess = forward(x[ids])
            loss = ((guess-y[ids]).square().mean(1)*weight[ids]).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            steps += 1
    return model.eval(), steps


def train(data, device, seed):
    return fit(None, data, device, seed)[0]


def load_models(device,path=MODEL_PATH):
    data = torch.load(path,map_location=device,weights_only=True)
    models = []
    for weights in data:
        model = Agreement().to(device)
        model.load_state_dict(weights)
        models.append(model.eval())
    return models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(MODEL,map_location="cpu",weights_only=False)
    cohorts = validation_cohorts(checkpoint)
    names = sorted(checkpoint["split"]["train"])
    folder = CACHE/"center_source"
    manifest = folder/"manifest.json"
    if not manifest.exists():
        folder.mkdir(parents=True,exist_ok=True)
        save(manifest,dict(files=names,split_audit=verify_split(checkpoint,cohorts)))
    elif read(manifest)["files"] != names:
        raise ValueError("The peak cache belongs to a different fitting split")
    _,(_,_,_,round3),_ = load_locked(device)
    detector = round3["proposal"]
    truth = drawings_for(names)
    features_all,labels_all = [],[]
    for start in range(0,len(names),24):
        path = folder/f"{start:04}.npz"
        if not path.exists():
            x,y = [],[]
            for name in names[start:start+24]:
                peaks,embedding = detect(detector,load_gray(TRAIN_IMAGES/name),device,return_features=True)
                embedding = embedding.astype(np.float16).astype(np.float32)
                x.append(features(peaks,embedding))
                y.append(labels(peaks,truth[name]))
            atomic_npz(path,features=np.concatenate(x),target=np.concatenate(y))
            print(f"agreement fitting frames {min(start+24,len(names))}/{len(names)}",flush=True)
        with np.load(path) as data:
            features_all.append(data["features"])
            labels_all.append(data["target"])
    if MODEL_PATH.exists():
        raise FileExistsError(MODEL_PATH)
    dataset = np.concatenate(features_all),np.concatenate(labels_all)
    models = [train(dataset,device,seed) for seed in (4101,8199)]
    torch.save([model.cpu().state_dict() for model in models],MODEL_PATH)
    print(f"Fitted agreement on {len(dataset[0])} detector peaks",flush=True)


if __name__ == "__main__":
    main()
