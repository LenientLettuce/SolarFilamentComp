"""Mask quality and center agreement models and their fitting loops."""

from collections import defaultdict

import cv2
import numpy as np
import torch
from torch import nn

from pipeline.data import load_coco
from pipeline.proposal_candidates import eligible_mid
from pipeline.proposal_detector import point
from pipeline.proposal_training import ProposalTraining


class MidVerifier(nn.Module):
    def __init__(self, features, width=32):
        super().__init__()
        self.register_buffer("center", torch.zeros(features))
        self.register_buffer("scale", torch.ones(features))
        self.layers = nn.Sequential(nn.Linear(features, width), nn.SiLU(), nn.Dropout(.13),
                                    nn.Linear(width, width), nn.SiLU(), nn.Dropout(.13), nn.Linear(width, 3))

    def forward(self, features):
        return self.layers(((features - self.center) / self.scale).clamp(-7, 7)).sigmoid()


def examples(frames, max_source, group_weight=False):
    vectors, targets, pairs, sampling = [], [], [], []
    offset = 0
    for frame in frames:
        use = eligible_mid(frame.areas) & (frame.sources <= max_source)
        iou = frame.iou[use]
        drawings = np.split(iou, frame.drawing_sizes.cumsum()[:-1], axis=1)
        best = np.stack([drawing.max(axis=1, initial=0) for drawing in drawings], axis=1)
        match = best > .5
        target = np.stack([(best*match).mean(axis=1), match.mean(axis=1), best.mean(axis=1)], axis=1)
        vectors.append(frame.features[use])
        overlap = frame.containment[np.ix_(use, use)]
        if group_weight:
            areas = frame.areas[use]
            intersection = overlap * np.minimum(areas[:, None], areas[None, :])
            union = areas[:, None] + areas[None, :] - intersection
            neighbors = (intersection > .55*union).astype(np.float32)
            group = neighbors @ match
            target[:, 1] = (group > 0).mean(axis=1)
            sampling.append(1/np.sqrt(np.maximum(neighbors.sum(axis=1), 1)))
        targets.append(target)
        different = target[:, 0, None] - target[None, :, 0] > .10
        pairs.append(np.argwhere((overlap >= .45) & different) + offset)
        offset += len(target)
    data = tuple(np.concatenate(group) for group in (vectors, targets, pairs))
    if group_weight:
        weights = np.concatenate(sampling).astype(np.float32)
        data += (weights / weights.mean(),)
    return data


def train_stage(model, data, epochs, ranking, lr, deadline=float("inf"), *, runtime=None):
    runtime = runtime or ProposalTraining(next(model.parameters()).device)
    device = runtime.device
    model.to(device).train()
    x, y, pairs = (torch.from_numpy(array).to(device) for array in data[:3])
    y = y.float()
    sampling = torch.from_numpy(data[3]).to(device) if len(data) > 3 else None
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.045)
    weights = torch.tensor([1.0, .45, .7], device=device)
    sampler = runtime.sampler(len(x), torch.initial_seed() - runtime.rank)
    batch_size = runtime.batch_size(384)
    pair_count = runtime.batch_size(192) if len(pairs) and ranking else 0
    forward = runtime.wrap(model)
    steps = 0
    for epoch in range(epochs):
        if sampler is None:
            order = torch.randperm(len(x), device=device)
        else:
            sampler.set_epoch(epoch)
            order = torch.as_tensor(list(sampler), dtype=torch.long, device=device)
        for indexes in order.split(batch_size):
            if runtime.expired(deadline, steps):
                return steps
            if pair_count and (runtime.world > 1 or runtime.compile_model):
                # One forward keeps DDP buffer broadcasts out of the ranking loss graph.
                better, worse = pairs[torch.randint(len(pairs), (pair_count,), device=device)].T
                guess, high, low = forward(x[torch.cat((indexes, better, worse))]).split(
                    (len(indexes), pair_count, pair_count))
                rank_delta = high[:, 0] - low[:, 0]
            else:
                guess = forward(x[indexes])
                if pair_count:
                    better, worse = pairs[torch.randint(len(pairs), (pair_count,), device=device)].T
                    rank_delta = forward(x[better])[:, 0] - forward(x[worse])[:, 0]
            errors = (guess - y[indexes]).square() * weights
            if sampling is not None:
                errors = errors * sampling[indexes, None]
            loss = errors.mean()
            if pair_count:
                target_delta = y[better, 0] - y[worse, 0]
                loss += ranking * (rank_delta - target_delta).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            steps += 1
    return steps


@torch.inference_mode()
def score(model, x):
    return model(torch.from_numpy(x)).numpy()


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


def labels(peaks, drawings, *, include_empty=False):
    target = np.zeros((len(peaks),3),np.float32)
    used = drawings if include_empty else [drawing for drawing in drawings if drawing]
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


def drawings_for(names, coco=None):
    coco = load_coco() if coco is None else coco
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


def assign_peak(peaks, features_array, scores):
    raw = peaks[:,2]
    order = np.argsort(raw)
    ids = np.full(len(features_array),-1,int)
    center = features_array[:,80].copy()
    evidence = center>0
    bbox = (center==0)&(features_array[:,81]>0)
    center[bbox] = features_array[bbox,81]
    near = (center==0)&(features_array[:,82]>0)
    center[near] = features_array[near,82]
    keep = center>0
    values = center[keep]
    pos = np.searchsorted(raw[order],values).clip(max=len(raw)-1)
    found = np.isclose(raw[order[pos]],values,atol=1e-7,rtol=1e-6)
    ids[np.flatnonzero(keep)[found]] = order[pos[found]]
    estimates = np.zeros((len(ids),3),np.float32)
    estimates[ids>=0] = scores[ids[ids>=0]]
    estimates[bbox] *= .88
    estimates[near] *= .72
    return ids,estimates,evidence
