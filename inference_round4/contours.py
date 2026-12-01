"""Test local signed-distance consensus contours from frozen mask hypotheses."""

from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as coco
import torch

from inference_round2.candidates import Bank, encode_region
from inference_round2.evaluation import overlaps
from inference_round3.audit import band_counts, describe
from inference_round3.detector_study import bank_for
from inference_round3.predict import load_preset
from inference_round4.appearance import predict, pretrained
from inference_round4.data import CACHE, acceptable, development
from inference_round4.patches import atomic_npz, crop_patch, image_planes
from inference_study.study import MODEL, TRAIN_IMAGES, ground_truth, load_coco, load_gray, save
from pipeline.models import load_checkpoint


OFFSETS = (-1.5, -.75, 0., .75, 1.5)


def iou_from_containment(areas, containment):
    intersection = containment * np.minimum(areas[:,None], areas[None,:])
    return intersection / (areas[:,None]+areas[None,:]-intersection)


def contours(bank, sources, containment, keep, quality, neighbor=.44, anchor_weight=.40, smoothing=0., offsets=OFFSETS):
    """Propose smooth contours only near existing editable predictions."""
    iou = iou_from_containment(bank.areas, containment)
    proposals, owners, variants = [], [], []
    boxes = [coco.toBbox(rle).astype(int) for rle in bank.rles]
    decoded = {}
    for anchor in np.flatnonzero(keep & (bank.areas >= 550) & (bank.areas <= 3000)):
        choices = np.flatnonzero((iou[anchor] >= neighbor) & (iou[anchor] < .98))
        candidates = []
        for source in np.unique(sources[choices]):
            use = choices[sources[choices] == source]
            best = np.argmax(quality[use] + .18*iou[anchor, use])
            candidates.append(use[best])
        if len(candidates) < 2:
            continue
        indexes = [anchor, *candidates]
        shape = bank.rles[anchor]["size"]
        b = np.array([boxes[j] for j in indexes])
        x0, y0 = np.maximum(b[:,:2].min(axis=0)-8, 0)
        x1, y1 = np.minimum((b[:,:2]+b[:,2:]).max(axis=0)+8, shape[::-1])
        region = np.s_[y0:y1,x0:x1]
        masks = []
        distances = []
        for index in indexes:
            if index not in decoded:
                decoded[index] = coco.decode(bank.rles[index])
            mask = decoded[index][region]
            masks.append(mask)
            inside = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
            outside = cv2.distanceTransform(1-mask, cv2.DIST_L2, 3)
            distances.append(np.clip(inside-outside,-8,8))
        weight = .05 + quality[candidates].clip(min=0)
        average = anchor_weight*distances[0] + (1-anchor_weight)*np.average(distances[1:], axis=0, weights=weight)
        if smoothing:
            average = cv2.GaussianBlur(average, (0,0), smoothing)
        for variant, threshold in enumerate(offsets):
            raw = (average > threshold).astype(np.uint8)
            n, labels = cv2.connectedComponents(raw)
            if n <= 1:
                continue
            overlap = np.bincount(labels[masks[0] > 0], minlength=n)[1:]
            mask = labels == (overlap.argmax()+1)
            if not 500 <= mask.sum() <= 3000:
                continue
            if (mask & (masks[0] > 0)).sum() < .55*(mask | (masks[0] > 0)).sum():
                continue
            rle = encode_region(mask, x0, y0, shape)
            if rle["counts"] == bank.rles[anchor]["counts"]:
                continue
            proposals.append(rle)
            owners.append(anchor)
            variants.append(variant)
    return proposals, np.asarray(owners, int), np.asarray(variants, int)


def check_conflicts(bank, proposals, owners, keep):
    if not proposals:
        return np.empty(0,bool)
    selected = np.flatnonzero(keep)
    pred_areas = np.array([int(coco.area(rle)) for rle in proposals])
    overlap = np.asarray(coco.iou(proposals, [bank.rles[i] for i in selected], [0]*len(selected)))
    intersection = overlap * (pred_areas[:,None]+bank.areas[selected])/(1+overlap)
    containment = intersection / np.minimum(pred_areas[:,None],bank.areas[selected])
    return ~((containment >= .42) & (owners[:,None] != selected)).any(axis=1)


def prepare(frame, current, quality, segmentation, detector, appearance, device, truth):
    bank_info = bank_for(frame.name, segmentation, detector, device, "tune", "wide")
    bank = bank_info.bank
    np.testing.assert_array_equal(bank.areas, frame.areas)
    candidates, owners, variants = contours(bank, bank_info.sources, bank_info.containment, current, quality)
    valid = check_conflicts(bank, candidates, owners, current)
    candidates = [rle for rle,use in zip(candidates,valid,strict=True) if use]
    owners, variants = owners[valid], variants[valid]
    if not candidates:
        return dict(owners=owners, variants=variants, areas=np.empty(0,int),
                    iou=np.zeros((0,len(frame.truth_areas))), gain=np.empty(0))
    planes = image_planes(load_gray(TRAIN_IMAGES / frame.name))
    selected = [bank.rles[i] for i in owners]
    patches, dims = zip(*(crop_patch(planes,rle) for rle in selected+candidates))
    q = predict(appearance, np.stack(patches), np.asarray(dims,np.float32))[:,0]
    areas = np.array([int(coco.area(rle)) for rle in candidates])
    iou, sizes, actual = overlaps(Bank(candidates,areas,None,None,None,None),truth[frame.name])
    np.testing.assert_array_equal(sizes,frame.drawing_sizes)
    np.testing.assert_array_equal(actual,frame.truth_areas)
    return dict(owners=owners,variants=variants,areas=areas,iou=iou,gain=q[len(owners):]-q[:len(owners)])


def replace(frame, current, arrays, rule):
    owners, variants, gain = (arrays[key] for key in ("owners","variants","gain"))
    modified = current.copy()
    append = []
    for anchor in np.unique(owners):
        if not current[anchor]:
            continue
        possible = np.flatnonzero(owners == anchor)
        if rule["variant"] is not None:
            possible = possible[variants[possible] == rule["variant"]]
        if len(possible):
            winner = possible[gain[possible].argmax()]
            if gain[winner] >= rule["minimum"]:
                modified[anchor] = False
                append.append(winner)
    return band_counts(np.r_[frame.iou[modified],arrays["iou"][append]],
                       np.r_[frame.areas[modified],arrays["areas"][append]],
                       frame.truth_areas,frame.drawing_sizes)


def main():
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    frames,q,_,previous = development()
    segmentation,_ = load_checkpoint(MODEL,device)
    _,_,_,models = load_preset(device)
    appearance = pretrained(device)
    truth = ground_truth(load_coco(),[f.name for f in frames])
    arrays = []
    for i,(f,p,k) in enumerate(zip(frames,q,previous,strict=True),1):
        path = CACHE / "consensus_tune" / (Path(f.name).stem+".npz")
        if path.exists():
            with np.load(path) as cached:
                arr = {key:cached[key] for key in cached.files}
        else:
            arr = prepare(f,k,p[:,0],segmentation,models["proposal"],appearance,device,truth)
            atomic_npz(path,**arr)
        arrays.append(arr)
        if i%10 == 0 or i==len(frames):
            print(f"contour candidates {i}/{len(frames)}",flush=True)
    baseline = describe(sum(band_counts(f.iou[k],f.areas[k],f.truth_areas,f.drawing_sizes)
                            for f,k in zip(frames,previous)))
    rules = [dict(variant=variant,minimum=minimum) for variant in (None,*range(len(OFFSETS)))
             for minimum in (-.05,-.01,.015,.045,.08)]
    rows = []
    for rule in rules:
        result = sum(replace(f,k,a,rule) for f,k,a in zip(frames,previous,arrays))
        rows.append(dict(rule=rule,**describe(result)))
    rows.sort(key=lambda row:row["overall"]["pq"],reverse=True)
    save(CACHE/"consensus_development.json",dict(reference=baseline,rows=rows))
    for desc,row in (("best",rows[0]),("qualifying",next((r for r in rows if acceptable(r,baseline)),None))):
        print(desc,None if row is None else (row["rule"],row["overall"],row["500_3000"]),flush=True)


if __name__ == "__main__":
    main()

