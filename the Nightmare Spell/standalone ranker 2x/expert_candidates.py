"""Build and select candidates from the three frozen segmentation experts."""

import hashlib
import json

import cv2
import numpy as np
from pycocotools import mask as rle

from MOAB.filament_candidates import Candidate, MEMBERS, MODE_FEATURES, intersections, mask_features
from MOAB.filament_ranker import RankedFrame
from pipeline.evaluate import overlap_ious, rle_areas
from pipeline.predict import probability_to_labels


def descriptor(mask, area, maps, image, cache):
    key=('descriptor',mask['counts'])
    if key not in cache:
        cache[key]=mask_features(mask,area,maps,image)
    return cache[key]


def cached_enhanced(candidates, cache):
    """Identical 85 features; cache only geometry, never cross-source support."""
    if not candidates:
        return np.empty((0,85),np.float32)
    originals=[c for c in candidates if c.supplement==-1]
    masks,anchors=[c.mask for c in candidates],[c.mask for c in originals]
    areas,anchor_areas=rle_areas(masks),rle_areas(anchors)
    inter=intersections(masks,anchors,areas,anchor_areas)
    iou=inter/np.maximum(areas[:,None]+anchor_areas[None]-inter,1)
    containment=inter/np.maximum(areas[:,None],1)
    sources=np.array([c.primary for c in originals])
    rows=[]
    for i,c in enumerate(candidates):
        key=('geometry',c.mask['counts'])
        if key not in cache:
            x,y,w,h=rle.toBbox(c.mask).astype(int)
            binary=rle.decode(c.mask)[y:y+h,x:x+w].copy()
            contours,_=cv2.findContours(binary,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            perimeter=sum(cv2.arcLength(v,True) for v in contours)
            hull_area=sum(cv2.contourArea(cv2.convexHull(v)) for v in contours)
            moments=cv2.moments(binary);area=max(moments['m00'],1)
            covariance=np.array([[moments['mu20'],moments['mu11']],[moments['mu11'],moments['mu02']]])/area
            eigen=np.linalg.eigvalsh(covariance).clip(.01)
            cache[key]=[np.log(max(w,h)/max(min(w,h),1)),areas[i]/max(w*h,1),
                        perimeter/np.sqrt(areas[i]),areas[i]/max(hull_area,areas[i]),
                        np.log(eigen[1]/eigen[0]),4*np.pi*areas[i]/max(perimeter**2,1),
                        np.log1p(len(contours)),x/2048,y/2048,(x+w)/2048,(y+h)/2048]
        support=[]
        for source in range(3):
            selected=sources==source;values=iou[i,selected]
            support += [values.max(initial=0),containment[i,selected].max(initial=0),
                        float((values>.25).sum()),float((values>.5).sum())]
        rows.append(np.r_[c.features,cache[key],support,c.features[16:32]-c.features[:16]])
    return np.nan_to_num(np.array(rows,np.float32))


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:20]


def instances(probability, config):
    labels, areas = probability_to_labels(probability, config['threshold'], config['min_area'],
                                          bridge=config['bridge'])
    return [rle.encode(np.asfortranarray(labels == i, dtype=np.uint8)) for i in range(1, len(areas)+1)]


def build_experts(maps, image, configs, mask_cache=None):
    """Original 46 features/edit rules with source-specific mask and area settings."""
    masks, sources = [], []
    if mask_cache is None:
        mask_cache={}
    for index, probability in enumerate(maps):
        config = configs[MEMBERS[index]]
        key = (index, signature(config))
        if mask_cache is not None and key in mask_cache:
            predicted = mask_cache[key]
        else:
            predicted = instances(probability, config)
            if mask_cache is not None:
                mask_cache[key] = predicted
        masks.extend(predicted)
        sources.extend([index]*len(predicted))
    if not masks:
        return []
    sources = np.asarray(sources)
    areas = rle_areas(masks)
    inter = intersections(masks, masks, areas, areas)
    overlaps = overlap_ious(inter, areas, areas)
    overlaps[sources[:, None] == sources[None, :]] = 0
    support = np.column_stack([overlaps[:, sources == i].max(axis=1, initial=0) for i in range(3)])
    descriptors = [descriptor(m, a, maps, image, mask_cache) for m, a in zip(masks, areas, strict=True)]
    hot = np.eye(3, dtype=np.float32)
    result = []
    def candidate(anchor, peer, mode, mask, descriptor, change, overlap):
        primary = int(sources[anchor])
        supplement = int(sources[peer]) if peer is not None else -1
        features = np.r_[descriptors[anchor], descriptor, support[anchor], hot[primary],
                         hot[supplement] if peer is not None else np.zeros(3), MODE_FEATURES[mode], change, overlap]
        return Candidate(mask, features.astype(np.float32), anchor, primary, supplement, mode)
    for i, original in enumerate(masks):
        result.append(candidate(i, None, 'original', original, descriptors[i], 0, 0))
        minimum = configs[MEMBERS[int(sources[i])]]['min_area']
        for source in range(3):
            matches = np.flatnonzero((sources == source) & (overlaps[i] >= .25))
            if not len(matches):
                continue
            peer = int(matches[overlaps[i, matches].argmax()])
            overlap = inter[i, peer]
            extension, trim = areas[peer]-overlap, areas[i]-overlap
            operations = []
            if .03*areas[i] <= extension <= .60*areas[i]:
                operations.append(('extend', False))
            if overlap >= minimum and .03*areas[i] <= trim <= .35*areas[i]:
                operations.append(('trim', True))
            for mode, intersect in operations:
                mask = rle.merge([original, masks[peer]], intersect=intersect)
                area = int(rle.area(mask))
                result.append(candidate(i, peer, mode, mask, descriptor(mask, area, maps, image, mask_cache),
                                        np.log(area/areas[i]), overlaps[i, peer]))
    return result


class ConfiguredFrame(RankedFrame):
    def __init__(self, candidates, utility, config):
        super().__init__(candidates, utility)
        self.config = config

    def select(self, cutoff, edit_margin):
        best = self.original.copy()
        if edit_margin is not None:
            for index, candidate in enumerate(self.candidates):
                if candidate.supplement == -1:
                    continue
                anchor = candidate.anchor
                if (self.utility[index]-self.utility[self.original[anchor]] >= edit_margin
                        and self.utility[index] > self.utility[best[anchor]]):
                    best[anchor] = index
        chosen = []
        for index in sorted(best.values(), key=self.utility.__getitem__, reverse=True):
            if self.utility[index] < cutoff:
                break
            if chosen and self.duplicates[index, chosen].any():
                continue
            chosen.append(index)
        selected = []
        claimed = None
        deconflict = bool(chosen and np.triu(self.overlap[np.ix_(chosen, chosen)], k=1).any())
        if deconflict:
            claimed = np.zeros(self.masks[0]['size'], dtype=bool, order='F')
        for index in chosen:
            candidate, mask = self.candidates[index], self.masks[index]
            cfg = self.config['experts'][MEMBERS[candidate.primary]]
            if deconflict:
                binary = rle.decode(mask).astype(bool) & ~claimed
                area = int(binary.sum())
            else:
                area = int(rle.area(mask))
            if area >= cfg['min_area']:
                if deconflict:
                    claimed |= binary
                    mask = rle.encode(np.asfortranarray(binary, dtype=np.uint8))
                selected.append((mask, candidate))
        return selected
