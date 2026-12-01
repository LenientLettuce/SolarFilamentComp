"""Configurable postprocessing around the frozen balanced-router/gate/joint ranker.

Original experiment code and checkpoints are deliberately left byte-for-byte intact.
"""
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
BETTER = HERE.parent / 'better ranker'
sys.path.insert(0, str(BETTER))
from prepare import ROOT, SOURCE, identity
import copy
import hashlib
import json
import cv2
import numpy as np
import torch
from pycocotools import mask as rle
from MOAB.filament_candidates import (Candidate, MEMBERS, MODE_FEATURES, intersections,
                                      mask_features)
from MOAB.filament_ranker import RankedFrame
from MOAB.storage import read_json
from pipeline.predict import probability_to_labels
from pipeline.inference_settings import DEFAULT_BRIDGE
from pipeline.evaluate import rle_areas, overlap_ious
from models import enhanced_features, gate_component_features
from combined_model import Priors, CombinedRanker, certainty, assemble

OUT = HERE / 'run_002'
SOURCES = (*MEMBERS, 'gate')
_mask_features = mask_features
_certainty = certainty


def descriptor(mask, area, maps, image, cache):
    key=('descriptor',mask['counts'])
    if key not in cache:
        cache[key]=_mask_features(mask,area,maps,image)
    return cache[key]


def cached_certainty(masks, probability, cache):
    result=[]
    for mask in masks:
        key=('certainty',mask['counts'])
        if key not in cache:
            cache[key]=_certainty([mask],probability)[0]
        result.append(cache[key])
    return np.asarray(result,np.float32).reshape(-1,4)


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


def cached_gate_features(masks,image,maps,probability,experts,cache):
    if not masks:
        return [],np.empty((0,89),np.float32)
    originals=[c for c in experts if c.supplement==-1]
    original_masks=[c.mask for c in originals]
    areas=rle_areas(masks)
    original_areas=rle_areas(original_masks) if originals else np.empty(0)
    inter=intersections(masks,original_masks,areas,original_areas)
    iou=inter/np.maximum(areas[:,None]+original_areas[None]-inter,1)
    sources=np.array([c.primary for c in originals])
    support=np.column_stack([iou[:,sources==s].max(axis=1,initial=0) for s in range(3)])
    candidates=[]
    for i,(mask,area) in enumerate(zip(masks,areas)):
        desc=descriptor(mask,area,maps,image,cache)
        primary=int(support[i].argmax())
        features=np.r_[desc,desc,support[i],np.eye(3)[primary],np.zeros(3),[1.,0.,0.],0.,0.].astype(np.float32)
        candidates.append(Candidate(mask,features,i,primary,-1,'original'))
    return candidates,np.column_stack((cached_enhanced(candidates,cache),cached_certainty(masks,probability,cache))).astype(np.float32)


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:20]


def inherited():
    model = CombinedRanker()
    return dict(experts={s:dict(threshold=.35, min_area=100, bridge=dict(DEFAULT_BRIDGE)) for s in MEMBERS},
                gate=dict(threshold=model.config['gate_threshold'], min_area=100, bridge=dict(DEFAULT_BRIDGE)),
                cutoff=model.config['cutoff'], edit_margin=model.config['edit_margin'],
                prior_blend=model.saved['prior_blend'])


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


def pool(image, maps, probability, config, priors, mask_cache=None):
    if mask_cache is None:
        mask_cache={}
    experts = build_experts(maps, image, config['experts'], mask_cache)
    expert_base = np.column_stack((cached_enhanced(experts,mask_cache), cached_certainty([c.mask for c in experts], probability,mask_cache)))
    key=('gate_masks',signature(config['gate']))
    if key not in mask_cache:
        mask_cache[key]=instances(probability,config['gate'])
    masks=mask_cache[key]
    gated, gate_base = cached_gate_features(masks, image, maps, probability, experts,mask_cache)
    return assemble(experts, expert_base, gated, gate_base, probability, config['gate']['threshold'], priors)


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
            cfg = self.config['gate'] if candidate.primary == 3 else self.config['experts'][MEMBERS[candidate.primary]]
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


def scores(model, candidates, features):
    trained = model.ensemble.utility(candidates, features)
    prior = np.where(np.array([c.primary == 3 for c in candidates]), features[:, 96], features[:, 95])
    return trained, prior


def frame(model, candidates, features, config):
    trained, prior = scores(model, candidates, features)
    blend = config['prior_blend']
    return ConfiguredFrame(candidates, (1-blend)*trained+blend*prior, config)


class CalibratedPredictor:
    def __init__(self, run_dir=OUT, device=None):
        from combined_inference import CombinedPredictor
        from MOAB.routing_backend import sha256
        self.run_dir = Path(run_dir)
        saved = read_json(self.run_dir/'selection.json')
        for path, expected in saved['dependencies'].items():
            if sha256(path) != expected:
                raise ValueError(f'Calibrated dependency changed: {path}')
        self.config = saved['config']
        self.original = CombinedPredictor(device)

    @torch.inference_mode()
    def predict_details(self, image):
        from MOAB.filament_candidates import predict_members
        from models import gate_map
        p = self.original
        maps = predict_members(image, p.router, p.route_cutoff, p.models, p.device, 6)
        probability = gate_map(p.gate, image, maps, p.device)
        candidates, features = pool(image, maps, probability, self.config, p.priors)
        selected = frame(p.ranker, candidates, features, self.config).select(
            self.config['cutoff'], self.config['edit_margin'])
        return [m for m, _ in selected], [SOURCES[c.primary] for _, c in selected]

    def predict(self, image):
        return self.predict_details(image)[0]
