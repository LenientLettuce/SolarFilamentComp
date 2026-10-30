"""Inference-only, additive filament gap repair. All coordinates are native pixels."""
from __future__ import annotations

import time
import cv2
import numpy as np


def candidate_pairs(labels, max_gap):
    """Exact closest boundary pixels for each nearby pair of 8-connected objects."""
    if max_gap <= 0:
        return []
    objects = []
    for ident in np.unique(labels):
        if ident == 0:
            continue
        yy, xx = np.nonzero(labels == ident)
        y0, y1, x0, x1 = yy.min(), yy.max()+1, xx.min(), xx.max()+1
        mask = (labels[y0:y1, x0:x1] == ident).astype(np.uint8)
        edge = mask & ~cv2.erode(mask, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
        points = np.argwhere(edge) + (y0, x0)
        objects.append((int(ident), (y0, y1, x0, x1), points))
    pairs = []
    for i, (a, ab, ap) in enumerate(objects):
        for b, bb, bp in objects[i+1:]:
            dy = max(0, ab[0]-(bb[1]-1), bb[0]-(ab[1]-1))
            dx = max(0, ab[2]-(bb[3]-1), bb[2]-(ab[3]-1))
            if np.hypot(dy, dx) > max_gap:
                continue
            best = (float('inf'), None, None)
            # Bounded memory, exact Euclidean distance, no extra SciPy dependency.
            for start in range(0, len(bp), 128):
                delta = bp[start:start+128, None, :] - ap[None, :, :]
                squared = np.einsum('ijk,ijk->ij', delta, delta)
                j, k = np.unravel_index(np.argmin(squared), squared.shape)
                if squared[j, k] < best[0]:
                    best = (int(squared[j, k]), ap[k], bp[start+j])
            if best[0] <= max_gap**2:
                pairs.append(dict(a=a, b=b, distance=float(np.sqrt(best[0])),
                                  p=best[1].tolist(), q=best[2].tolist()))
    return sorted(pairs, key=lambda p: (p['distance'], p['a'], p['b']))


def stride_origins(pair, shape, tile=256, shift=12, max_steps=32):
    """Walk from the first fragment's tile toward the second, one stride at a time.

    For fragments in different grid tiles, walk between their containing tiles.
    For fragments already in the same grid tile, walk from a crop centered on
    the first closest point to one centered on the second. Each moving axis
    advances by ``shift`` pixels; image-border clamping can shorten a step.
    """
    if not 0 < shift < tile or max_steps < 0 or min(shape) < tile:
        raise ValueError('Invalid stride walk geometry.')
    points = [np.asarray(pair[k]) for k in ('p','q')]
    limit = np.asarray(shape)-tile
    start, end = [np.clip((p//tile)*tile,0,limit).astype(int) for p in points]
    if np.array_equal(start,end):
        start, end = [np.clip(p-tile//2,0,limit).astype(int) for p in points]
    delta = end-start
    steps = min(max_steps,int(np.ceil(np.abs(delta).max()/shift)))
    previous = None
    for step in range(steps+1):
        movement = np.sign(delta)*np.minimum(step*shift, np.ceil(np.abs(delta)/shift)*shift)
        coord = tuple(np.clip(start+movement,0,limit).astype(int))
        if coord != previous:
            yield step, coord
            previous = coord


def prepare_proposals(image, labels, predictor, max_gap=30, tile=256, shift=12,
                      max_steps=32, bridge_threshold=.5, crop_cache=None):
    """Infer successive directed strides and stop a pair at its first model bridge.

    Failed positions add nothing. Successful positions contribute only new
    model pixels belonging to the connecting component. Unique crop inference
    is shared across pairs. The threshold is fixed while tuning gap distance.
    """
    if min(image.shape) < tile:
        raise ValueError('Image must fit a native inference tile.')
    if shift <= 0 or shift >= tile:
        raise ValueError('Require 0 < shift < tile.')
    pairs = candidate_pairs(labels, max_gap)
    proposals = []
    crops = {} if crop_cache is None else crop_cache
    requested = set()
    model_calls = 0
    start = time.perf_counter()
    connected_pairs = 0
    for pair in pairs:
        for step,(y,x) in stride_origins(pair,image.shape,tile,shift,max_steps):
            requested.add((y,x))
            if (y, x) not in crops:
                prob = np.asarray(predictor(image[y:y+tile, x:x+tile]), dtype=np.float32)
                if prob.shape != (tile, tile) or not np.isfinite(prob).all():
                    raise ValueError('Predictor must return a finite tile-sized probability map.')
                crops[y, x] = prob
                model_calls += 1
            proposal = dict(pair, origin=(y,x), step=step, probability=crops[y,x])
            proposals.append(proposal)
            _, audit = repair_gaps(labels,[proposal],max_gap,bridge_threshold)
            proposal['accepted'] = any(a['accepted'] for a in audit)
            if proposal['accepted']:
                connected_pairs += 1
                break
    return proposals, dict(candidate_pairs=len(pairs), unique_crops=len(requested), model_calls=model_calls,
                           stride_views=len(proposals), connected_pairs=connected_pairs,
                           reinference_seconds=time.perf_counter()-start)


def repair_gaps(labels, proposals, max_gap, bridge_threshold=.5):
    """Keep baseline pixels, add only model pixels that actually connect a pair.

    One frozen candidate pass; no line is painted into model input or output.
    Reject a local joining component if it touches a third original object.
    """
    if max_gap < 0 or not 0 < bridge_threshold <= 1:
        raise ValueError('Invalid gap repair settings.')
    base = labels > 0
    output = base.copy()
    audit = []
    resolved = set()
    for pair in proposals:
        identity = (pair['a'],pair['b'])
        if pair['distance'] > max_gap or identity in resolved:
            continue
        y, x = pair['origin']; prob = pair['probability']; h, w = prob.shape
        local_labels = labels[y:y+h, x:x+w]
        original = base[y:y+h, x:x+w]
        p = np.asarray(pair['p']) - (y, x); q = np.asarray(pair['q']) - (y, x)
        if not (0 <= p[0] < h and 0 <= p[1] < w and 0 <= q[0] < h and 0 <= q[1] < w):
            continue
        proposed = (prob >= bridge_threshold) & ~original
        _, joined = cv2.connectedComponents((original | proposed).astype(np.uint8), connectivity=8)
        pid, qid = joined[tuple(p)], joined[tuple(q)]
        accepted = bool(pid and pid == qid)
        if accepted:
            touched = set(np.unique(local_labels[joined == pid])) - {0}
            accepted = touched <= {pair['a'], pair['b']}
        delta = proposed & (joined == pid) if accepted else np.zeros_like(proposed)
        view = output[y:y+h, x:x+w]
        added = int((delta & ~view).sum())
        view |= delta
        if accepted:
            resolved.add(identity)
        audit.append({k: pair[k] for k in ('a', 'b', 'distance', 'p', 'q')} |
                     dict(origin=(y,x), step=pair['step'], accepted=accepted, added_pixels=added))
    return output, audit


def binary_instances(binary):
    count, labels = cv2.connectedComponents(binary.astype(np.uint8), connectivity=8)
    return [labels == i for i in range(1, count)]
