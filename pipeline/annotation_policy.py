"""Training-only split/merge and low-agreement one-to-one annotation policy."""
from collections import defaultdict, Counter
from itertools import combinations
import copy
import hashlib
import json
import csv
import os
from pathlib import Path
import tempfile
import cv2
import numpy as np
from pycocotools import mask as mu

VERSION = 'ratio2-one-to-one-3px-v2'


def foreground_agreement_3px(a, b):
    """Symmetric foreground support within 3 native Euclidean pixels (EDA metric)."""
    # Crop decoded masks to avoid full-frame distance transforms per filament.
    boxes = np.asarray(mu.toBbox([a, b]))
    x0, y0 = np.floor(boxes[:, :2].min(axis=0)).astype(int)
    x1, y1 = np.ceil((boxes[:, :2] + boxes[:, 2:]).max(axis=0)).astype(int)
    masks = [mu.decode(r)[y0:y1, x0:x1].astype(bool) for r in (a, b)]
    supported = 0
    for source, target in (masks, masks[::-1]):
        distance = cv2.distanceTransform((~target).astype(np.uint8), cv2.DIST_L2,
                                         cv2.DIST_MASK_PRECISE)
        supported += int((distance[source] <= 3.000001).sum())
    total = sum(int(m.sum()) for m in masks)
    return supported / total if total else 1.


def _resolve_one_to_one(aa, rr, dids, areas, members, filename):
    """Resolve original low-agreement pairs; preserve unaffected third drawings."""
    if len(members) < 2 or len({dids[i] for i in members}) != len(members):
        return set(), [], []  # unmatched or any split/merge ambiguity
    replacements, scores = {}, []
    for i, j in combinations(members, 2):
        if not int(mu.area(mu.merge([rr[i], rr[j]], intersect=True))):
            continue
        score = foreground_agreement_3px(rr[i], rr[j])
        scores.append(score)
        if score >= .5 or areas[i] == areas[j]:
            continue  # Strictly below 50%; equal areas have no smaller annotation.
        smaller, larger = sorted((i, j), key=lambda k: areas[k])
        previous = replacements.get(larger)
        if previous is None or (areas[smaller], str(aa[smaller]['id'])) < (areas[previous], str(aa[previous]['id'])):
            replacements[larger] = smaller
    if not replacements:
        return set(), [], []
    group = hashlib.sha256('|'.join(sorted(str(aa[i]['id']) for i in members)).encode()).hexdigest()[:16]
    remove, additions, changed_pixels = set(), [], 0
    for larger, smaller in sorted(replacements.items()):
        while smaller in replacements:
            smaller = replacements[smaller]  # Strictly decreasing area prevents cycles.
        item = copy.deepcopy(aa[smaller])
        item['policy_origin_id'] = str(item['id'])
        item['id'] = 'policy1to1-' + hashlib.sha256(
            f'{VERSION}|{group}|{dids[larger]}|{item["id"]}'.encode()).hexdigest()[:32]
        item['image_id'] = aa[larger]['image_id']
        additions.append(item)
        remove.add(str(aa[larger]['id']))
        inter = int(mu.area(mu.merge([rr[larger], rr[smaller]], intersect=True)))
        changed_pixels += int(areas[larger] + areas[smaller] - 2 * inter)
    return remove, additions, [dict(file=filename, group=group,
        decision='one_to_one_smaller', drawings=len(members), original_annotations=len(members),
        original_ids=json.dumps(sorted(str(aa[i]['id']) for i in members)),
        min_foreground_3px=min(scores), changed_drawings=len(replacements),
        changed_pixels=changed_pixels)]


def _atomic_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(text)
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def prepare_training_annotations(annotation_path, train_files, cache_dir, policy='ratio2'):
    """Return an immutable, content-addressed annotation file for cache building.

    The cache sees changed training targets plus original validation targets.
    Original annotation files are never overwritten. Scope/version affect the
    derived JSON and cache hash even when no groups require replacement.
    """
    if policy not in ('none', 'ratio2'):
        raise ValueError('annotation policy must be none or ratio2')
    annotation_path = Path(annotation_path)
    source_bytes = annotation_path.read_bytes()
    original_sha = hashlib.sha256(source_bytes).hexdigest()
    train_files = sorted(set(train_files))
    scope_sha = hashlib.sha256(json.dumps(train_files).encode()).hexdigest()
    summary = dict(policy=policy, version=VERSION if policy == 'ratio2' else None,
                   original_annotation_sha256=original_sha, training_files_sha256=scope_sha,
                   training_files=len(train_files))
    if policy == 'none':
        return annotation_path, summary
    key = hashlib.sha256(json.dumps(summary, sort_keys=True).encode()).hexdigest()[:24]
    directory = Path(cache_dir)/'annotation_policy'/key
    prepared = directory/'annotations.json'
    manifest_path = directory/'manifest.json'
    audit_path = directory/'audit.csv'
    if manifest_path.exists() and prepared.exists() and audit_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if (all(manifest.get(k) == v for k, v in summary.items())
                and manifest.get('annotation_sha256') == hashlib.sha256(prepared.read_bytes()).hexdigest()
                and manifest.get('audit_sha256') == hashlib.sha256(audit_path.read_bytes()).hexdigest()):
            return prepared, manifest
        raise ValueError(f'Prepared annotation policy artifacts were changed: {directory}')
    coco = json.loads(source_bytes)
    known_files = {d['file_name'] for d in coco['images']}
    if not set(train_files) <= known_files:
        raise ValueError('Training scope contains unknown annotation filenames')
    transformed, audit = apply_policy(coco, train_files)
    transformed['annotation_policy']['training_files_sha256'] = scope_sha
    text = json.dumps(transformed, separators=(',', ':'), sort_keys=True)
    _atomic_text(prepared, text)
    import io
    buffer = io.StringIO(newline='')
    columns = sorted(set().union(*(row.keys() for row in audit))) if audit else [
        'file','group','decision','changed_drawings','changed_pixels']
    writer = csv.DictWriter(buffer, fieldnames=columns)
    writer.writeheader(); writer.writerows(audit)
    _atomic_text(audit_path, buffer.getvalue())
    summary.update(annotation_path=str(prepared.resolve()), audit_path=str(audit_path.resolve()),
        annotation_sha256=hashlib.sha256(prepared.read_bytes()).hexdigest(),
        audit_sha256=hashlib.sha256(audit_path.read_bytes()).hexdigest(),
        decisions=dict(Counter(row['decision'] for row in audit)),
        changed_pixel_events=sum(row['changed_pixels'] for row in audit),
        candidate_groups=len(audit))
    _atomic_text(manifest_path, json.dumps(summary, indent=2, sort_keys=True))
    return prepared, summary


def rle(annotation, height, width):
    segmentation = annotation['segmentation']
    if isinstance(segmentation, list):
        return mu.merge(mu.frPyObjects(segmentation, height, width))
    if isinstance(segmentation['counts'], list):
        return mu.frPyObjects(segmentation, height, width)
    result = dict(segmentation)
    if isinstance(result['counts'], str):
        result['counts'] = result['counts'].encode('ascii')
    return result


def apply_policy(coco, train_files, ratio_threshold=2., relation_fraction=.25, min_intersection=20):
    """Choose single below 2x, fragment set at/above 2x, only on train files.

    Build cross-drawing overlap components for a whole file, so no annotation is
    resolved twice. Three-rater components must agree on single-vs-fragments for
    every single/multiple pair. Otherwise leave the component untouched. If the
    agreed family has multiple candidate drawings, select the original mask set
    with highest mean union IoU to all participant drawings, then drawing ID.
    Replace the component in *each participating drawing* by the winning set.
    Keep per-drawing sample multiplicity; no union/bridge painting across raters.

    Additionally, isolated one-to-one overlap components use the original EDA
    3px foreground metric. Below 50%, replace only the larger mask by the smaller
    original mask in that drawing. A separate any-positive-overlap graph guards
    against splits/merges, including tiny fragments. Three-drawing decisions use
    original masks and resolve replacement chains toward decreasing area.
    """
    if ratio_threshold <= 0 or not 0 < relation_fraction <= 1 or min_intersection < 1:
        raise ValueError('Invalid policy thresholds')
    train_files = set(train_files)
    images = {str(d['id']): d for d in coco['images']}
    by_file = defaultdict(list)
    for annotation in coco['annotations']:
        if images[str(annotation['image_id'])]['file_name'] in train_files:
            by_file[images[str(annotation['image_id'])]['file_name']].append(annotation)
    remove, additions, audit = set(), [], []
    for filename, aa in sorted(by_file.items()):
        dids = [str(a['image_id']) for a in aa]
        if len(set(dids)) < 2:
            continue
        rr = [rle(a, images[did]['height'], images[did]['width']) for a, did in zip(aa, dids)]
        areas = np.asarray(mu.area(rr), dtype=float)
        parent = list(range(len(aa)))
        overlap_parent = list(range(len(aa)))
        def overlap_find(k):
            while overlap_parent[k] != k:
                overlap_parent[k] = overlap_parent[overlap_parent[k]]
                k = overlap_parent[k]
            return k
        def find(k):
            while parent[k] != k:
                parent[k] = parent[parent[k]]
                k = parent[k]
            return k
        for da, db in combinations(sorted(set(dids)), 2):
            ia = [i for i, did in enumerate(dids) if did == da]
            ib = [i for i, did in enumerate(dids) if did == db]
            iou = np.asarray(mu.iou([rr[i] for i in ia], [rr[i] for i in ib], [0]*len(ib)))
            inter = np.rint(iou*(areas[ia, None] + areas[ib][None, :])/(1+iou))
            for a, b in zip(*np.nonzero(inter >= 1)):
                overlap_parent[overlap_find(ia[a])] = overlap_find(ib[b])
            related = (inter >= min_intersection) & (inter >= relation_fraction*np.minimum(areas[ia, None], areas[ib][None, :]))
            for a, b in zip(*np.nonzero(related)):
                root_a, root_b = find(ia[a]), find(ib[b])
                parent[root_a] = root_b
        overlap_components = defaultdict(list)
        for i in range(len(aa)):
            overlap_components[overlap_find(i)].append(i)
        for members in overlap_components.values():
            removed, added, events = _resolve_one_to_one(aa, rr, dids, areas, members, filename)
            remove.update(removed)
            additions.extend(added)
            audit.extend(events)
        components = defaultdict(list)
        for i in range(len(aa)):
            components[find(i)].append(i)
        for members in components.values():
            parts = defaultdict(list)
            for i in members:
                parts[dids[i]].append(i)
            singles = sorted(d for d, ids in parts.items() if len(ids) == 1)
            fragments = sorted(d for d, ids in parts.items() if len(ids) > 1)
            if not singles or not fragments:
                continue  # One-to-one handled above; unmatched/many-to-many unchanged.
            unions = {d: mu.merge([rr[i] for i in ids]) for d, ids in parts.items()}
            union_areas = {d: int(mu.area(u)) for d, u in unions.items()}
            ratios = [union_areas[a]/union_areas[b] for a in singles for b in fragments]
            decisions = {'single' if ratio < ratio_threshold else 'fragments' for ratio in ratios}
            group = hashlib.sha256('|'.join(sorted(str(aa[i]['id']) for i in members)).encode()).hexdigest()[:16]
            row = dict(file=filename, group=group, drawings=len(parts),
                       original_annotations=len(members), min_ratio=min(ratios), max_ratio=max(ratios),
                       original_ids=json.dumps(sorted(str(aa[i]['id']) for i in members)))
            if len(decisions) > 1:
                audit.append({**row, 'decision': 'conflict_unchanged', 'changed_drawings': 0, 'changed_pixels': 0})
                continue
            decision = next(iter(decisions))
            family = singles if decision == 'single' else fragments
            participant_ids = sorted(parts)
            scores = {d: float(np.asarray(mu.iou([unions[d]], [unions[p] for p in participant_ids], [0]*len(parts))).mean())
                      for d in family}
            winner = min(family, key=lambda d: (-scores[d], d))
            chosen = parts[winner]
            chosen_ids = sorted(str(aa[i]['id']) for i in chosen)
            changed_drawings = changed_pixels = 0
            for did, ids in sorted(parts.items()):
                inter = int(mu.area(mu.merge([unions[did], unions[winner]], intersect=True)))
                change = union_areas[did] + union_areas[winner] - 2*inter
                changed_pixels += change
                changed_drawings += int(change > 0)
                remove.update(str(aa[i]['id']) for i in ids)
                for index in chosen:
                    item = copy.deepcopy(aa[index])
                    if str(item['image_id']) != did:
                        identity = f'{VERSION}|{group}|{did}|{item["id"]}'
                        item['policy_origin_id'] = str(item['id'])
                        item['id'] = 'policy2x-' + hashlib.sha256(identity.encode()).hexdigest()[:32]
                        item['image_id'] = did
                    additions.append(item)
            audit.append({**row, 'decision': decision, 'winner_drawing': winner,
                          'winning_ids': json.dumps(chosen_ids), 'winning_instances': len(chosen),
                          'changed_drawings': changed_drawings, 'changed_pixels': changed_pixels})
    result = copy.deepcopy(coco)
    result['annotations'] = [a for a in result['annotations'] if str(a['id']) not in remove] + additions
    ids = [str(a['id']) for a in result['annotations']]
    assert len(ids) == len(set(ids)), 'Policy generated duplicate annotation IDs'
    # Exact untouched-reference invariant, independent of list ordering.
    outside = lambda source: {str(a['id']): a for a in source['annotations']
                              if images[str(a['image_id'])]['file_name'] not in train_files}
    assert outside(result) == outside(coco), 'Policy modified a non-training annotation'
    assert result['images'] == coco['images']
    result['annotation_policy'] = dict(version=VERSION, ratio_threshold=ratio_threshold,
        relation_fraction=relation_fraction, min_intersection=min_intersection,
        one_to_one_min_shared_pixels=1, one_to_one_tolerance_px=3,
        one_to_one_agreement_threshold=.5, one_to_one_equal_area='unchanged',
        scope='selected_training_files_only', replacement='canonical_masks_in_each_participating_drawing')
    return result, audit
