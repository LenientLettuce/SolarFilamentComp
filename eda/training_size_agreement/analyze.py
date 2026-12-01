"""Original training-label sizes and conservative 1:1 inter-drawing agreement.

Run from the repository: .venv/Scripts/python.exe eda/training_size_agreement/analyze.py
No training targets, caches, or splits are modified.
"""
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import hashlib
import json

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from pycocotools import mask as mu

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
SOURCE = ROOT / 'MAGFiLO_1.0_Kaggle_2026/train/MAGFiLO_1.0_Annotations_kaggle2026_train.json'
EDGES = [0, 25, 100, 500, 2000, 10000, np.inf]
LABELS = ['1–24', '25–99', '100–499', '500–1,999', '2,000–9,999', '10,000+']
cv2.setNumThreads(1)


def components(edges):
    na, nb = edges.shape
    seen = set()
    for start in range(na + nb):
        if start in seen:
            continue
        todo, left, right = [start], [], []
        seen.add(start)
        while todo:
            k = todo.pop()
            if k < na:
                left.append(k)
                neighbors = na + np.flatnonzero(edges[k])
            else:
                right.append(k - na)
                neighbors = np.flatnonzero(edges[:, k - na])
            for j in neighbors:
                j = int(j)
                if j not in seen:
                    todo.append(j)
                    seen.add(j)
        yield left, right


def near(source, target):
    distance = cv2.distanceTransform((~target).astype(np.uint8), cv2.DIST_L2,
                                     cv2.DIST_MASK_PRECISE)
    return int((distance[source] <= 3.000001).sum())


def metrics(a, b):
    sa, sb = int(a.sum()), int(b.sum())
    ab, ba = near(a, b), near(b, a)
    kernel = np.ones((3, 3), np.uint8)
    ea = a & ~cv2.erode(a.astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT,
                       borderValue=0).astype(bool)
    eb = b & ~cv2.erode(b.astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT,
                       borderValue=0).astype(bool)
    pa, pb = near(ea, eb) / ea.sum(), near(eb, ea) / eb.sum()
    inter = int((a & b).sum())
    return dict(area_a=sa, area_b=sb, mean_area=(sa + sb) / 2,
                supported_a=ab, supported_b=ba, coverage_a_3px=ab / sa,
                coverage_b_3px=ba / sb, foreground_3px=(ab + ba) / (sa + sb),
                boundary_f1_3px=2 * pa * pb / (pa + pb) if pa + pb else 0.,
                exact_dice=2 * inter / (sa + sb), exact_iou=inter / (sa + sb - inter))


def pair_masks(ra, rb):
    a, b = mu.decode(ra).astype(bool), mu.decode(rb).astype(bool)
    y, x = np.nonzero(a | b)
    sl = np.s_[max(0, y.min()-5):min(a.shape[0], y.max()+6),
               max(0, x.min()-5):min(a.shape[1], x.max()+6)]
    return a[sl], b[sl], sl


def main():
    coco = json.loads(SOURCE.read_bytes())
    split = json.loads((ROOT / 'splits/split_by_file.json').read_text())
    fit = set(split['train'])
    by_file, by_drawing, rr, instances = defaultdict(list), defaultdict(list), {}, []
    for d in coco['images']:
        by_file[d['file_name']].append(d)
    image_lookup = {str(d['id']): d for d in coco['images']}
    for ann in coco['annotations']:
        d = image_lookup[str(ann['image_id'])]
        seg = ann['segmentation']
        if isinstance(seg, list):
            r = mu.merge(mu.frPyObjects(seg, d['height'], d['width']))
        elif isinstance(seg['counts'], list):
            r = mu.frPyObjects(seg, d['height'], d['width'])
        else:
            r = dict(seg)
            if isinstance(r['counts'], str):
                r['counts'] = r['counts'].encode('ascii')
        area = int(mu.area(r))
        assert area > 0
        rr[ann['id']] = r
        by_drawing[str(ann['image_id'])].append(ann)
        instances.append(dict(annotation_id=ann['id'], drawing_id=ann['image_id'],
                              file_name=d['file_name'], area=area,
                              split='train' if d['file_name'] in fit else 'val'))
    inst = pd.DataFrame(instances)
    inst['size_bin'] = pd.cut(inst.area, EDGES, labels=LABELS, right=False)
    inst.to_csv(OUT / 'instance_sizes.csv', index=False)
    pairs, audit, sensitivity = [], [], []
    for filename, drawings in sorted(by_file.items()):
        for da, db in combinations(drawings, 2):
            aa, bb = by_drawing[str(da['id'])], by_drawing[str(db['id'])]
            ra, rb = [rr[a['id']] for a in aa], [rr[a['id']] for a in bb]
            sa, sb = np.array(mu.area(ra)), np.array(mu.area(rb))
            iou = np.asarray(mu.iou(ra, rb, [0] * len(rb))) if ra and rb else np.zeros((len(ra), len(rb)))
            intersection = np.rint(iou * (sa[:, None] + sb[None, :]) / (1 + iou))
            relations = {'any_overlap': intersection >= 1,
                         '25pct_min20': (intersection >= 20) & (intersection >= .25 * np.minimum(sa[:, None], sb[None, :]))}
            for rule, edges in relations.items():
                assigned_a, assigned_b = [], []
                for la, lb in components(edges):
                    assigned_a.extend(la)
                    assigned_b.extend(lb)
                    kind = ('unmatched' if not la or not lb else 'one_to_one' if len(la) == len(lb) == 1
                            else 'many_to_many' if len(la) > 1 and len(lb) > 1 else 'split_merge')
                    sensitivity.append(dict(rule=rule, type=kind))
                    if rule != 'any_overlap':
                        continue
                    audit.append(dict(file_name=filename, drawing_a=da['id'], drawing_b=db['id'],
                                      type=kind, n_a=len(la), n_b=len(lb),
                                      annotation_ids_a=json.dumps([aa[i]['id'] for i in la]),
                                      annotation_ids_b=json.dumps([bb[j]['id'] for j in lb])))
                    if kind != 'one_to_one':
                        continue
                    a, b, _ = pair_masks(ra[la[0]], rb[lb[0]])
                    pairs.append(dict(file_name=filename, drawing_a=da['id'], drawing_b=db['id'],
                                      annotation_a=aa[la[0]]['id'], annotation_b=bb[lb[0]]['id'],
                                      split='train' if filename in fit else 'val', **metrics(a, b)))
                assert sorted(assigned_a) == list(range(len(aa)))
                assert sorted(assigned_b) == list(range(len(bb)))
    p = pd.DataFrame(pairs)
    assert p.foreground_3px.between(0, 1).all()
    assert p.boundary_f1_3px.between(0, 1).all()
    assert (p.foreground_3px + 1e-9 >= p.exact_dice).all()
    p['size_bin'] = pd.cut(p.mean_area, EDGES, labels=LABELS, right=False)
    p.to_csv(OUT / 'one_to_one_agreement.csv', index=False)
    aud = pd.DataFrame(audit)
    aud.to_csv(OUT / 'all_correspondence_groups.csv', index=False)
    pd.DataFrame(sensitivity).value_counts().rename('groups').to_csv(OUT / 'matching_sensitivity.csv')
    sizes = inst.groupby('size_bin', observed=False).agg(instances=('area', 'size'))
    sizes['percent'] = sizes.instances / len(inst) * 100
    sizes.to_csv(OUT / 'size_distribution.csv')
    grouped = p.groupby('size_bin', observed=False).agg(
        pairs=('foreground_3px', 'size'), mean_foreground_3px=('foreground_3px', 'mean'),
        median_foreground_3px=('foreground_3px', 'median'),
        mean_boundary_f1_3px=('boundary_f1_3px', 'mean'), mean_exact_dice=('exact_dice', 'mean'))
    grouped.to_csv(OUT / 'agreement_by_size.csv')
    summary = dict(source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                   source_images=len(by_file), drawings=len(coco['images']), annotations=len(inst),
                   drawing_multiplicity=dict(Counter(map(len, by_file.values()))),
                   size_quantiles=inst.area.quantile([0, .1, .25, .5, .75, .9, .99, 1]).to_dict(),
                   compared_images=int(aud.file_name.nunique()),
                   drawing_pairs=int(aud[['drawing_a', 'drawing_b']].drop_duplicates().shape[0]),
                   group_counts=aud.type.value_counts().to_dict(),
                   matched_images=int(p.file_name.nunique()),
                   agreement={},
                   definitions=dict(size='COCO-rasterized foreground area in native-resolution pixels',
                                    matching='Bipartite graph edges for >=1 shared pixel; retain components with exactly one mask on each side',
                                    foreground_3px='(A pixels within Euclidean distance <=3 of B + B pixels within <=3 of A) / (area A + area B)',
                                    boundary_f1_3px='Harmonic mean of directional boundary coverage within Euclidean distance <=3; inner 8-neighbor boundary',
                                    size_for_pair='Arithmetic mean of the two mask areas'))
    for scope, frame in [('all_training_source', p), ('fit_split', p[p.split == 'train']), ('validation_split', p[p.split == 'val'])]:
        summary['agreement'][scope] = dict(pairs=len(frame),
            mean_foreground_3px=float(frame.foreground_3px.mean()),
            median_foreground_3px=float(frame.foreground_3px.median()),
            mean_boundary_f1_3px=float(frame.boundary_f1_3px.mean()),
            mean_exact_dice=float(frame.exact_dice.mean()),
            pooled_foreground_3px=float((frame.supported_a.sum()+frame.supported_b.sum())/(frame.area_a.sum()+frame.area_b.sum())))
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2))
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2), facecolor='#f8fafc')
    for ax in axes:
        ax.set_facecolor('#f8fafc')
        ax.grid(axis='y', alpha=.2)
        ax.set_axisbelow(True)
    x = np.arange(len(LABELS))
    bars = axes[0].bar(x, sizes.instances, color='#247b9f', width=.72)
    for bar, count, pct in zip(bars, sizes.instances, sizes.percent):
        axes[0].text(bar.get_x()+bar.get_width()/2, count+35, f'{count:,}\n{pct:.1f}%', ha='center', fontsize=10)
    axes[0].set(xticks=x, xticklabels=LABELS, xlabel='Individual annotation area (pixels)',
                ylabel='Annotation instances', title=f'Size distribution · {len(inst):,} original masks')
    axes[0].set_ylim(0, sizes.instances.max()*1.2)
    width = .35
    axes[1].bar(x-width/2, grouped.mean_foreground_3px, width, color='#247b9f', label='Foreground within 3 px')
    axes[1].bar(x+width/2, grouped.mean_boundary_f1_3px, width, color='#de8640', label='Boundary F1 within 3 px')
    for i, r in enumerate(grouped.itertuples()):
        axes[1].text(i, 1.025, f'n={r.pairs:,}', ha='center', fontsize=9)
    axes[1].set(xticks=x, xticklabels=LABELS, xlabel='Mean area of the two matched masks (pixels)',
                ylabel='Mean agreement per matched pair', ylim=(0, 1.12),
                title=f'One-to-one matches only · {len(p):,} comparisons')
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1].set_yticks(np.arange(0, 1.01, .2))
    axes[1].legend(loc='lower right', frameon=True, fontsize=10)
    for ax in axes:
        ax.tick_params(axis='x', labelrotation=25)
    fig.suptitle('Training filaments: size and annotator agreement', x=.06, ha='left', fontsize=20, fontweight='bold')
    fig.text(.06, .90, f'{len(by_file):,} source images · native 2048 × 2048 resolution · original, unmodified labels', color='#526478')
    fig.text(.06, .025, 'Left: each annotation counted once; multiple drawings of an image contribute separate masks.\n'
             'Right: exclude all split/merge, many-to-many, and unmatched groups. Three-drawing images contribute all three drawing pairs.', fontsize=9, color='#526478')
    fig.subplots_adjust(left=.06, right=.985, bottom=.23, top=.80, wspace=.23)
    fig.savefig(OUT / 'training_size_and_agreement.png', dpi=180)
    plt.close(fig)
    # Examples selected near the 10th, 50th and 90th percentiles, not just best matches.
    ordered = p.sort_values('foreground_3px').reset_index(drop=True)
    chosen = ordered.iloc[[round((len(p)-1)*q) for q in [.1, .5, .9]]]
    fig, axs = plt.subplots(1, 3, figsize=(14, 5.8))
    for ax, (_, row), quantile in zip(axs, chosen.iterrows(), [10, 50, 90]):
        a, b, sl = pair_masks(rr[row.annotation_a], rr[row.annotation_b])
        gray = cv2.imread(str(SOURCE.parent/'train_images'/row.file_name), cv2.IMREAD_GRAYSCALE)[sl]
        ax.imshow(gray, cmap='gray', vmin=0, vmax=255)
        overlay = np.zeros((*a.shape, 4))
        overlay[a & ~b] = [0, .8, 1, .8]
        overlay[b & ~a] = [1, .2, .7, .8]
        overlay[a & b] = [1, .85, .15, .8]
        ax.imshow(overlay)
        ax.set_title(f'Near {quantile}th percentile\nForeground ≤3 px: {row.foreground_3px:.1%}\nBoundary F1 ≤3 px: {row.boundary_f1_3px:.1%}', fontsize=11)
        ax.set_xlabel(f'{row.file_name}\nAreas: {row.area_a:,} / {row.area_b:,} px', fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle('The same filament, drawn twice', fontsize=18, fontweight='bold')
    fig.text(.5, .025, 'Cyan = drawing A only · Magenta = drawing B only · Gold = exact overlap. All are isolated one-to-one matches.', ha='center', fontsize=10)
    fig.tight_layout(rect=(0, .07, 1, .90))
    fig.savefig(OUT / 'one_to_one_examples.png', dpi=180)
    plt.close(fig)
    print(json.dumps(summary, indent=2))
    print(grouped.to_string())


if __name__ == '__main__':
    main()
