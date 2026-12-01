"""Production seeded/TTA inference and predicted-area bins colored by GT overlap.

Correctness here is foreground containment, NOT a PQ instance match: at least
50% of a prediction's pixels overlap the union of all annotator filament masks.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import torch

from pipeline.components import DEFAULT_COMPONENT_FILTER
from pipeline.data import TRAIN_IMAGES, load_coco, load_gray
from pipeline.evaluate import ground_truth
from pipeline.models import load_checkpoint
from pipeline.predict import predict_probability
from pipeline.report import union_rles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path)
    args = parser.parse_args()
    root = args.out_dir or args.checkpoint.parent / 'pipeline_tta_prediction_sizes'
    (root / 'probabilities').mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model, checkpoint = load_checkpoint(args.checkpoint, device)
    files = sorted(checkpoint['split']['val'])
    assert not (set(files) & set(checkpoint['split']['train']))
    threshold = float(checkpoint.get('threshold', .5))
    config = dict(checkpoint=str(args.checkpoint.resolve()),
                  checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                  files=files, inference_mode='seeded', seed_budget=32, tile=256, stride=256,
                  tta=['identity', 'horizontal_flip', 'vertical_flip'], blending='Hann',
                  component_filter=DEFAULT_COMPONENT_FILTER, threshold=threshold,
                  min_area=0, close_px=0, overlap_fraction=.5,
                  ground_truth='Union of all annotator drawing masks for each image',
                  correct='At least 50% of predicted instance pixels overlap the ground-truth union',
                  bin_color='Green if correct count > incorrect count; red otherwise (ties red)',
                  note='Foreground containment diagnostic, not PQ or one-to-one instance matching')
    config = json.loads(json.dumps(config))
    config_path = root / 'configuration.json'
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError('Cached results have different settings; use a different output folder.')
    config_path.write_text(json.dumps(config, indent=2))
    gt = ground_truth(load_coco(), files)
    rows = []
    start = time.time()
    for index, name in enumerate(files):
        path = root / 'probabilities' / f'{name}.npy'
        if path.exists():
            probability = np.load(path, mmap_mode='r')
            assert probability.shape == (2048, 2048) and np.isfinite(probability).all()
        else:
            image = load_gray(TRAIN_IMAGES / name)
            probability = predict_probability(model, image, device, batch_size=4, stride=256,
                                               tta=True, inference_mode='seeded', seed_budget=32,
                                               component_selection={'enabled': False})
            np.save(path, probability)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            (probability >= threshold).astype(np.uint8), connectivity=8)
        targets = union_rles([rle for drawing in gt[name] for rle in drawing], probability.shape)
        intersections = np.bincount(labels[targets], minlength=count)
        for component in range(1, count):
            area = int(stats[component, cv2.CC_STAT_AREA])
            overlap = int(intersections[component])
            rows.append(dict(file_name=name, instance_id=component, area_pixels=area,
                             overlap_pixels=overlap, overlap_fraction=overlap / area,
                             correct=overlap * 2 >= area))
        pd.DataFrame(rows).to_csv(root / 'per_instance_correctness.csv', index=False)
        print(f'{index+1}/{len(files)} {name}: {count-1} predictions; elapsed={time.time()-start:.0f}s', flush=True)
    instances = pd.DataFrame(rows)
    edges = np.array([1, 10, 25, 50, 100, 200, 400, 800, 1600, 3200, 6400, 12800, np.inf])
    bins = []
    for lower, upper in zip(edges[:-1], edges[1:]):
        group = instances[(instances.area_pixels >= lower) & (instances.area_pixels < upper)]
        correct = int(group.correct.sum())
        total = len(group)
        label = f'{int(lower):,}–{int(upper)-1:,}' if np.isfinite(upper) else f'{int(lower):,}+'
        bins.append(dict(size_bin=label, min_pixels=int(lower),
                         max_pixels=int(upper)-1 if np.isfinite(upper) else None,
                         total=total, correct=correct, incorrect=total-correct,
                         correct_fraction=correct / total if total else None,
                         majority='correct' if correct * 2 > total else 'incorrect' if correct * 2 < total else 'tie'))
    table = pd.DataFrame(bins)
    table.to_csv(root / 'size_bin_correctness.csv', index=False)
    total = len(instances)
    correct = int(instances.correct.sum())
    summary = dict(images=len(files), predictions=total, correct=correct, incorrect=total-correct,
                   correct_fraction=correct / total, median_area_pixels=float(instances.area_pixels.median()),
                   elapsed_seconds=time.time()-start, size_bins=bins)
    (root / 'summary.json').write_text(json.dumps(summary, indent=2))
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':11,
                         'axes.spines.top':False, 'axes.spines.right':False})
    fig, ax = plt.subplots(figsize=(14, 7), facecolor='#f8fafc')
    ax.set_facecolor('#f8fafc')
    colors = ['#24956a' if b['majority']=='correct' else '#d65a55' for b in bins]
    bars = ax.bar(np.arange(len(bins)), table.total, color=colors, width=.78)
    for bar, b in zip(bars, bins):
        if b['total']:
            ax.annotate(f'{b["correct_fraction"]:.0%}',
                        (bar.get_x()+bar.get_width()/2,bar.get_height()),
                        xytext=(0,6),textcoords='offset points',ha='center',va='bottom',fontsize=10)
    ax.set_xticks(np.arange(len(bins)), table.size_bin, rotation=40, ha='right')
    ax.set(xlabel='Predicted instance area (foreground pixels)', ylabel='Number of predicted instances')
    ax.set_ylim(0, max(table.total)*1.18)
    ax.grid(axis='y', color='#dbe3ea', alpha=.8)
    ax.set_axisbelow(True)
    ax.legend(handles=[Patch(color='#24956a',label='Majority correct'),
                       Patch(color='#d65a55',label='Majority incorrect / tied')],frameon=False,loc='upper right')
    fig.suptitle('Which prediction sizes mostly land inside real filaments?',
                 x=.08,y=.96,ha='left',fontsize=20,fontweight='bold',color='#16324f')
    fig.text(.08,.90,f'Actual seeded pipeline + three-view TTA · {len(files)} images · {total:,} predictions · '
             f'{correct/total:.1%} correct overall',color='#516478',fontsize=12)
    fig.text(.08,.855,'Bar height = prediction count. Label above each bar = percentage correct in that size bin.',
             color='#516478',fontsize=10)
    fig.text(.08,.025,'Correct = at least 50% of a prediction’s pixels overlap a filament marked by any annotator. '
             'This is an overlap diagnostic, not PQ.\n'
             f'Component selection + up to 32 seed-centered crops; Hann blending; threshold {threshold}; '
             'no minimum-size filter. Each prediction counted once.',fontsize=9,color='#516478')
    fig.subplots_adjust(left=.08,right=.98,bottom=.24,top=.81)
    fig.savefig(root / 'prediction_size_correctness_tta.png', dpi=180)
    fig.savefig(root / 'prediction_size_correctness_tta.svg')
    plt.close(fig)
    print(json.dumps(summary, indent=2),flush=True)


if __name__ == '__main__':
    main()
