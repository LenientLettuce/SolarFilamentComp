"""PQ-focused report and baseline-only worst-case plots from saved validation."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.data import load_coco
from pipeline.evaluate import ground_truth
from experiments.filaments.validate_pruning import plot_case


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results', type=Path, required=True)
    args = p.parse_args()
    root = args.results
    comparison = json.loads((root / 'comparison.json').read_text())
    table = pd.read_csv(root / 'paired_per_image_comparison.csv').set_index('file_name')
    ranked = table.sort_values(['instance_pq_baseline', 'file_name'])
    pq = ranked[['instance_pq_baseline', 'instance_pq_pruned', 'instance_pq_delta']].rename(
        columns={'instance_pq_baseline': 'original_pq', 'instance_pq_pruned': 'pruned_pq',
                 'instance_pq_delta': 'pq_change'})
    pq.to_csv(root / 'ranked_per_image_pq.csv')
    names = list(ranked.head(10).index)
    gt = ground_truth(load_coco(), names)
    out = root / 'worst_original_pq_plots'
    out.mkdir(exist_ok=True)
    for i, name in enumerate(names):
        maps = {'baseline': np.load(root / 'baseline' / 'probabilities' / f'{name}.npy', mmap_mode='r')}
        plot_case(name, gt[name], maps, out, (table.loc[name, 'instance_pq_baseline'], 0),
                  metric_label='PQ', include_pruned=False)
        print(f'Baseline PQ plots {i+1}/{len(names)}: {name}', flush=True)
    (out / 'ranked_images.json').write_text(json.dumps(names, indent=2))
    a = comparison['models']['baseline']['instance']['pq']
    b = comparison['models']['pruned_10pct']['instance']['pq']
    paired = comparison['paired']['instance_pq']
    lo, hi = paired['image_bootstrap_95_ci']
    lines = ['# Full-image validation: Panoptic Quality (PQ)', '',
             '106 held-out full images; 174 original annotator drawings scored separately.',
             'Dense 256px tiles cover every pixel, with three-view TTA. Threshold 0.5, no area filtering or closing.',
             'The split comes from the checkpoint and has no overlap with its training files.', '',
             '| Model | Overall pooled PQ |', '|---|---:|',
             f'| Original | {a:.8f} |', f'| Globally 10% pruned | {b:.8f} |', '',
             f'Pooled PQ change: {b-a:+.8f}. No meaningful improvement from pruning.',
             f'Mean paired per-image PQ change: {paired["mean_delta"]:+.8f}; image-bootstrap 95% CI [{lo:+.8f}, {hi:+.8f}].',
             'This interval describes the mean per-image change, which differs from pooled PQ.',
             f'Images improved: {paired["improved"]}; worsened: {paired["worsened"]}; unchanged: {paired["unchanged"]}.', '',
             'Pruning sets the globally smallest absolute-magnitude 320,964 of 3,209,644 trainable parameters to zero.',
             'This includes convolution weights, biases, BatchNorm affine parameters and auxiliary heads; no fine-tuning.',
             'The original checkpoint is unchanged. The pruned model is saved as pruned_10pct.pth.', '',
             '## Worst original-model images by PQ', '',
             '| Image | Original PQ |', '|---|---:|']
    lines += [f'| {name} | {table.loc[name, "instance_pq_baseline"]:.6f} |' for name in names]
    lines += ['', 'PQ = sum of matched instance IoUs / (TP + 0.5 FP + 0.5 FN), with instance matches requiring IoU > 0.5.',
              'PQ=0 means no predicted instance matched a ground-truth instance above IoU 0.5; partial pixel overlap may still exist.',
              'Each image score pools all its annotator drawings. Equal scores are ordered by filename.', '',
              'worst_original_pq_plots contains only original-model predictions, ground truth, and error overlays.',
              'Every annotator has a full-frame plot and a 512px error-detail plot. No pruning graphs are included in this folder.', '',
              'One existing validation split cannot establish generalization on new external data.',
              'The checkpoint was selected using this validation split; an untouched test set is needed for a stronger claim.']
    (root / 'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')


if __name__ == '__main__':
    main()
