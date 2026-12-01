"""Create a readable comparison and cropped recovered/lost filament examples."""
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pycocotools import mask as mask_utils

from pipeline.data import load_coco, load_gray, TRAIN_IMAGES
from pipeline.evaluate import ground_truth
from experiments.filaments.evaluate_bridges import variants
from pipeline.bridge_postprocessing import filtered_labels


def main():
    root = Path('Current_Best_Model')
    out = root/'bridge_postprocessing_experiment'
    summary = json.loads((out/'summary.json').read_text())
    cfg = json.loads((root/'pipeline_tta_prediction_sizes'/'configuration.json').read_text())
    all_gt = ground_truth(load_coco(), cfg['files'])
    summary['drawings'] = sum(len(v) for v in all_gt.values())
    summary['gt_instances'] = sum(len(d) for v in all_gt.values() for d in v)
    (out/'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    for key in ['best_gap24', 'best_bridge']:
        record = summary[key]
        settings = {k: int(record[k]) for k in ['max_gap', 'seed_min_area', 'bridge_radius', 'path_box_margin']}
        settings['low_threshold'] = float(record['low_threshold'])
        settings.update(threshold=summary['settings']['threshold'], min_area=summary['settings']['min_area'])
        (out/f'{key}_settings.json').write_text(json.dumps(settings, indent=2), encoding='utf-8')
    table = pd.read_csv(out/'comparison.csv')
    selected = [summary[k]['variant'] for k in ['baseline', 'best_gap24', 'best_bridge']]
    controls = table[table.kind == 'global_lower_threshold'].sort_values('pq', ascending=False).iloc[0].variant
    selected = list(dict.fromkeys(selected+[controls, 'no_area_filter']))
    columns = ['variant', 'pq', 'iou', 'sq', 'rq', 'tp', 'fp', 'fn', 'recovered_gt', 'lost_gt', 'gt_ge5000_tp']
    chosen = table.set_index('variant').loc[selected].reset_index()
    lines = ['# Nearby-chunk bridge experiment', '',
             '106 file-disjoint validation images using the existing float32 production seeded/TTA probability maps. '
             'Model weights and production postprocessing settings were not changed.', '',
             'The saved baseline is threshold 0.65, minimum area 475 pixels, no morphological closing. '
             'Distances are measured between nearest foreground pixel centers at native 2048×2048 resolution.', '',
             '## Results', '', '| '+' | '.join(columns)+' |', '|'+ '|'.join(['---']*len(columns))+'|']
    for row in chosen.to_dict('records'):
        lines.append('| '+' | '.join(f'{row[c]:.6f}' if c in ['pq', 'iou', 'sq', 'rq'] else str(int(row[c])) if c != 'variant' else row[c] for c in columns)+' |')
    lines += ['', 'PQ, SQ, RQ and TP/FP/FN pool instance matches over each annotator drawing separately; '
              'matching requires IoU > 0.5. IoU here is pooled semantic pixel IoU across those same drawings. '
              'SQ is matched-instance IoU. Counts repeat a prediction for each drawing, as in the existing evaluator.', '',
              '## Method', '',
              '1. Label all chunks at threshold 0.65 before applying the 475-pixel cutoff.',
              '2. Find nearby pairs with each chunk at least 25 or 100 pixels. Smaller specks remain in the original mask but cannot initiate a bridge.',
              '3. Find a probability-weighted eight-connected shortest path between the closest pair endpoints, '
              'forbidding probabilities below the candidate lower threshold. Path search is limited to the endpoints’ bounding box plus 20 pixels of margin.',
              '4. Widen the path by a two-pixel elliptical radius, intersect with the lower-threshold mask, and add only the difference to the original high-threshold chunks.',
              '5. Recompute connected instances and apply the original 475-pixel cutoff after joining. '
              'An unconnected chunk below the cutoff is still removed.', '',
              'Tested 24 bridge settings: lower thresholds 0.30/0.40/0.50/0.60; maximum gaps 12/24/36; '
              'minimum initiating chunk sizes 25/100. Controls: baseline, no area cutoff, and four globally lowered thresholds.', '',
              '## Large filaments', '',
              'Areas refer to ground-truth instance pixels, with annotator drawings counted separately. '
              'Mean best IoU includes unmatched and zero-overlap GT instances.', '']
    for record in chosen.to_dict('records'):
        lines.append(f'- {record["variant"]}: >=2,000 px: {int(record["gt_ge2000_tp"])} / {int(record["gt_ge2000_total"])} matched, '
                     f'mean best IoU {record["gt_ge2000_mean_best_iou"]:.6f}; '
                     f'>=5,000 px: {int(record["gt_ge5000_tp"])} / {int(record["gt_ge5000_total"])} matched, '
                     f'mean best IoU {record["gt_ge5000_mean_best_iou"]:.6f}.')
    lines += ['', '## Validation and limits', '',
              'Baseline PQ reproduces best_postprocess.json. Baseline and chosen bridge candidates were '
              'independently verified against pipeline.evaluate.score using COCO RLEs for every validation image. '
              'Synthetic checks cover joining below-cutoff chunks, rejecting unsupported paths, distance gating, '
              'preserving originals and preventing unrelated growth.', '',
              'This is a validation-tuned comparison, not an independent test result. '
              'The nearest-endpoint path heuristic does not test every possible connection; gaps without lower-threshold '
              'probability support remain disconnected. Chaining multiple eligible pairs is allowed. '
              'A very low threshold can connect separate true objects, which can reduce PQ even when pixel IoU improves. '
              'The example gallery colors all newly retained pixels orange, including rescued chunk pixels and bridge pixels.', '',
              'Standalone inference: load best_gap24_settings.json (or best_bridge_settings.json) and call '
              '`pipeline.bridge_postprocessing.probability_to_bridged_instances(probability, **settings)`. '
              'These JSONs are for that entry point; the existing production predict CLI does not consume bridge settings.', '',
              'Run: `.venv/Scripts/python.exe -m experiments.filaments.evaluate_bridges`, then '
              '`.venv/Scripts/python.exe -m experiments.filaments.report_bridges`.', '']
    (out/'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')

    gt_table = pd.read_csv(out/'per_gt.csv')
    keys = ['file_name', 'drawing', 'gt_instance']
    baseline = gt_table[gt_table.variant == 'baseline'].set_index(keys)
    current = gt_table[gt_table.variant == summary['best_gap24']['variant']].set_index(keys)
    current['old_match'] = baseline.matched
    current['delta_iou'] = current.best_iou-baseline.best_iou
    selections = []
    used = set()
    for label, group in [('Recovered large', current[(current.area >= 2000) & current.matched & ~current.old_match].sort_values('area', ascending=False)),
                         ('Improved large', current[current.area >= 5000].sort_values('delta_iou', ascending=False)),
                         ('Lost match', current[~current.matched & current.old_match].sort_values('delta_iou')),
                         ('Recovered match', current[current.matched & ~current.old_match].sort_values('delta_iou', ascending=False))]:
        for index, row in group.iterrows():
            if index[0] not in used:
                selections.append((label, index, row))
                used.add(index[0])
                break
    if not selections:
        return
    gt = all_gt
    cv2.setNumThreads(4)
    fig, axes = plt.subplots(len(selections), 4, figsize=(16, 4*len(selections)), squeeze=False)
    for r, (label, (name, drawing, instance), row) in enumerate(selections):
        image = load_gray(TRAIN_IMAGES/name)
        prob = np.load(root/'pipeline_tta_prediction_sizes'/'probabilities'/f'{name}.npy')
        masks = {}
        for v, config, binary, _ in variants(prob, summary['settings']):
            if v in ['baseline', summary['best_gap24']['variant']]:
                labels, _ = filtered_labels(binary, summary['settings']['min_area'])
                masks[v] = labels > 0
        target = mask_utils.decode(gt[name][drawing][instance]).astype(bool)
        ys, xs = np.nonzero(target)
        y0, y1 = max(int(ys.min())-40, 0), min(int(ys.max())+41, image.shape[0])
        x0, x1 = max(int(xs.min())-40, 0), min(int(xs.max())+41, image.shape[1])
        crop = (slice(y0, y1), slice(x0, x1))
        raw = image[crop]
        base = masks['baseline'][crop]
        joined = masks[summary['best_gap24']['variant']][crop]
        for c, title in enumerate(['Image', 'One annotator GT', 'Baseline prediction', 'Bridged prediction (added = orange)']):
            ax = axes[r, c]
            ax.imshow(raw, cmap='gray', vmin=0, vmax=255)
            overlay = np.zeros((*raw.shape, 4))
            if c == 1:
                overlay[target[crop]] = (0.2, 1., .3, .6)
            if c == 2:
                overlay[base] = (.1, .7, 1., .65)
            if c == 3:
                overlay[joined] = (.1, .7, 1., .65)
                overlay[joined & ~base] = (1., .45, .05, .95)
            ax.imshow(overlay)
            ax.set_title(title, fontsize=10)
            ax.axis('off')
        axes[r, 0].set_ylabel(f'{label}\n{name}\nGT area {int(row.area):,} px', fontsize=9)
        axes[r, 0].text(0, -.04, f'{label}: GT {int(row.area):,} px; best IoU {baseline.loc[(name,drawing,instance), "best_iou"]:.3f} -> {row.best_iou:.3f}\n{name}, drawing {drawing}, instance {instance}',
                       transform=axes[r, 0].transAxes, fontsize=8, va='top')
    fig.suptitle(f'Nearby-chunk bridging: {summary["best_gap24"]["variant"]}\nCrops from validation; each row shows one annotator drawing', fontsize=14)
    fig.tight_layout(rect=(0, .02, 1, .94))
    fig.savefig(out/'bridge_examples.png', dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    main()
