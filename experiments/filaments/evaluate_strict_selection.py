"""Paired fresh-inference ablation of input candidate area/proximity filtering."""
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from pipeline.bridge_postprocessing import probability_to_bridged_instances, filtered_labels
from pipeline.components import select_component_mask, seed_regions
from pipeline.data import TRAIN_IMAGES, load_gray, load_coco
from pipeline.evaluate import ground_truth, encode, score
from experiments.filaments.evaluate_bridges import measure, metrics
from pipeline.models import load_checkpoint
from experiments.filaments.strict_component_selection import plan_variants, infer_plans
from experiments.filaments.tune_tta_postprocessing import drawing_tables


ROOT = Path('Current_Best_Model')
OUT = ROOT/'strict_component_selection_experiment'
CACHE = ROOT/'pipeline_tta_prediction_sizes'
THRESHOLDS = [.3, .4, .5, .55, .6, .65, .7, .75]
BRIDGE = dict(threshold=.65, low_threshold=.3, max_gap=12, min_area=475,
              seed_min_area=100, bridge_radius=2, path_box_margin=20)


def output_labels(prob, threshold, bridge=False):
    if not bridge:
        return filtered_labels(prob >= threshold, 475)
    masks = probability_to_bridged_instances(prob, **BRIDGE)
    labels = np.zeros(prob.shape, 'int32')
    for j, mask in enumerate(masks, 1):
        labels[mask] = j
    return labels, np.array([int(mask.sum()) for mask in masks])


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    cv2.setNumThreads(4)
    torch.manual_seed(42)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    cfg = json.loads((CACHE/'configuration.json').read_text())
    digest = hashlib.sha256((ROOT/'best_model.zip').read_bytes()).hexdigest()
    assert digest == cfg['checkpoint_sha256']
    model, checkpoint = load_checkpoint(ROOT/'best_model.zip', device)
    files = cfg['files']
    assert set(files) == set(checkpoint['split']['val'])
    assert not set(files) & set(checkpoint['split']['train'])
    config = dict(checkpoint_sha256=digest, files=files, min_area=100, neighbor_gap=12,
                  output_min_area=475, thresholds=THRESHOLDS, bridge=BRIDGE,
                  tta=True, tile=256, seed_budget=32, batch_size=4,
                  component_definition='8-connected components of the existing selected base mask and strong seed mask',
                  filtering='After existing base top-2% ranking and strong-seed >=12px selection; before planning crops',
                  input='Raw grayscale /255; no pixel masking', device=device,
                  note='Validation-tuned comparison; no training or production-setting changes')
    path = OUT/'configuration.json'
    if path.exists():
        assert json.loads(path.read_text()) == config
    path.write_text(json.dumps(config, indent=2))
    gt = ground_truth(load_coco(), files)
    totals, large, per_image, selection, probability_paths, fresh_checks = {}, {}, [], [], {}, []
    started = time.time()
    for index, name in enumerate(files):
        image = load_gray(TRAIN_IMAGES/name)
        base = select_component_mask(image, **cfg['component_filter'])
        strong, _, groups = seed_regions(image)
        plans = {}
        for variant, coords, diagnostics in plan_variants(image, base, strong, groups):
            plans[variant] = coords
            selection.append(dict(file_name=name, selection=variant, **diagnostics,
                                  removed_baseline_crops=len(set(plans['baseline'])-set(coords)),
                                  new_crops=len(set(coords)-set(plans['baseline']))))
        sources = {'baseline': CACHE/'probabilities'/f'{name}.npy'}
        owners = {tuple(plans['baseline']): 'baseline'}
        needed = {}
        for variant, coords in plans.items():
            key = tuple(coords)
            if key in owners:
                sources[variant] = sources[owners[key]]
            else:
                owners[key] = variant
                folder = OUT/variant/'probabilities'
                folder.mkdir(parents=True, exist_ok=True)
                sources[variant] = folder/f'{name}.npy'
                if not sources[variant].exists():
                    needed[variant] = coords
        if needed:
            # Baseline first preserves cached inference's batch grouping for its crop set.
            outputs, union_crops = infer_plans(model, image, {'baseline': plans['baseline'], **needed}, device)
            old = np.load(sources['baseline'])
            fresh_checks.append(dict(file_name=name, max_abs_difference=float(np.max(np.abs(outputs['baseline']-old))),
                                     disagree_at065=int(np.count_nonzero((outputs['baseline']>=.65)!=(old>=.65))),
                                     union_crops=union_crops))
            for variant in needed:
                np.save(sources[variant], outputs[variant])
            del outputs
        probability_paths[name] = {v: str(p) for v,p in sources.items()}
        drawings = drawing_tables({name: gt[name]})[name]
        results_by_source = {}
        for variant in plans:
            prob = np.load(sources[variant], mmap_mode='r')
            for threshold, bridge in [(t, False) for t in THRESHOLDS]+[(.65, True)]:
                key = (str(sources[variant]), threshold, bridge)
                if key not in results_by_source:
                    labels, areas = output_labels(prob, threshold, bridge)
                    values, statuses = measure(labels, areas, drawings)
                    counts = {}
                    for cutoff in [2000, 5000]:
                        group = [s for s in statuses if s[2] >= cutoff]
                        counts[f'large{cutoff}_tp'] = sum(s[3] for s in group)
                        counts[f'large{cutoff}_total'] = len(group)
                        counts[f'large{cutoff}_sum_best_iou'] = sum(s[4] for s in group)
                    results_by_source[key] = values, counts
                values, counts = results_by_source[key]
                tag = (variant, threshold, bridge)
                totals.setdefault(tag, np.zeros(7))
                totals[tag] += values
                large.setdefault(tag, {k: 0 for k in counts})
                for k,v in counts.items():
                    large[tag][k] += v
                per_image.append(dict(file_name=name, selection=variant, threshold=threshold, bridge=bridge,
                                      **metrics(values), **counts))
        print(f'{index+1}/{len(files)} {name}; crops '+
              ', '.join(f'{v}={len(c)}' for v,c in plans.items())+
              f'; elapsed={time.time()-started:.1f}s', flush=True)
        if (index+1)%10 == 0:
            pd.DataFrame(per_image).to_csv(OUT/'per_image.csv', index=False)
            pd.DataFrame(selection).to_csv(OUT/'crop_counts.csv', index=False)
    rows = []
    for (variant, threshold, bridge), total in totals.items():
        row = dict(selection=variant, threshold=threshold, bridge=bridge, **metrics(total), **large[(variant, threshold, bridge)])
        for cutoff in [2000, 5000]:
            row[f'large{cutoff}_mean_best_iou'] = row[f'large{cutoff}_sum_best_iou']/row[f'large{cutoff}_total']
        rows.append(row)
    table = pd.DataFrame(rows).sort_values('pq', ascending=False)
    table.to_csv(OUT/'comparison.csv', index=False)
    pd.DataFrame(per_image).to_csv(OUT/'per_image.csv', index=False)
    pd.DataFrame(selection).to_csv(OUT/'crop_counts.csv', index=False)
    pd.DataFrame(fresh_checks).to_csv(OUT/'fresh_baseline_checks.csv', index=False)
    (OUT/'probability_paths.json').write_text(json.dumps(probability_paths, indent=2))
    baseline = table[(table.selection=='baseline') & (table.threshold==.65) & ~table.bridge].iloc[0]
    baseline_bridge = table[(table.selection=='baseline') & table.bridge].iloc[0]
    assert np.isclose(baseline.pq, json.loads((ROOT/'best_postprocess_legacy.json' if (ROOT/'best_postprocess_legacy.json').exists() else ROOT/'best_postprocess.json').read_text())['val_pq'], atol=1e-12)
    prior = json.loads((ROOT/'bridge_postprocessing_experiment'/'summary.json').read_text())['best_bridge']
    assert np.isclose(baseline_bridge.pq, prior['pq'], atol=1e-12)
    best = table.iloc[0]
    fixed = table[(table.threshold==.65) & ~table.bridge]
    selected = pd.concat([fixed, table[(table.selection=='both_near100') & table.bridge],
                          table.groupby('selection', sort=False).head(1)]).drop_duplicates(['selection','threshold','bridge'])
    verified = []
    for record in selected.to_dict('records'):
        predictions = {}
        for name in files:
            prob = np.load(probability_paths[name][record['selection']], mmap_mode='r')
            labels, areas = output_labels(prob, record['threshold'], record['bridge'])
            predictions[name] = [encode(labels==j) for j in range(1, len(areas)+1)]
        result = score(predictions, gt)
        result.pop('matched_ious')
        for k in ['pq','sq','rq','tp','fp','fn']:
            assert np.isclose(result[k], record[k], atol=1e-12), (record, result)
        verified.append(dict(selection=record['selection'], threshold=record['threshold'], bridge=record['bridge'], **result))
        print('Verified', record['selection'], record['threshold'], record['bridge'], flush=True)
    summary = dict(baseline=baseline.to_dict(), baseline_bridge=baseline_bridge.to_dict(),
                   best=best.to_dict(), best_by_selection=table.groupby('selection').head(1).to_dict('records'),
                   fixed_threshold=fixed.to_dict('records'), verified=verified,
                   elapsed_seconds=time.time()-started, evaluated_settings=len(table),
                   fresh_baseline_max_abs_difference=max([c['max_abs_difference'] for c in fresh_checks], default=0),
                   fresh_baseline_total_disagree_at065=sum(c['disagree_at065'] for c in fresh_checks),
                   note='Validation-tuned results. Original model, components and prediction defaults unchanged.')
    (OUT/'summary.json').write_text(json.dumps(summary, indent=2))
    print(table[['selection','threshold','bridge','pq','iou','sq','rq','tp','fp','fn']].to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
