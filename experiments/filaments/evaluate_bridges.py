"""Reproducible bridge ablation on cached production validation probability maps."""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from pipeline.bridge_postprocessing import candidate_bridges, supported_path, add_bridges, filtered_labels
from pipeline.data import load_coco, load_gray, TRAIN_IMAGES
from pipeline.evaluate import ground_truth, score, encode
from experiments.filaments.tune_tta_postprocessing import drawing_tables


def measure(labels, areas, drawings):
    total = np.zeros(7)  # instance TP FP FN sumIoU; pixel intersection pred target
    statuses = []
    for d, drawing in enumerate(drawings):
        ga = np.array([len(p) for p in drawing])
        inter = np.stack([np.bincount(labels.ravel()[p], minlength=len(areas)+1)[1:]
                          for p in drawing], axis=1) if drawing else np.zeros((len(areas), 0))
        ious = inter / np.maximum(areas[:, None]+ga[None, :]-inter, 1)
        used_p, used_g, matches = set(), set(), []
        for p, g in sorted(zip(*np.nonzero(ious > .5)), key=lambda pg: -ious[pg]):
            if p not in used_p and g not in used_g:
                used_p.add(p); used_g.add(g); matches.append(float(ious[p, g]))
        union = np.unique(np.concatenate(drawing)) if drawing else np.array([], dtype=int)
        total += (len(matches), len(areas)-len(matches), len(drawing)-len(matches), sum(matches),
                  np.count_nonzero(labels.ravel()[union]), int(areas.sum()), len(union))
        for g, area in enumerate(ga):
            statuses.append((d, g, int(area), g in used_g, float(ious[:, g].max()) if len(areas) else 0.))
    return total, statuses


def metrics(total):
    tp, fp, fn, si, inter, pred, target = total
    denom = tp+.5*fp+.5*fn
    return dict(pq=si/denom if denom else 1., sq=si/tp if tp else 0., rq=tp/denom if denom else 1.,
                iou=inter/(pred+target-inter) if pred+target-inter else 1.,
                tp=int(tp), fp=int(fp), fn=int(fn))


def variants(prob, post):
    high, pairs = candidate_bridges(prob, post['threshold'], 36, 25)
    yield 'baseline', dict(kind='baseline'), high, 0
    yield 'no_area_filter', dict(kind='control', min_area=1), high, 0
    for low in [.3, .4, .5, .6]:
        yield f'global_{low}', dict(kind='global_lower_threshold', low_threshold=low), prob >= low, 0
        # Paths are independent of GT and final area cutoff. Reuse across gaps and seed sizes.
        paths = [(pair, supported_path(prob, pair[1], pair[2], low, 36)) for pair in pairs]
        for gap in [12, 24, 36]:
            for seed in [25, 100]:
                accepted = [path for pair, path in paths if pair[0] <= gap and pair[3] >= seed and path is not None]
                settings = dict(kind='bridge', low_threshold=low, max_gap=gap, seed_min_area=seed,
                                bridge_radius=2, path_box_margin=20)
                yield f'bridge_l{low}_g{gap}_s{seed}', settings, add_bridges(prob, high, accepted, low), len(accepted)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-root', type=Path, default=Path('Current_Best_Model'))
    args = parser.parse_args()
    root = args.model_root
    cache = root/'pipeline_tta_prediction_sizes'
    out = root/'bridge_postprocessing_experiment'
    out.mkdir(exist_ok=True)
    post_path = root/'best_postprocess_legacy.json'
    post = json.loads((post_path if post_path.exists() else root/'best_postprocess.json').read_text())
    cfg = json.loads((cache/'configuration.json').read_text())
    assert cfg['checkpoint_sha256'] == post['checkpoint_sha256']
    files = cfg['files']
    gt = ground_truth(load_coco(), files)
    cv2.setNumThreads(4)
    totals, settings, per_image, per_gt, diagnostics = {}, {}, [], [], []
    started = time.time()
    for index, name in enumerate(files):
        prob = np.load(cache/'probabilities'/f'{name}.npy', mmap_mode='r')
        drawings = drawing_tables({name: gt[name]})[name]
        for variant, config, binary, n_paths in variants(prob, post):
            labels, areas = filtered_labels(binary, config.get('min_area', post['min_area']))
            total, statuses = measure(labels, areas, drawings)
            totals.setdefault(variant, np.zeros(7))
            totals[variant] += total
            settings[variant] = config
            per_image.append(dict(variant=variant, file_name=name, **metrics(total)))
            diagnostics.append(dict(variant=variant, file_name=name, accepted_paths=n_paths,
                                    output_instances=len(areas), output_pixels=int(areas.sum())))
            for d, g, area, matched, best_iou in statuses:
                per_gt.append(dict(variant=variant, file_name=name, drawing=d, gt_instance=g,
                                   area=area, matched=matched, best_iou=best_iou))
        print(f'{index+1}/{len(files)} images; elapsed {time.time()-started:.1f}s', flush=True)
    table = pd.DataFrame([dict(variant=k, **settings[k], **metrics(v)) for k, v in totals.items()])
    table = table.sort_values('pq', ascending=False)
    matches = pd.DataFrame(per_gt)
    baseline = matches[matches.variant == 'baseline'].set_index(['file_name', 'drawing', 'gt_instance'])
    for i, row in table.iterrows():
        current = matches[matches.variant == row.variant].set_index(baseline.index.names)
        assert current.index.equals(baseline.index)
        recovered = current.matched & ~baseline.matched
        lost = ~current.matched & baseline.matched
        table.loc[i, 'recovered_gt'] = int(recovered.sum())
        table.loc[i, 'lost_gt'] = int(lost.sum())
        for cutoff in [2000, 5000]:
            large = current.area >= cutoff
            table.loc[i, f'gt_ge{cutoff}_total'] = int(large.sum())
            table.loc[i, f'gt_ge{cutoff}_tp'] = int(current.loc[large, 'matched'].sum())
            table.loc[i, f'gt_ge{cutoff}_mean_best_iou'] = float(current.loc[large, 'best_iou'].mean())
    table.to_csv(out/'comparison.csv', index=False)
    pd.DataFrame(per_image).to_csv(out/'per_image.csv', index=False)
    matches.to_csv(out/'per_gt.csv', index=False)
    pd.DataFrame(diagnostics).to_csv(out/'bridge_counts.csv', index=False)
    best24 = table[(table.kind == 'bridge') & (table.max_gap == 24)].iloc[0]
    best = table[table.kind == 'bridge'].iloc[0]
    baseline_row = table[table.variant == 'baseline'].iloc[0]
    assert np.isclose(baseline_row.pq, post['val_pq'], atol=1e-12)
    # Independent COCO RLE reference validation for baseline and both chosen candidates.
    selected = list(dict.fromkeys(['baseline', best24.variant, best.variant]))
    predictions = {v: {} for v in selected}
    examples = []
    for index, name in enumerate(files):
        prob = np.load(cache/'probabilities'/f'{name}.npy', mmap_mode='r')
        for variant, config, binary, _ in variants(prob, post):
            if variant not in predictions:
                continue
            labels, areas = filtered_labels(binary, config.get('min_area', post['min_area']))
            predictions[variant][name] = [encode(labels == j) for j in range(1, len(areas)+1)]
        if (index+1) % 25 == 0:
            print(f'Reference verification {index+1}/{len(files)}', flush=True)
    verified = {}
    for v, pred in predictions.items():
        result = score(pred, gt)
        result.pop('matched_ious')
        expected = table[table.variant == v].iloc[0]
        for key in ['pq', 'sq', 'rq', 'tp', 'fp', 'fn']:
            assert np.isclose(result[key], expected[key], atol=1e-12), (v, key)
        verified[v] = result
    summary = dict(images=len(files), drawings=sum(len(gt[name]) for name in files),
                   gt_instances=len(baseline),
                   baseline=baseline_row.dropna().to_dict(), best_gap24=best24.dropna().to_dict(),
                   best_bridge=best.dropna().to_dict(), verified=verified,
                   settings=post, tested_variants=len(table), elapsed_seconds=time.time()-started,
                   caveat='Validation-tuned experiment; not independent test performance. Original model and best settings unchanged.',
                   iou_definition='Pooled semantic pixel intersection/union against each annotator drawing separately; matched instance IoU is SQ.')
    (out/'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(table.to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
