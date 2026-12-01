"""Compare refined ridge proposals on frozen splits and frozen router scores."""
import json
from pathlib import Path
import time

import cv2
import numpy as np
from pycocotools import mask as rle

from experiment import HERE, write_json, summarize, digest
from pipeline import data
from pipeline.evaluate import ground_truth
from MOAB.routing import COORDS
from proposals import tile_candidates
from coherent_proposals import PRESETS, ridge_response, ridge_mask


def main():
    cv2.setNumThreads(2)
    run = HERE / 'run_002'
    manifest = json.loads((run / 'manifest.json').read_text())
    original = json.loads((run / 'coverage_report.json').read_text())
    selected = dict(np.load(run / 'cache/selections.npz'))
    names = selected['names'].tolist()
    ids = {n: i for i, n in enumerate(manifest['files'])}
    slots = {n: i for i, n in enumerate(names)}
    images = np.load(run / 'cache/images.npy', mmap_mode='r')
    truth = ground_truth(data.load_coco(), names)
    rows = {s: {} for s in ('tuning', 'calibration', 'validation')}
    cached = {p: [] for p in PRESETS}
    started = time.monotonic()
    for split in rows:
        for j, name in enumerate(manifest['split'][split]):
            response = ridge_response(np.asarray(images[ids[name]]))
            plans = {}
            for preset, config in PRESETS.items():
                keep = tile_candidates(ridge_mask(response, config), COORDS)
                cached[preset].append(keep)
                plans[preset] = keep
                for target in ('0.95', '0.98', '0.995'):
                    plans[preset + '_native_' + target] = keep & (selected['native_scores'][slots[name]]
                                                               >= original['thresholds'][target])
            decoded = [rle.decode(m).astype(bool) for drawing in truth[name] for m in drawing]
            points = [np.nonzero(m) for m in decoded]
            areas = np.array([len(yy) for yy, xx in points])
            union = np.zeros((2048, 2048), np.uint8)
            for yy, xx in points:
                union[yy, xx] = 1
            integral = cv2.integral(union)
            for policy, keep in plans.items():
                covered = np.zeros((2048, 2048), bool)
                empty = 0
                for tile in np.flatnonzero(keep):
                    y, x = COORDS[tile]
                    covered[y:y+256, x:x+256] = True
                    empty += int(integral[y+256, x+256] - integral[y, x+256]
                                 - integral[y+256, x] + integral[y, x] == 0)
                fractions = np.array([covered[yy, xx].mean() for yy, xx in points])
                rows[split].setdefault(policy, []).append(dict(filename=name, tiles=int(keep.sum()),
                      empty_tiles=empty, fractions=fractions, areas=areas))
            if (j+1) % 20 == 0 or j+1 == len(manifest['split'][split]):
                print(f'Ridge proposals {split} {j+1}/{len(manifest["split"][split])}', flush=True)
        # All model/algorithm choices below are made using the tuning rows only.
        if split == 'tuning':
            tuning = {k: summarize(v) for k, v in rows[split].items()}
            baseline = original['results']['tuning']['old_router']
            eligible = [k for k, v in tuning.items()
                        if v['instance_90_pct'] >= baseline['instance_90_pct'] - .5
                        and v['instance_99_pct'] >= baseline['instance_99_pct'] - .5]
            detector_choices = [k for k in eligible if '_native_' not in k]
            choice = min(eligible, key=lambda k: tuning[k]['tiles']) if eligible else None
            detector_choice = min(detector_choices, key=lambda k: tuning[k]['tiles']) if detector_choices else None
            write_json(run / 'ridge_tuning_choice.json', dict(selected_policy=choice,
                        selected_detector=detector_choice, tuning_results=tuning,
                        rule=original['recommendation_rule'], before_validation_scoring=True))
            print('Tuning-selected ridge policy:', choice, 'detector:', detector_choice, flush=True)
    results = {s: {k: summarize(v) for k, v in r.items()} for s, r in rows.items()}
    report = dict(results=results, selected_policy=choice, selected_detector=detector_choice,
                  model_weights_updated=False, tuning_only_selection=True,
                  seconds=time.monotonic()-started, source_router_sha256=digest(run / 'native_router.pth'),
                  detector_code_sha256=digest(HERE / 'coherent_proposals.py'),
                  note='Second detector revision prompted by overly broad proposals; parameters selected on 60 tuning files. Same 106 validation frames reused diagnostically. No validation gradient updates.')
    write_json(run / 'ridge_coverage_report.json', report)
    np.savez(run / 'cache/ridge_selections.npz', names=np.array(names), **{k: np.array(v) for k, v in cached.items()})
    import csv
    with (run / 'ridge_coverage_summary.csv').open('w', newline='', encoding='utf8') as handle:
        fields = ['split', 'policy'] + [k for k in next(iter(results['validation'].values())) if k != 'bands']
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
        for s, r in results.items():
            for k, v in r.items():
                writer.writerow(dict(split=s, policy=k, **{a: b for a, b in v.items() if a != 'bands'}))
    print(json.dumps(results['validation'], indent=2), flush=True)


if __name__ == '__main__':
    main()
