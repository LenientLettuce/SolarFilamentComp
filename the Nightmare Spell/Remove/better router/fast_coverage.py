# Exact coverage with sparse foreground coordinates.
import json
import cv2
import numpy as np
from experiment import write_json, summarize
from pipeline import data
from pipeline.evaluate import ground_truth
from MOAB.routing import COORDS
from proposals import PRESETS
from pycocotools import mask as rle

def evaluate(out, manifest, images, labels, old_scores, old_threshold, selected):
    truth = ground_truth(data.load_coco(), selected['names'].tolist())
    ids = {n: i for i, n in enumerate(manifest['files'])}
    slots = {n: i for i, n in enumerate(selected['names'].tolist())}
    legacy = json.loads((out / 'cache/legacy_coords.json').read_text())
    cal = [slots[n] for n in manifest['split']['calibration']]
    cal_labels = labels[[ids[n] for n in manifest['split']['calibration']]]
    thresholds = {}
    for target in (.95, .98, .995):
        thresholds[str(target)] = float(np.quantile(selected['native_scores'][cal][cal_labels],
                                                    1-target, method='lower'))
    write_json(out / 'thresholds.json', dict(thresholds=thresholds,
               selection='Positive occupied-tile recall on 60 calibration files; no validation tuning.'))
    all_rows = {}
    for split in ('tuning', 'calibration', 'validation'):
        rows = {}
        for j, name in enumerate(manifest['split'][split]):
            i, slot = ids[name], slots[name]
            instances = [m for drawing in truth[name] for m in drawing]
            decoded = [rle.decode(m).astype(bool) for m in instances]
            coordinates = [np.nonzero(m) for m in decoded]
            union = np.zeros((2048, 2048), bool)
            for yy, xx in coordinates:
                union[yy, xx] = True
            plans = dict(all_grid=list(COORDS), clahe_seeded=legacy[name],
                         old_router=[COORDS[t] for t in np.flatnonzero(old_scores[i] >= old_threshold)])
            for preset in PRESETS:
                plans['detector_' + preset] = [COORDS[t] for t in np.flatnonzero(selected[preset][slot])]
            for target, threshold in thresholds.items():
                keep = selected['native_scores'][slot] >= threshold
                plans['native_' + target] = [COORDS[t] for t in np.flatnonzero(keep)]
                for preset in PRESETS:
                    plans[preset + '_native_' + target] = [COORDS[t] for t in np.flatnonzero(keep & selected[preset][slot])]
            # Decode each instance once per frame; integral sums avoid repeated full-frame masks.
            area_values = np.array([len(yy) for yy, xx in coordinates], dtype=np.int64)
            integral = cv2.integral(union.astype(np.uint8))
            for policy, coords in plans.items():
                covered = np.zeros((2048, 2048), bool)
                empty = 0
                for y, x in coords:
                    covered[y:y+256, x:x+256] = True
                    empty += int(integral[y+256, x+256] - integral[y, x+256]
                                 - integral[y+256, x] + integral[y, x] == 0)
                fractions = np.array([covered[yy, xx].mean() for yy, xx in coordinates])
                rows.setdefault(policy, []).append(dict(filename=name, tiles=len(coords), empty_tiles=empty,
                                                     fractions=fractions, areas=area_values))
            if (j+1) % 20 == 0 or j+1 == len(manifest['split'][split]):
                print(f'Instance coverage {split} {j+1}/{len(manifest["split"][split])}', flush=True)
        all_rows[split] = rows
    report = dict(metric=manifest['metric'], split_sizes={k: len(v) for k, v in manifest['split'].items()},
                  thresholds=thresholds, results={s: {k: summarize(v) for k, v in rows.items()}
                                                for s, rows in all_rows.items()})
    # Recommend only from tuning images. Avoid declaring a win from reduced coverage.
    tuning = report['results']['tuning']
    baseline = tuning['old_router']
    eligible = [k for k, v in tuning.items() if k != 'all_grid'
                and v['instance_90_pct'] >= baseline['instance_90_pct'] - .5
                and v['instance_99_pct'] >= baseline['instance_99_pct'] - .5]
    recommended = min(eligible, key=lambda k: tuning[k]['tiles'])
    report['recommended_policy'] = recommended
    report['recommendation_rule'] = 'Fewest tuning tiles with 90% and 99% instance coverage within 0.5 percentage points of old router. Calibration thresholds fixed independently.'
    write_json(out / 'coverage_report.json', report)
    import csv
    with (out / 'coverage_summary.csv').open('w', newline='', encoding='utf8') as handle:
        fields = ['split', 'policy'] + [k for k in report['results']['validation']['all_grid'] if k != 'bands']
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
        for split, results in report['results'].items():
            for policy, row in results.items():
                writer.writerow(dict(split=split, policy=policy, **{k: v for k, v in row.items() if k != 'bands'}))
    lines = ['# Better router: instance coverage versus tile count', '',
             'No segmentation models were run; these are tile-footprint coverage metrics, not PQ.', '',
             f'Router training: {report["split_sizes"]["train"]} files; tuning: 60; calibration: 60; final validation: 106. All file-disjoint.', '',
             'Each annotator filament is counted separately. A 90% covered instance has at least 90% of its native mask pixels inside the union of selected tiles. Empty tiles overlap no annotation from any annotator.', '',
             'CLAHE baseline uses the existing seeded planner at its default stride 256, including its centered crops. All other policies use the same 121 overlapping 256px tiles at stride 192. Tile count therefore includes every expert request, including overlaps.', '',
             'Native router cutoffs target 95%, 98%, or 99.5% occupied-tile recall on calibration files; they are not coverage percentages.', '',
             '| Policy | Total tiles | Tiles/frame | â‰¥50% instances | â‰¥90% instances | â‰¥99% instances | Empty tiles |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for policy, row in report['results']['validation'].items():
        lines.append(f'| {policy} | {row["tiles"]} | {row["tiles_per_frame"]:.2f} | {row["instance_50_pct"]:.2f}% | {row["instance_90_pct"]:.2f}% | {row["instance_99_pct"]:.2f}% | {row["empty_tile_pct"]:.2f}% |')
    lines += ['', f'Tuning-selected recommendation: **{recommended}**.', '', report['recommendation_rule'], '',
              'The original router was trained on a larger pool than the new router. Its comparison is still on the same unseen 106 validation files. New expert weights were not loaded. No existing checkpoint or inference default was changed.']
    (out / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf8')
    return report, all_rows
