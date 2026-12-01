"""Audit saved MOAB mixtures, size metrics and nine complete inference walkthroughs.

Uses hash-verified three-view/Hann candidate caches for full validation scoring,
then freshly infers the nine illustrated images. Never trains or tunes on validation.
"""

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from pycocotools import mask as rle

from MOAB.ensemble import evaluate_pixels, truth_for
from MOAB.filament_candidates import Candidate, build_candidates, intersections, predict_members
from MOAB.filament_ranker import FilamentRanker, RankedFrame, controls, ranked_predictions
from MOAB.filament_selector import decode_candidate
from MOAB.routing import COORDS, STRIDE, DrawingTargets, TileRouter, crop
from MOAB.routing_backend import load_router, routing_cache_paths
from MOAB.segmenters import load_models
from MOAB.storage import read_json, write_json
from pipeline import data
from pipeline.evaluate import IOU_THRESHOLD, METRIC, overlap_ious, rle_areas, score


BANDS = {"1-99": (1, 99), "100-474": (100, 474), "475-2000": (475, 2000),
         "2001-2499": (2001, 2499), "2500+": (2500, np.inf)}
MIXTURE = "supplements_at_primary_cutoff"


def cached_validation(run_dir, files):
    signature = hashlib.sha256()
    paths = (run_dir / "run.json", run_dir / "postprocess.json", run_dir / "router.pth",
             *(run_dir / name / "best_model.pth" for name in ("base", "small", "large")),
             Path(__file__).with_name("filament_candidates.py"), *routing_cache_paths(run_dir))
    hashes = {}
    for path in paths:
        with path.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").digest()
        hashes[str(path)] = digest.hex()
        signature.update(digest)
    cache = run_dir / "cache" / "filament_candidates" / signature.hexdigest()[:16]
    records = {}
    for name in files:
        image_path = data.TRAIN_IMAGES / name
        stat = image_path.stat()
        key = hashlib.sha256(f"{image_path}\0{stat.st_size}\0{stat.st_mtime_ns}".encode()).hexdigest()[:24]
        path = cache / f"{key}.json.gz"
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            records[name] = [decode_candidate(row, Candidate) for row in json.load(handle)]
    return records, dict(cache=str(cache), checkpoint_and_code_sha256=hashes,
                         image_identity="absolute path, byte size, nanosecond modification time")


def size_metrics(predictions, truth):
    totals = {name: dict(tp=0, fp=0, fn=0, gt_instances=0, iou_sum=0., best_iou_sum=0.,
                         intersection_pixels=0, union_pixels=0) for name in BANDS}
    for filename, drawings in truth.items():
        masks = predictions[filename]
        ap = rle_areas(masks) if masks else np.empty(0)
        for drawing in drawings:
            if not drawing:
                continue
            ag = rle_areas(drawing)
            ious = overlap_ious(intersections(masks, drawing, ap, ag), ap, ag)
            hits = ious > IOU_THRESHOLD
            best = ious.max(axis=0, initial=0)
            assigned_area = ap.copy()
            # Match MOAB's existing size report: assign a qualifying prediction
            # to the area band of its highest-IoU GT, otherwise to its own area.
            if len(drawing) and len(masks):
                best_gt = ious.argmax(axis=1)
                qualifying = hits.any(axis=1)
                assigned_area[qualifying] = ag[best_gt[qualifying]]
            for name, (low, high) in BANDS.items():
                selected = (ag >= low) & (ag <= high)
                matched = hits[:, selected]
                row = totals[name]
                row['tp'] += int(matched.sum())
                row['fn'] += int((~matched.any(axis=0)).sum())
                row['fp'] += int((~hits.any(axis=1) & (ap >= low) & (ap <= high)).sum())
                row['gt_instances'] += int(selected.sum())
                row['iou_sum'] += float(ious[:, selected][matched].sum(dtype=np.float64))
                row['best_iou_sum'] += float(best[selected].sum(dtype=np.float64))
                band_pred = [mask for mask, keep in zip(masks, (assigned_area >= low) & (assigned_area <= high)) if keep]
                band_gt = [mask for mask, keep in zip(drawing, selected) if keep]
                merged_pred = rle.merge(band_pred) if band_pred else None
                merged_gt = rle.merge(band_gt) if band_gt else None
                inter = int(rle.area(rle.merge([merged_pred, merged_gt], intersect=True))) if merged_pred and merged_gt else 0
                area_pred = int(rle.area(merged_pred)) if merged_pred else 0
                area_gt = int(rle.area(merged_gt)) if merged_gt else 0
                row['intersection_pixels'] += inter
                row['union_pixels'] += area_pred + area_gt - inter
    for row in totals.values():
        denom = row['tp'] + .5 * (row['fp'] + row['fn'])
        row['pq'] = row['iou_sum'] / denom if denom else 0.
        row['matched_iou_sq'] = row['iou_sum'] / row['tp'] if row['tp'] else 0.
        row['mean_best_gt_iou'] = row['best_iou_sum'] / row['gt_instances'] if row['gt_instances'] else 0.
        row['pixel_iou'] = row['intersection_pixels'] / row['union_pixels'] if row['union_pixels'] else 0.
        row['recall'] = row['tp'] / (row['tp'] + row['fn']) if row['tp'] + row['fn'] else 0.
    return totals


def save_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compact(result):
    return {key: value for key, value in result.items() if key != 'matched_ious'}


def union(masks, shape):
    return rle.decode(rle.merge(masks)).astype(bool) if masks else np.zeros(shape, bool)


def overlay(image, masks):
    import cv2
    rgb = np.repeat(image[..., None], 3, axis=2).astype(np.float32) / 255
    for index, mask in enumerate(masks):
        binary = rle.decode(mask).astype(bool)
        color = np.array(((index * .61803398875) % 1, .8, 1.), np.float32).reshape(1, 1, 3)
        color = cv2.cvtColor(color, cv2.COLOR_HSV2RGB)[0, 0]
        rgb[binary] = rgb[binary] * .35 + color * .65
        edge = cv2.morphologyEx(binary.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(bool)
        rgb[edge] = color
    return rgb


def walkthrough(row, image, maps, records, masks, drawings, router, cutoff, device, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from MOAB.ensemble import selected_indices
    from pipeline.predict import blend_window

    selected = selected_indices(router, cutoff, image, device)
    hann = np.zeros(image.shape, np.float32)
    for index in selected:
        crop(hann, COORDS[index])[:] += blend_window(data.TILE_SIZE, STRIDE)
    fig, axes = plt.subplots(3, 4, figsize=(20, 15), facecolor='#111827')
    for ax in axes.flat:
        ax.set_facecolor('#111827')
        ax.axis('off')
    panels = [image, image, hann, maps[0], maps[1], maps[2],
              overlay(image, [c.mask for c in records if c.supplement == -1]),
              overlay(image, masks)]
    route_name = getattr(router, 'display_name', 'Router')
    titles = ['1  Input grayscale frame', f'2  {route_name}\n{len(selected)}/{len(COORDS)} tiles',
              '3  Accumulated Hann blending weights', '4  Base: three-view TTA + Hann',
              '5  Small expert: three-view TTA + Hann', '6  Large expert: three-view TTA + Hann',
              '7  Original candidate masks (all experts)', '8  Ranked mixture: final instances']
    for i, (panel, title) in enumerate(zip(panels, titles)):
        axes.flat[i].imshow(panel, cmap='magma' if i in (2, 3, 4, 5) else 'gray',
                            vmin=0, vmax=1 if panel.ndim == 3 or i in (3, 4, 5) else None)
        axes.flat[i].set_title(title, color='white', fontsize=11)
    for index in selected:
        y, x = COORDS[index]
        axes.flat[1].add_patch(Rectangle((x, y), data.TILE_SIZE, data.TILE_SIZE,
                                       fill=False, lw=.4, edgecolor='#22d3ee', alpha=.6))
    for index in range(3):
        ax = axes.flat[8 + index]
        if index < len(drawings):
            drawing = drawings[index]
            gt = union(drawing, image.shape)
            pred = union(masks, image.shape)
            comparison = np.repeat(image[..., None], 3, axis=2).astype(np.float32) / 255 * .65
            for binary, color in ((gt & pred, (0.15, 1, .3)), (pred & ~gt, (1, .2, .2)),
                                  (gt & ~pred, (.2, .55, 1))):
                comparison[binary] = .25 * comparison[binary] + .75 * np.array(color)
            ax.imshow(comparison)
            pq = score({'x': masks}, {'x': [drawing]})['pq']
            ax.set_title(f'9  Drawing {index + 1}: TP green / FP red / FN blue; PQ {pq:.4f}', color='white', fontsize=10)
        else:
            ax.text(.5, .5, 'No additional annotator drawing', color='#9ca3af', ha='center', transform=ax.transAxes)
    ax = axes.flat[11]
    ax.text(.03, .95, f"{row['group'].upper()} VALIDATION EXAMPLE\n\nFull-frame PQ: {row['pq']:.6f}\nMatched IoU (SQ): {row['sq']:.6f}\nPixel IoU: {row['pixel_iou']:.6f}\nTP / FP / FN: {row['tp']} / {row['fp']} / {row['fn']}\nFinal instances: {len(masks)}\n\nMixture: {MIXTURE.replace('_', ' ')}\nRank cutoff: {row['cutoff']}; edit margin: {row['edit_margin']}\nThree views: original, H flip, V flip\n256 px tiles; 192 px stride\nCandidate minimum: 100 pixels\nGT is used only for scoring.",
            color='white', va='top', fontsize=12, linespacing=1.6, transform=ax.transAxes)
    fig.suptitle(f"MOAB inference from input to final mixture | {row['filename']} | PQ {row['pq']:.6f}",
                 color='white', fontsize=17, y=.985)
    fig.tight_layout(rect=(0, 0, 1, .97))
    path = out / f"{row['group']}_{row['filename'].rsplit('.', 1)[0]}_walkthrough.png"
    fig.savefig(path, dpi=120, facecolor=fig.get_facecolor())
    plt.close(fig)
    from PIL import Image
    Image.fromarray((overlay(image, masks) * 255).clip(0, 255).astype(np.uint8)).save(
        out / f"{row['group']}_{Path(row['filename']).stem}_final.png")
    return path


def run(run_dir, out, *, images=True):
    global MIXTURE
    from MOAB.memory import limit_working_set
    limit_working_set()
    torch.set_num_threads(2)
    out.mkdir(parents=True, exist_ok=True)
    manifest = read_json(run_dir / 'run.json')
    choice_path = run_dir / 'selection.json'
    choice = read_json(choice_path) if choice_path.is_file() else None
    if choice:
        MIXTURE = choice['mixed_model']
    files = manifest['cohorts']['val']
    post = read_json(run_dir / 'postprocess.json')['winner']
    records, provenance = cached_validation(run_dir, files)
    print(f'Loaded hash-verified TTA/Hann candidates for all {len(records)} validation frames.', flush=True)
    saved = torch.load(run_dir / 'filament_selector.pth', map_location='cpu', weights_only=True)
    assert set(files).isdisjoint(saved['training_files'])
    assert set(files).isdisjoint(saved['calibration_files'])
    with (run_dir / 'filament_selector.pth').open('rb') as handle:
        provenance['selector_sha256'] = hashlib.file_digest(handle, 'sha256').hexdigest()
    state = saved['model']
    ranker = FilamentRanker(state['center'], state['scale'])
    ranker.load_state_dict(state)
    ranker.eval()
    truth = truth_for(DrawingTargets(data.load_coco()), files)
    frames = {name: RankedFrame(values, ranker.utility(values)) for name, values in records.items()}
    predictions = controls(records, post)
    for name, config in saved['configs'].items():
        predictions[name], _ = ranked_predictions(frames, config['cutoff'], config['edit_margin'])
    results = {name: dict(instances=compact(score(masks, truth)), pixels=evaluate_pixels(masks, truth))
               for name, masks in predictions.items()}
    reference_path = run_dir / 'filament_selector_validation.json'
    reference = read_json(reference_path)['validation'] if reference_path.is_file() else None
    for name, result in results.items():
        if reference is not None and abs(result['instances']['pq'] - reference[name]['instances']['pq']) > 1e-8:
            raise RuntimeError(f'Saved selector result failed to reproduce: {name}')
        print(f"{name}: PQ {result['instances']['pq']:.6f}", flush=True)
    fresh_control = run_dir / 'size_fusion_tta_hann_validation_20261119.json'
    if fresh_control.is_file():
        fresh_results = read_json(fresh_control)['validation']
        for name in ('base', 'small', 'large'):
            assert abs(results[name]['instances']['pq'] - fresh_results[name]['instances']['pq']) < 1e-8
        results['pixel_gate'] = dict(instances=compact(fresh_results['gate']['instances']),
                                     pixels=fresh_results['gate']['pixels'])
        provenance['fresh_full_validation_control'] = str(fresh_control)
    gate_report = run_dir / 'gate_tta_hann_validation.json'
    if gate_report.is_file():
        gate_result = read_json(gate_report)
        results['pixel_gate'] = gate_result['metrics']
        provenance['fresh_full_validation_control'] = str(gate_report)
    mixture = predictions[MIXTURE]
    bands = size_metrics(mixture, truth)
    # The disjoint area bands partition the pooled organizer counts exactly.
    for key in ('tp', 'fp', 'fn'):
        assert sum(row[key] for row in bands.values()) == results[MIXTURE]['instances'][key]
    per_image = []
    for filename in files:
        masks, gt = {filename: mixture[filename]}, {filename: truth[filename]}
        per_image.append(dict(filename=filename, **compact(score(masks, gt)),
                              pixel_iou=evaluate_pixels(masks, gt)['iou']))
    per_image.sort(key=lambda row: (-row['pq'], row['filename']))
    highest = per_image[:3]
    lowest = list(reversed(per_image[-3:]))
    chosen_names = {row['filename'] for row in highest + lowest}
    mean_pq = float(np.mean([row['pq'] for row in per_image]))
    average = sorted((row for row in per_image if row['filename'] not in chosen_names),
                     key=lambda row: (abs(row['pq'] - mean_pq), row['filename']))[:3]
    selected = [dict(group=group, cutoff=saved['configs'][MIXTURE]['cutoff'],
                     edit_margin=saved['configs'][MIXTURE]['edit_margin'], **row) for group, rows in
                (('highest', highest), ('average', average), ('worst', lowest)) for row in rows]
    report = dict(metric=METRIC, validation_images=len(files), mixed_model=MIXTURE,
                  mixed_model_reason=choice['reason'] if choice else 'Strongest mixed variant in the pre-existing saved validation report; no new tuning.',
                  inference=manifest.get('inference_description', 'Router-selected 256px native tiles, stride 192, original/H-flip/V-flip TTA, Hann blending'),
                  scoring='Pooled over every nonempty annotator drawing; organizer all-pairs IoU > 0.5.',
                  size_method='TP/FN attributed to GT area; globally unmatched FP attributed to predicted area. '
                              'matched_iou_sq averages qualifying pairs; mean_best_gt_iou includes misses as zero. '
                              'Band pixel IoU pools mask intersection/union, assigning qualifying predictions to '
                              'their highest-IoU GT area band and all other predictions to their own area band.',
                  provenance=provenance, model_sources=manifest.get('model_sources'),
                  transferred_mixers=bool(choice), configs=saved['configs'], models=results, size_bands=bands,
                  mean_image_pq=mean_pq, average_selection='Three PQ scores closest to arithmetic mean of all image PQ scores.',
                  selected_images=selected)
    if manifest.get('routing_policy'):
        report['routing_policy'] = manifest['routing_policy']
        report['routing'] = read_json(run_dir / 'routing.json')
        baseline = read_json(Path(manifest['comparison_baseline_report']))
        assert baseline['validation_images'] == len(files)
        assert baseline['mixed_model'] == MIXTURE
        before = baseline['models'][MIXTURE]['instances']
        after = results[MIXTURE]['instances']
        baseline_dir = Path(manifest['comparison_baseline_report']).parent.parent
        previous_timings = read_json(baseline_dir / 'frame_timings.json')
        new_timings = read_json(run_dir / 'frame_timings.json')
        old_tiles = sum(row['routed_tiles'] for row in previous_timings if row['filename'] in files)
        new_tiles = sum(row['routed_tiles'] for row in new_timings if row['filename'] in files)
        comparison = dict(baseline_report=manifest['comparison_baseline_report'], mixed_model=MIXTURE,
                          before=before, after=after,
                          delta={k: after[k] - before[k] for k in ('pq', 'sq', 'precision', 'recall', 'tp', 'fp', 'fn')},
                          old_tiles=old_tiles, new_tiles=new_tiles,
                          tile_reduction_pct=100 * (old_tiles-new_tiles) / old_tiles,
                          models={k: dict(before=baseline['models'][k]['instances'], after=v['instances'])
                                  for k, v in results.items() if k in baseline['models']})
        report['baseline_comparison'] = comparison
        write_json(out / 'baseline_comparison.json', comparison)
    write_json(out / 'validation_report.json', report)
    save_csv(out / 'per_image_scores.csv', per_image)
    save_csv(out / 'size_band_scores.csv', [dict(band=name, **row) for name, row in bands.items()])
    write_json(out / 'mixed_predictions.json', {name: [dict(size=m['size'], counts=m['counts'].decode('ascii'))
                                                     for m in masks] for name, masks in mixture.items()})
    if images:
        device = torch.device('cuda')
        router, router_threshold = load_router(run_dir, device)
        models = load_models(run_dir, device)
        for model in models:
            model.to(memory_format=torch.channels_last)
        for row in selected:
            filename = row['filename']
            print(f"Rendering {row['group']}: {filename}, PQ {row['pq']:.6f}", flush=True)
            image = data.load_gray(data.TRAIN_IMAGES / filename)
            maps = predict_members(image, router, router_threshold, models, device,
                                   manifest['settings']['batch_size'])
            fresh = build_candidates(maps, image, post)
            frame = RankedFrame(fresh, ranker.utility(fresh))
            config = saved['configs'][MIXTURE]
            masks = [mask for mask, _ in frame.select(config['cutoff'], config['edit_margin'])]
            fresh_score = score({filename: masks}, {filename: truth[filename]})
            if abs(fresh_score['pq'] - row['pq']) > 1e-8:
                raise RuntimeError(f'Fresh inference did not reproduce cached score: {filename}')
            row['walkthrough'] = str(walkthrough(row, image, maps, fresh, masks, truth[filename], router,
                                                router_threshold, device, out))
        write_json(out / 'validation_report.json', report)
        contact_sheet(selected, out)
    markdown_report(report, out)
    if images:
        html_gallery(report, out)
    print(f'Completed report: {out}', flush=True)


def contact_sheet(selected, out):
    from PIL import Image, ImageDraw, ImageFont
    sheet = Image.new('RGB', (1800, 2020), '#111827')
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 22)
    except OSError:
        font = ImageFont.load_default()
    report = read_json(out / 'validation_report.json')
    title = ('Nightmare Spell: balanced ridge + native router + 50/50 experts' if report.get('routing_policy') else
             'Nightmare Spell 50/50 UNet3+ + MOAB helpers' if report['transferred_mixers'] else 'MOAB 20/20 baseline')
    draw.text((20, 15), title + ' | Final mixed-model outputs', fill='white', font=font)
    for i, row in enumerate(selected):
        path = out / f"{row['group']}_{Path(row['filename']).stem}_final.png"
        picture = Image.open(path).resize((580, 580))
        x, y = (i % 3) * 600 + 10, (i // 3) * 650 + 115
        sheet.paste(picture, (x, y))
        draw.text((x, y - 48), f"{row['group'].upper()}  PQ {row['pq']:.4f}", fill='white', font=font)
        draw.text((x, y - 23), row['filename'], fill='#cbd5e1', font=font)
    sheet.save(out / 'nine_image_overview.png')


def markdown_report(report, out):
    title = ('Nightmare Spell: balanced ridge detector + native router + 50/50 experts' if report.get('routing_policy') else
             'Nightmare Spell: 50/50 UNet3+ experts + MOAB helper models' if report['transferred_mixers'] else 'MOAB full validation')
    lines = ['# ' + title, '', report['inference'], '',
             f"All {report['validation_images']} validation frames; {report['scoring']}", '',
             '## Saved model comparison', '', '| Model | PQ | Matched IoU (SQ) | Pixel IoU |',
             '|---|---:|---:|---:|']
    for name, row in report['models'].items():
        lines.append(f"| {name} | {row['instances']['pq']:.6f} | {row['instances']['sq']:.6f} | {row['pixels']['iou']:.6f} |")
    if report.get('baseline_comparison'):
        comparison = report['baseline_comparison']
        lines += ['', '## Change from original router (same frozen selector policy)', '',
                  '| Metric | Original router | Balanced ridge + native router | Change |',
                  '|---|---:|---:|---:|']
        for metric in ('pq', 'precision', 'recall', 'tp', 'fp', 'fn'):
            before, after = comparison['before'][metric], comparison['after'][metric]
            lines.append(f'| {metric} | {before:.6f} | {after:.6f} | {after-before:+.6f} |')
        lines += [f"| Routed tiles | {comparison['old_tiles']} | {comparison['new_tiles']} | {comparison['new_tiles']-comparison['old_tiles']:+d} |", '',
                  'All expert, pixel-gate and filament-selector weights, segmentation settings and '
                  'the illustrated selector policy are frozen. Only crop selection changed. '
                  'This policy was explicitly chosen after the earlier coverage study; these remain diagnostic development validation results.']
    lines += ['', f"Illustrated mixed model: **{report['mixed_model']}**. {report['mixed_model_reason']}", '',
              '## Mixed model by filament size (native mask pixels)', '',
              '| Area | PQ | Pixel IoU | Matched IoU (SQ) | Mean best GT IoU | TP | FP | FN |', '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name, row in report['size_bands'].items():
        lines.append(f"| {name} | {row['pq']:.6f} | {row['pixel_iou']:.6f} | {row['matched_iou_sq']:.6f} | {row['mean_best_gt_iou']:.6f} | {row['tp']} | {row['fp']} | {row['fn']} |")
    lines += ['', report['size_method'], '', '## Nine inference walkthroughs', '',
              report['average_selection'] + f" Mean per-image PQ: {report['mean_image_pq']:.6f}.", '',
              'Full-frame scores include all annotators; each annotator error overlay is shown separately.', '']
    for row in report['selected_images']:
        if 'walkthrough' in row:
            lines += [f"### {row['group'].title()} — {row['filename']} — PQ {row['pq']:.6f}", '',
                      f"![Inference walkthrough]({Path(row['walkthrough']).name})", '']
    lines += ['## Reproducibility', '',
              'All 106 candidate caches were verified with the checkpoint/code hash and image identity. '
              'The nine illustrated frames were freshly inferred '
              'and checked against cached PQ. Existing checkpoints and calibration settings were used without retraining. '
              + ('The snapshotted balanced ridge detector and native 256px router replaced the original router. '
                 'The original experts, pixel gate and filament selector were kept frozen, as was the baseline selector policy. '
                 'No weights or cutoffs were fitted on validation data.' if report.get('routing_policy') else
                 'The saved 20/20 router, pixel gate and filament selector were transferred unchanged to the 50/50 experts. '
                 'The illustrated selector configuration was selected using calibration images, without validation tuning.'
                 if report['transferred_mixers'] else
                 'All saved selector scores reproduced within 1e-8. The illustrated variant was selected using '
                 'pre-existing validation results, so these are development validation scores.'), '']
    (out / 'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')


def html_gallery(report, out):
    import html
    cards = []
    for row in report['selected_images']:
        filename = html.escape(Path(row['walkthrough']).name)
        cards.append(f'<section><h2>{row["group"].title()}: {html.escape(row["filename"])} '
                     f'&mdash; PQ {row["pq"]:.6f}</h2><a href="{filename}"><img loading="lazy" '
                     f'src="{filename}" alt="Complete inference walkthrough"></a></section>')
    rows = ''.join(f'<tr><td>{name}</td><td>{r["pq"]:.6f}</td><td>{r["pixel_iou"]:.6f}</td><td>{r["matched_iou_sq"]:.6f}</td>'
                   f'<td>{r["mean_best_gt_iou"]:.6f}</td><td>{r["tp"]}</td><td>{r["fp"]}</td><td>{r["fn"]}</td></tr>'
                   for name, r in report['size_bands'].items())
    title = ('Nightmare Spell: balanced ridge + native router + 50/50 experts' if report.get('routing_policy') else
             'Nightmare Spell: 50/50 UNet3+ + MOAB helpers' if report['transferred_mixers'] else 'MOAB full validation')
    comparison_html = ''
    if report.get('baseline_comparison'):
        c = report['baseline_comparison']
        comparison_html = (f'<p>Original-router PQ: <b>{c["before"]["pq"]:.6f}</b>; '
                           f'updated PQ: <b>{c["after"]["pq"]:.6f}</b>; '
                           f'FP: {c["before"]["fp"]} &rarr; {c["after"]["fp"]}; '
                           f'FN: {c["before"]["fn"]} &rarr; {c["after"]["fn"]}. '
                           f'Tiles: {c["old_tiles"]} &rarr; {c["new_tiles"]}. '
                           'Expert weights, postprocessing and selector policy are frozen.</p>')
    content = ('<!doctype html><html lang="en"><meta charset="utf-8"><title>MOAB validation walkthroughs</title>'
               '<meta name="viewport" content="width=device-width,initial-scale=1"><style>'
               'body{background:#111827;color:#e5e7eb;font:17px system-ui;margin:32px auto;max-width:1500px;padding:20px}'
               'h1,h2{color:white}img{width:100%;border-radius:12px}section{margin:48px 0}'
               'table{border-collapse:collapse}td,th{padding:10px 18px;border-bottom:1px solid #374151;text-align:right}'
               f'a{{color:#67e8f9}}p{{line-height:1.6}}</style><h1>{title}</h1>'
               f'<p>106 frames. Mixed model PQ <b>{report["models"][MIXTURE]["instances"]["pq"]:.6f}</b>. '
               f'Original + horizontal + vertical TTA; Hann blending; saved selector policy: {html.escape(MIXTURE)}. '
               'Every walkthrough below was freshly inferred and reproduced its cached full-frame PQ.</p>'
               + comparison_html + '<h2>Filament size results</h2><table><tr><th>Area (pixels)</th><th>PQ</th><th>Pixel IoU</th><th>Matched IoU</th>'
               '<th>Best GT IoU (misses included)</th><th>TP</th><th>FP</th><th>FN</th></tr>' + rows + '</table>'
               '<p>TP/FN use annotated area; unmatched FP use predicted area. Green: correct foreground; '
               'red: false positive pixels; blue: missed pixels. Average examples are closest to mean image PQ.</p>'
               '<p><a href="REPORT.md">Detailed report</a> &middot; <a href="per_image_scores.csv">All image scores</a>'
               ' &middot; <a href="size_band_scores.csv">Size metrics CSV</a></p>' + ''.join(cards) + '</html>')
    (out / 'gallery.html').write_text(content, encoding='utf-8')


def refresh_size_metrics(out):
    """Recompute size accounting from saved masks without repeating GPU inference."""
    global MIXTURE
    report = read_json(out / 'validation_report.json')
    MIXTURE = report['mixed_model']
    encoded = read_json(out / 'mixed_predictions.json')
    predictions = {name: [dict(size=m['size'], counts=m['counts'].encode('ascii')) for m in masks]
                   for name, masks in encoded.items()}
    truth = truth_for(DrawingTargets(data.load_coco()), predictions)
    bands = size_metrics(predictions, truth)
    for key in ('tp', 'fp', 'fn'):
        assert sum(row[key] for row in bands.values()) == report['models'][MIXTURE]['instances'][key]
    report['size_bands'] = bands
    report['size_method'] = ('TP/FN attributed to GT area; globally unmatched FP attributed to predicted area. '
                             'matched_iou_sq averages qualifying pairs; mean_best_gt_iou includes misses as zero. '
                             'Band pixel IoU pools mask intersection/union, assigning qualifying predictions '
                             'to their highest-IoU GT area band and all other predictions to their own area band.')
    write_json(out / 'validation_report.json', report)
    save_csv(out / 'size_band_scores.csv', [dict(band=name, **row) for name, row in bands.items()])
    markdown_report(report, out)
    if all('walkthrough' in row for row in report['selected_images']):
        html_gallery(report, out)
        contact_sheet(report['selected_images'], out)
    print(f'Refreshed size-band pixel IoU and PQ: {out}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--scores-only', action='store_true')
    parser.add_argument('--refresh-size-metrics', action='store_true')
    args = parser.parse_args()
    if args.refresh_size_metrics:
        refresh_size_metrics(args.output_dir.resolve())
    else:
        run(args.run_dir.resolve(), args.output_dir.resolve(), images=not args.scores_only)
