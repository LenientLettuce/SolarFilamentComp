"""Isolated proposal/router coverage experiment. Does not run any segmenter.

Run from the repository root:
  .venv/Scripts/python.exe -u "the Nightmare Spell/better router/experiment.py"
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from pycocotools import mask as rle

from pipeline import data
from pipeline.predict import inference_tile_coords
from pipeline.evaluate import ground_truth
from MOAB.routing import COORDS, DrawingTargets, TileRouter, tile_scores
from proposals import PRESETS, response_map, proposal_mask, tile_candidates
from router import NativeRouter, scores

HERE = Path(__file__).resolve().parent
SOURCE = ROOT / 'the Nightmare Spell/MOAB_50_50_validation_20261119'


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf8')
    temporary.replace(path)


def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def make_manifest(args):
    source = json.loads((SOURCE / 'run.json').read_text())
    train_pool = sorted(set(source['cohorts']['experts'] + source['cohorts']['gate']
                            + source['cohorts']['calibration']))
    shuffled = np.random.default_rng(args.seed).permutation(train_pool).tolist()
    split = dict(tuning=sorted(shuffled[:60]), calibration=sorted(shuffled[60:120]),
                 train=sorted(shuffled[120:]), validation=sorted(source['cohorts']['val']))
    groups = [set(v) for v in split.values()]
    assert all(not groups[i] & groups[j] for i in range(4) for j in range(i))
    files = sorted(set().union(*groups))
    identity = [(name, (data.TRAIN_IMAGES / name).stat().st_size,
                 (data.TRAIN_IMAGES / name).stat().st_mtime_ns) for name in files]
    return dict(version=1, split=split, files=files, seed=args.seed, epochs=args.epochs,
                tiles_per_frame=20, tile=256, stride=192, native_shape=[2048, 2048],
                inputs_sha256=hashlib.sha256(json.dumps(identity).encode()).hexdigest(),
                annotation_sha256=digest(data.ANNOTATION_PATH),
                source_router_sha256=digest(SOURCE / 'router.pth'),
                code_sha256={p.name: digest(p) for p in (HERE / 'experiment.py', HERE / 'router.py', HERE / 'proposals.py')},
                metric='Each annotator instance separately; covered pixels / full instance area. '
                       'Coverage is union of full native tile footprints; no segmenter or PQ.')


def prepare(out, manifest, targets, device):
    cache = out / 'cache'
    cache.mkdir(exist_ok=True)
    names = manifest['files']
    complete = cache / 'complete.json'
    if complete.exists():
        return
    images = np.lib.format.open_memmap(cache / 'images.npy', mode='w+', dtype=np.uint8,
                                       shape=(len(names), 2048, 2048))
    heat = np.lib.format.open_memmap(cache / 'heat.npy', mode='w+', dtype=np.uint8,
                                     shape=(len(names), 128, 128))
    occupied, old = [], []
    saved = torch.load(SOURCE / 'router.pth', map_location=device, weights_only=True)
    legacy = TileRouter().to(device).eval()
    legacy.load_state_dict(saved['model'])
    for i, name in enumerate(names):
        image = data.load_gray(data.TRAIN_IMAGES / name)
        union = np.logical_or.reduce(targets.masks(name))
        images[i] = image
        heat[i] = union.reshape(128, 16, 128, 16).max((1, 3))
        occupied.append([union[y:y+256, x:x+256].any() for y, x in COORDS])
        old.append(tile_scores(legacy, image, device))
        if (i+1) % 25 == 0 or i+1 == len(names):
            images.flush(); heat.flush()
            print(f'Prepared raw tiles/targets {i+1}/{len(names)}', flush=True)
    np.savez(cache / 'labels.npz', occupied=np.array(occupied), old_scores=np.array(old),
             old_threshold=saved['threshold'])
    write_json(complete, dict(files=names))


def average_precision(labels, probabilities):
    order = np.argsort(-probabilities, kind='stable')
    positive = labels[order].astype(float)
    return float(((positive.cumsum() / np.arange(1, len(positive)+1)) * positive).sum()
                 / max(1, positive.sum()))


def train(out, manifest, images, heat, labels, old_scores, device):
    checkpoint = out / 'native_router.pth'
    model = NativeRouter().to(device)
    if checkpoint.exists():
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True)['model'])
        return model.eval()
    index = {name: i for i, name in enumerate(manifest['files'])}
    training = [index[n] for n in manifest['split']['train']]
    tuning = [index[n] for n in manifest['split']['tuning']]
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, manifest['epochs'], eta_min=.0001)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == 'cuda')
    rng = np.random.default_rng(manifest['seed'])
    best = -1
    history = []
    for epoch in range(manifest['epochs']):
        started = time.monotonic()
        samples = []
        for frame in training:
            positive = np.flatnonzero(labels[frame])
            hard = np.flatnonzero(~labels[frame] & (old_scores[frame] >= .09))
            other = np.flatnonzero(~labels[frame])
            for pool, count in ((positive, 8), (hard, 8), (other, 4)):
                if len(pool):
                    samples.extend((frame, int(tile)) for tile in rng.choice(pool, min(count, len(pool)), replace=False))
        rng.shuffle(samples)
        model.train()
        loss_sum = batches = 0
        for offset in range(0, len(samples), 32):
            batch = samples[offset:offset+32]
            pixels = np.stack([images[f, y:y+256, x:x+256]
                               for f, t in batch for y, x in [COORDS[t]]])
            spatial = np.stack([heat[f, y//16:y//16+16, x//16:x//16+16]
                                for f, t in batch for y, x in [COORDS[t]]])
            expected = torch.tensor([labels[f, t] for f, t in batch], device=device, dtype=torch.float32)
            pixels = torch.from_numpy(pixels).to(device, dtype=torch.float32).unsqueeze(1) / 255
            spatial = torch.from_numpy(spatial.copy()).to(device, dtype=torch.float32).unsqueeze(1)
            # Batch-wide dihedral augmentation preserves exact tile/target alignment.
            k = int(rng.integers(4))
            pixels, spatial = pixels.rot90(k, (-2, -1)), spatial.rot90(k, (-2, -1))
            if rng.random() < .5:
                pixels, spatial = pixels.flip(-1), spatial.flip(-1)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=device.type == 'cuda'):
                logits, local = model(pixels, return_spatial=True)
                classification = F.binary_cross_entropy_with_logits(logits, expected)
                localization = F.binary_cross_entropy_with_logits(local, spatial,
                                       pos_weight=torch.tensor(5., device=device))
                loss = classification + .2 * localization
            scaler.scale(loss).backward()
            scaler.step(optimizer); scaler.update()
            loss_sum += float(loss.detach()); batches += 1
        scheduler.step()
        model.eval()
        predicted = np.concatenate([scores(model, images[i], COORDS, device) for i in tuning])
        ap = average_precision(labels[tuning].ravel(), predicted)
        row = dict(epoch=epoch+1, loss=loss_sum/batches, tuning_tile_ap=ap,
                   seconds=time.monotonic()-started, sampled_tiles=len(samples))
        history.append(row)
        print(f'Router {row}', flush=True)
        if ap > best:
            best = ap
            torch.save(dict(model=model.state_dict(), epoch=epoch+1, tuning_tile_ap=ap,
                            manifest_sha256=digest(out / 'manifest.json')), checkpoint)
        write_json(out / 'training_history.json', history)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True)['model'])
    return model.eval()


def selections(out, manifest, images, model, device):
    path = out / 'cache' / 'selections.npz'
    if path.exists():
        return dict(np.load(path))
    ids = {name: i for i, name in enumerate(manifest['files'])}
    names = sum((manifest['split'][s] for s in ('tuning', 'calibration', 'validation')), [])
    native, legacy, proposals = [], [], {k: [] for k in PRESETS}
    # Baseline is the actual CLAHE grid+seed crop planner, at its default stride.
    # Save its arbitrary coordinates as JSON instead of forcing them onto our grid.
    legacy_coords = {}
    for j, name in enumerate(names):
        image = np.asarray(images[ids[name]])
        native.append(scores(model, image, COORDS, device))
        response = response_map(image)
        for preset, config in PRESETS.items():
            proposals[preset].append(tile_candidates(proposal_mask(response, config), COORDS))
        coords = inference_tile_coords(image)
        legacy_coords[name] = coords
        legacy.append(len(coords))
        if (j+1) % 10 == 0 or j+1 == len(names):
            print(f'Proposal/router comparison {j+1}/{len(names)}', flush=True)
    result = dict(names=np.array(names), native_scores=np.array(native),
                  **{k: np.array(v) for k, v in proposals.items()})
    write_json(out / 'cache/legacy_coords.json', legacy_coords)
    np.savez(path, **result)
    return result


def coverage(coords, instances):
    covered = np.zeros((2048, 2048), bool)
    for y, x in coords:
        covered[y:y+256, x:x+256] = True
    fractions, areas = [], []
    for mask in instances:
        decoded = rle.decode(mask).astype(bool)
        area = int(decoded.sum())
        if area:
            fractions.append(float(covered[decoded].mean()))
            areas.append(area)
    return np.array(fractions), np.array(areas)


def summarize(rows):
    fractions = np.concatenate([r['fractions'] for r in rows])
    areas = np.concatenate([r['areas'] for r in rows])
    count = sum(r['tiles'] for r in rows)
    result = dict(frames=len(rows), tiles=count, tiles_per_frame=count/len(rows), instances=len(areas),
                  instance_any_pct=float((fractions > 0).mean()*100),
                  instance_50_pct=float((fractions >= .5).mean()*100),
                  instance_90_pct=float((fractions >= .9).mean()*100),
                  instance_99_pct=float((fractions >= .99).mean()*100),
                  area_coverage_pct=float(np.average(fractions, weights=areas)*100),
                  empty_tiles=sum(r['empty_tiles'] for r in rows))
    result['empty_tile_pct'] = 100 * result['empty_tiles']/max(1, count)
    result['bands'] = {}
    for name, low, high in (('1-474', 1, 475), ('475-2000', 475, 2001), ('2001+', 2001, np.inf)):
        selected = (areas >= low) & (areas < high)
        result['bands'][name] = dict(instances=int(selected.sum()),
            instance_90_pct=float((fractions[selected] >= .9).mean()*100) if selected.any() else None)
    return result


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
            union = np.zeros((2048, 2048), bool)
            for mask in instances:
                union |= rle.decode(mask).astype(bool)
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
            decoded = [rle.decode(m).astype(bool) for m in instances]
            area_values = np.array([m.sum() for m in decoded], dtype=np.int64)
            integral = cv2.integral(union.astype(np.uint8))
            for policy, coords in plans.items():
                covered = np.zeros((2048, 2048), bool)
                empty = 0
                for y, x in coords:
                    covered[y:y+256, x:x+256] = True
                    empty += int(integral[y+256, x+256] - integral[y, x+256]
                                 - integral[y+256, x] + integral[y, x] == 0)
                fractions = np.array([covered[m].mean() for m in decoded])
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
             '| Policy | Total tiles | Tiles/frame | ≥50% instances | ≥90% instances | ≥99% instances | Empty tiles |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for policy, row in report['results']['validation'].items():
        lines.append(f'| {policy} | {row["tiles"]} | {row["tiles_per_frame"]:.2f} | {row["instance_50_pct"]:.2f}% | {row["instance_90_pct"]:.2f}% | {row["instance_99_pct"]:.2f}% | {row["empty_tile_pct"]:.2f}% |')
    lines += ['', f'Tuning-selected recommendation: **{recommended}**.', '', report['recommendation_rule'], '',
              'The original router was trained on a larger pool than the new router. Its comparison is still on the same unseen 106 validation files. New expert weights were not loaded. No existing checkpoint or inference default was changed.']
    (out / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf8')
    return report, all_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--seed', type=int, default=20261119)
    parser.add_argument('--out', type=Path, default=HERE / 'run_001')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2); cv2.setNumThreads(2)
    torch.manual_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device {device}; native 256px router; no segmenter inference', flush=True)
    manifest = make_manifest(args)
    path = args.out / 'manifest.json'
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError('Inputs/code/settings changed; use a fresh --out directory.')
    write_json(path, manifest)
    targets = DrawingTargets(data.load_coco())
    prepare(args.out, manifest, targets, device)
    cache = args.out / 'cache'
    images = np.load(cache / 'images.npy', mmap_mode='r')
    heat = np.load(cache / 'heat.npy', mmap_mode='r')
    cached = np.load(cache / 'labels.npz')
    model = train(args.out, manifest, images, heat, cached['occupied'], cached['old_scores'], device)
    chosen = selections(args.out, manifest, images, model, device)
    report, _ = evaluate(args.out, manifest, images, cached['occupied'], cached['old_scores'],
                         float(cached['old_threshold']), chosen)
    print(json.dumps(report['results']['validation'], indent=2), flush=True)
    print(f'Wrote {args.out / "REPORT.md"}', flush=True)


if __name__ == '__main__':
    main()
