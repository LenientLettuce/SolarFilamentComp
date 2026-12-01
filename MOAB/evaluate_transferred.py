"""Run the three saved MOAB helper models with the newer 50/50 UNet3+ experts.

All output and copied checkpoints live in an isolated run. Segmenters and helper
models are frozen; selector policies are compared only on calibration images.
Each completed frame is cached atomically so a failed run can resume.
"""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import time

from MOAB.memory import limit_working_set


def setup(source, trained, out, routing_run=None):
    import torch
    from MOAB.storage import read_json, write_json

    out.mkdir(parents=True, exist_ok=True)
    manifest = read_json(source / 'run.json')
    sources = {}
    for name, filename in (('base', 'base_model.pth'), ('small', 'small_expert.pth'),
                           ('large', 'large_expert.pth')):
        path = trained / filename
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        assert checkpoint['base_ch'] == checkpoint['cat_channels'] == 50
        assert set(checkpoint['split']['val']) == set(manifest['cohorts']['val'])
        assert set(checkpoint['split']['train']).isdisjoint(manifest['cohorts']['val'])
        target = out / name / 'best_model.pth'
        target.parent.mkdir(exist_ok=True)
        with path.open('rb') as handle:
            digest = hashlib.file_digest(handle, 'sha256').hexdigest()
        sources[name] = dict(path=str(path), sha256=digest, base_ch=50, cat_channels=50,
                             epoch=checkpoint['epoch'])
        if not target.exists():
            shutil.copy2(path, target)
        with target.open('rb') as handle:
            assert hashlib.file_digest(handle, 'sha256').hexdigest() == digest
    for filename in ('router.pth', 'gate.pth', 'filament_selector.pth', 'postprocess.json'):
        source_path, target = source / filename, out / filename
        if filename == 'router.pth' and routing_run is not None:
            source_path = routing_run / 'native_router.pth'
        if not target.exists():
            shutil.copy2(source_path, target)
        assert hashlib.sha256(source_path.read_bytes()).digest() == hashlib.sha256(target.read_bytes()).digest()
        sources[filename] = dict(path=str(source_path), sha256=hashlib.sha256(target.read_bytes()).hexdigest())
    manifest.update(model_sources=sources, workflow='Frozen MOAB router/gate/selector + 50/50 UNet3+ experts',
                    source_moab_run=str(source), calibration_note='The new experts trained on all 601 training '
                    'images, including these calibration images; all 106 validation images remain excluded.')
    if routing_run is not None:
        from MOAB.routing_backend import sha256
        router_manifest = read_json(routing_run / 'manifest.json')
        validation = set(manifest['cohorts']['val'])
        assert validation == set(router_manifest['split']['validation'])
        for split in ('train', 'tuning', 'calibration'):
            assert validation.isdisjoint(router_manifest['split'][split])
        snapshots = {}
        for original, name in (('router.py', 'native_router.py'),
                               ('coherent_proposals.py', 'coherent_proposals.py'),
                               ('proposals.py', 'proposals.py')):
            src = routing_run.parent / original
            relative = 'routing_code/' + name
            dst = out / relative
            dst.parent.mkdir(exist_ok=True)
            if not dst.exists():
                shutil.copy2(src, dst)
            assert sha256(src) == sha256(dst)
            snapshots[relative] = sha256(dst)
        ridge_report = read_json(routing_run / 'ridge_coverage_report.json')
        assert ridge_report['detector_code_sha256'] == snapshots['routing_code/coherent_proposals.py']
        assert ridge_report['source_router_sha256'] == sha256(out / 'router.pth')
        threshold = read_json(routing_run / 'thresholds.json')['thresholds']['0.95']
        routing = dict(policy='ridge_balanced_native_0.95', threshold=threshold,
                       checkpoint_sha256=sha256(out / 'router.pth'), code_sha256=snapshots,
                       source_run=str(routing_run), router_epoch=24,
                       split=router_manifest['split'],
                       description='Balanced multiscale dark-ridge proposals + native 256px router; '
                                   'stride 192, original/H-flip/V-flip TTA, Hann blending')
        config_path = out / 'routing.json'
        if config_path.exists():
            assert read_json(config_path) == routing
        write_json(config_path, routing)
        baseline_choice = read_json(source / 'selection.json')['mixed_model']
        manifest.update(routing_policy=routing['policy'], inference_description=routing['description'],
                        fixed_mixed_model=baseline_choice,
                        comparison_baseline_report=str(source / 'report/validation_report.json'),
                        workflow='Balanced ridge + native router + frozen 50/50 experts, gate and selector')
    path = out / 'run.json'
    if path.exists():
        assert read_json(path) == manifest, 'Run settings changed; use a new output directory.'
    else:
        write_json(path, manifest)
    return manifest


def cache_directory(run_dir):
    from MOAB.routing_backend import routing_cache_paths
    signature = hashlib.sha256()
    for path in (run_dir / 'run.json', run_dir / 'postprocess.json', run_dir / 'router.pth',
                 *(run_dir / name / 'best_model.pth' for name in ('base', 'small', 'large')),
                 Path(__file__).with_name('filament_candidates.py'), *routing_cache_paths(run_dir)):
        with path.open('rb') as handle:
            signature.update(hashlib.file_digest(handle, 'sha256').digest())
    path = run_dir / 'cache' / 'filament_candidates' / signature.hexdigest()[:16]
    path.mkdir(parents=True, exist_ok=True)
    return path


def run(source, trained, out, routing_run=None):
    limit_working_set()
    import numpy as np
    import torch
    import cv2
    from MOAB.routing_backend import load_router
    from MOAB.ensemble import (MaskGate, as_instances, evaluate_pixels, member_logits, selected_indices,
                               three_view_probabilities, truth_for)
    from MOAB.filament_candidates import Candidate, build_candidates
    from MOAB.filament_ranker import FilamentRanker, RankedFrame, ranked_predictions
    from MOAB.filament_selector import encode_candidate, decode_candidate
    from MOAB.routing import COORDS, STRIDE, DrawingTargets, TileRouter, crop
    from MOAB.segmenters import load_models
    from MOAB.storage import read_json, write_json
    from MOAB.validation_report import compact
    from pipeline import data
    from pipeline.evaluate import score
    from pipeline.predict import blend_window

    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    torch.backends.cudnn.benchmark = False
    manifest = setup(source, trained, out, routing_run)
    print('Verified: frozen 50/50 experts, gate and filament selector; route: '
          + manifest.get('routing_policy', 'original MOAB router'), flush=True)
    device = torch.device('cuda')
    router, router_threshold = load_router(out, device)
    gate = MaskGate().to(device, memory_format=torch.channels_last).eval()
    gate.load_state_dict(torch.load(out / 'gate.pth', map_location=device, weights_only=True))
    models = load_models(out, device)
    for model in models:
        model.to(memory_format=torch.channels_last)
    post = read_json(out / 'postprocess.json')['winner']
    window = blend_window(data.TILE_SIZE, STRIDE)
    cache = cache_directory(out)
    batch_size = manifest['settings']['batch_size']
    expected_routes = None
    if routing_run is not None:
        native_cache = np.load(routing_run / 'cache/selections.npz')
        ridge_cache = np.load(routing_run / 'cache/ridge_selections.npz')
        native_slots = {n: i for i, n in enumerate(native_cache['names'].tolist())}
        expected_routes = {n: np.flatnonzero(ridge_cache['ridge_balanced'][i] &
                          (native_cache['native_scores'][native_slots[n]] >= router_threshold)).tolist()
                           for i, n in enumerate(ridge_cache['names'].tolist())}
    files = (manifest['cohorts']['val'] if manifest.get('fixed_mixed_model') else
             manifest['cohorts']['calibration'] + manifest['cohorts']['val'])
    records, gate_masks, frame_timings = {}, {}, []
    start = time.monotonic()
    for index, name in enumerate(files, 1):
        frame_start = time.monotonic()
        image_path = data.TRAIN_IMAGES / name
        stat = image_path.stat()
        key = hashlib.sha256(f'{image_path}\0{stat.st_size}\0{stat.st_mtime_ns}'.encode()).hexdigest()[:24]
        path = cache / f'{key}.json.gz'
        gate_path = cache / f'{key}.gate.json'
        cached = path.is_file() and gate_path.is_file()
        if cached:
            with gzip.open(path, 'rt', encoding='utf-8') as handle:
                records[name] = [decode_candidate(row, Candidate) for row in json.load(handle)]
            gate_record = read_json(gate_path)
        else:
            image = data.load_gray(image_path)
            tile_indices = selected_indices(router, router_threshold, image, device).tolist()
            if expected_routes is not None:
                assert tile_indices == expected_routes[name], f'Route differs from validated prototype: {name}'
            coords = [COORDS[i] for i in tile_indices]
            total = np.zeros((4, *image.shape), np.float32)
            weights = np.zeros(image.shape, np.float32)
            with torch.inference_mode():
                for offset in range(0, len(coords), batch_size):
                    chunk = coords[offset:offset + batch_size]
                    patches = np.stack([crop(image, coord) for coord in chunk])
                    pixels, logits = member_logits(models, patches, device)
                    probabilities = three_view_probabilities(models, patches, device, logits.sigmoid())
                    mixed = gate(pixels, torch.logit(probabilities, eps=1e-7))
                    probabilities = torch.cat((probabilities, mixed), dim=1).cpu().numpy()
                    for coord, probability in zip(chunk, probabilities, strict=True):
                        crop(total, coord)[:] += probability * window
                        crop(weights, coord)[:] += window
            np.divide(total, weights, out=total, where=weights > 0)
            records[name] = build_candidates(total[:3], image, post)
            masks = as_instances(total[3], **post)
            gate_record = dict(masks=[dict(size=m['size'], counts=m['counts'].decode('ascii')) for m in masks],
                               routed_tiles=len(coords), tile_indices=tile_indices)
            temporary = path.with_suffix('.tmp')
            with gzip.open(temporary, 'wt', encoding='utf-8', compresslevel=3) as handle:
                json.dump([encode_candidate(row) for row in records[name]], handle, allow_nan=False)
            temporary.replace(path)
            write_json(gate_path, gate_record)
            del total, image
        if expected_routes is not None:
            assert gate_record['tile_indices'] == expected_routes[name]
        gate_masks[name] = [dict(size=m['size'], counts=m['counts'].encode('ascii')) for m in gate_record['masks']]
        elapsed = time.monotonic() - frame_start
        frame_timings.append(dict(filename=name, seconds=elapsed, routed_tiles=gate_record['routed_tiles'], cached=cached))
        print(f'Frame {index}/{len(files)} {name}: {gate_record["routed_tiles"]} tiles, '
              f'{len(records[name])} candidates, {elapsed:.1f}s, total {(time.monotonic()-start)/60:.1f} min'
              + (' [cached]' if cached else ''), flush=True)
        write_json(out / 'progress.json', dict(completed=index, total=len(files), last_file=name,
                                               elapsed_seconds=time.monotonic()-start))
    truth = truth_for(DrawingTargets(data.load_coco()), files)
    saved_selector = torch.load(out / 'filament_selector.pth', map_location='cpu', weights_only=True)
    state = saved_selector['model']
    ranker = FilamentRanker(state['center'], state['scale'])
    ranker.load_state_dict(state)
    ranker.eval()
    calibration_files = [] if manifest.get('fixed_mixed_model') else manifest['cohorts']['calibration']
    frames = {name: RankedFrame(records[name], ranker.utility(records[name])) for name in calibration_files}
    calibration_truth = {name: truth[name] for name in calibration_files}
    calibration_scores = {}
    for name, config in (saved_selector['configs'].items() if calibration_files else ()):
        predictions, _ = ranked_predictions(frames, config['cutoff'], config['edit_margin'])
        calibration_scores[name] = compact(score(predictions, calibration_truth))
    winner = manifest.get('fixed_mixed_model') or max(calibration_scores, key=lambda name: calibration_scores[name]['pq'])
    reason = ('Frozen baseline selector policy; only crop routing changed. No weights, segmentation '
              'thresholds, or selector cutoffs refitted; no validation tuning.' if manifest.get('fixed_mixed_model') else
              'Best of the four frozen MOAB selector policies on the 12 calibration images; '
              'no weights refitted and no validation tuning. These training images were seen '
              'by the 50/50 experts; the 106 validation images were excluded from all training.')
    write_json(out / 'selection.json', dict(mixed_model=winner, calibration=calibration_scores,
               reason=reason))
    val_truth = {name: truth[name] for name in manifest['cohorts']['val']}
    val_gate = {name: gate_masks[name] for name in val_truth}
    write_json(out / 'gate_tta_hann_validation.json', dict(
        validation_frames=len(val_truth), metrics=dict(instances=compact(score(val_gate, val_truth)),
                                                     pixels=evaluate_pixels(val_gate, val_truth))))
    write_json(out / 'frame_timings.json', frame_timings)
    if expected_routes is not None:
        write_json(out / 'routing_verification.json', dict(
            frames=len(files), all_exact_coordinate_matches=True,
            total_tiles=sum(r['routed_tiles'] for r in frame_timings),
            expected_total_tiles=sum(len(expected_routes[n]) for n in files),
            no_validation_weight_updates=True, fixed_mixed_model=winner))
    print(f'Selected frozen selector policy on calibration: {winner}', flush=True)
    del models, router, gate
    torch.cuda.empty_cache()
    from MOAB.validation_report import run as report
    report(out, out / 'report')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--moab-run', type=Path, required=True)
    parser.add_argument('--trained-models', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--routing-run', type=Path, help='Frozen native-router experiment; selects the balanced ridge policy.')
    args = parser.parse_args()
    run(args.moab_run.resolve(), args.trained_models.resolve(), args.output_dir.resolve(),
        args.routing_run.resolve() if args.routing_run else None)
