"""Fit the doubled standalone ranker on 500 files; stop and calibrate on train only.

This stage never loads validation-image targets or evaluates validation scores.
"""
from ranker2x import (HERE, OUT, MANIFEST, DoubleRanker, Ensemble, load_record,
                      frame, parameter_count, verify_dependencies)
import argparse
import copy
import time
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from MOAB.storage import read_json, write_json, save_torch
from MOAB.routing_backend import sha256
from MOAB.validation_report import compact
from pipeline import data
from pipeline.evaluate import ground_truth, score, METRIC


def rank_loss(logits, targets, pairs=None):
    """Calibrated match/conditional-IoU heads plus optional within-image ranking."""
    match = F.binary_cross_entropy_with_logits(logits[:, 0], targets[:, 0])
    quality = ((.5 + .5 * logits[:, 1].sigmoid()) - targets[:, 1]).square()
    loss = match + (quality * targets[:, 0]).sum() / targets[:, 0].sum().clamp_min(1)
    if pairs is not None and len(pairs):
        utility = logits[:, 0].sigmoid() * (.5 + .5 * logits[:, 1].sigmoid())
        a, b = pairs.T
        delta = targets[a, 0] * targets[a, 1] - targets[b, 0] * targets[b, 1]
        useful = delta.abs() > .08
        if useful.any():
            relative = F.softplus(-8 * (utility[a] - utility[b]) * delta.sign())
            loss = loss + .15 * (relative * useful).sum() / useful.sum()
    return loss


def within_image_pairs(image_ids):
    """Local batch indexes; never compare hypotheses from different images."""
    pairs = []
    for image_id in image_ids.unique():
        indexes = torch.nonzero(image_ids == image_id, as_tuple=False).flatten()
        if len(indexes) > 1:
            pairs.append(torch.stack((indexes, indexes[torch.randperm(len(indexes))]), 1))
    return torch.cat(pairs) if pairs else torch.empty((0, 2), dtype=torch.long)


def pack(records, files):
    features, targets, image_ids, spans, nonempty = [], [], [], [], []
    offset = 0
    for image_id, name in enumerate(files):
        _, x, y = records[name]
        assert x.shape == (len(y), 85) and y.shape == (len(x), 2), name
        assert np.isfinite(x).all() and np.isfinite(y).all(), name
        assert ((y >= 0) & (y <= 1)).all(), name
        if not len(x):
            continue
        features.append(x)
        targets.append(y)
        image_ids.append(np.full(len(x), image_id, dtype=np.int64))
        spans.append((name, offset, offset + len(x)))
        nonempty.append(name)
        offset += len(x)
    if not features:
        raise ValueError('This cohort has no candidate hypotheses.')
    return (torch.from_numpy(np.concatenate(features).astype(np.float32)),
            torch.from_numpy(np.concatenate(targets).astype(np.float32)),
            torch.from_numpy(np.concatenate(image_ids)), spans, nonempty)


@torch.inference_mode()
def file_averaged_checkpoint_loss(model, features, targets, spans):
    model.eval()
    predictions = torch.cat([model(batch) for batch in features.split(4096)])
    losses = [rank_loss(predictions[start:end], targets[start:end]).item()
              for _, start, end in spans]
    # Every nonempty image receives equal checkpoint-selection weight.
    result = float(np.mean(losses))
    if not np.isfinite(result):
        raise RuntimeError('Non-finite checkpoint loss.')
    return result


def train_member(member, manifest, digest, x, y, image_ids, vx, vy, spans, args, *,
                 initial_state=None, output_dir=OUT):
    complete = output_dir / f'ranker_member_{member+1}.pth'
    resume = output_dir / f'ranker_member_{member+1}_resume.pth'
    if complete.exists():
        saved = torch.load(complete, map_location='cpu', weights_only=True)
        assert saved['manifest_sha256'] == digest, 'Completed member belongs to another split/input manifest.'
        assert saved['settings'] == vars(args), 'Training settings changed for a completed member.'
        print(f'Member {member+1}/5 already complete at epoch {saved["best_epoch"]}.', flush=True)
        return saved
    torch.manual_seed(manifest['seed'] + member)
    model = DoubleRanker(x.mean(0), x.std(0, unbiased=False).clamp_min(.02))
    if initial_state is not None:
        model.load_state_dict(initial_state, strict=True)
    assert parameter_count(model) == 156164, 'Each member must contain exactly twice the old parameter count.'
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0002 if initial_state is not None else .0007,
                                  weight_decay=.03)
    history = []
    best_loss, best_epoch, best_state, first_epoch = float('inf'), 0, None, 1
    if resume.exists():
        saved = torch.load(resume, map_location='cpu', weights_only=True)
        assert saved['manifest_sha256'] == digest, 'Resume member belongs to another split/input manifest.'
        assert saved['settings'] == vars(args), 'Training settings changed during resume.'
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        best_loss, best_epoch, best_state = saved['best_loss'], saved['best_epoch'], saved['best_state']
        history, first_epoch = saved['history'], saved['next_epoch']
        torch.set_rng_state(saved['torch_rng_state'])
        print(f'Resuming member {member+1}/5 at epoch {first_epoch}.', flush=True)
    start = time.monotonic()
    for epoch in range(first_epoch, args.max_epochs + 1):
        model.train()
        losses = []
        for indexes in torch.randperm(len(x)).split(args.batch_size):
            pairs = within_image_pairs(image_ids[indexes])
            loss = rank_loss(model(x[indexes]), y[indexes], pairs)
            if not torch.isfinite(loss):
                raise RuntimeError(f'Non-finite fitting loss: member {member+1}, epoch {epoch}.')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.)
            optimizer.step()
            losses.append(loss.item())
        check = file_averaged_checkpoint_loss(model, vx, vy, spans)
        improved = check < best_loss - 1e-5
        if improved:
            best_loss, best_epoch, best_state = check, epoch, copy.deepcopy(model.state_dict())
        row = dict(member=member, epoch=epoch, fitting_loss=float(np.mean(losses)),
                   checkpoint_loss=check, best_epoch=best_epoch, elapsed_seconds=time.monotonic()-start)
        history.append(row)
        write_json(output_dir / 'progress.json', dict(stage='training', active_member=member+1, total_members=5, **row))
        write_json(output_dir / f'member_{member+1}_history.json', history)
        if improved or epoch % 5 == 0 or epoch == args.max_epochs or epoch-best_epoch >= args.patience:
            save_torch(resume, dict(manifest_sha256=digest, settings=vars(args), model=model.state_dict(),
                optimizer=optimizer.state_dict(), best_loss=best_loss, best_epoch=best_epoch,
                best_state=best_state, history=history, next_epoch=epoch+1,
                torch_rng_state=torch.get_rng_state()))
        if epoch % 5 == 0 or epoch == 1:
            print(f'Member {member+1}/5 epoch {epoch}: fitting {row["fitting_loss"]:.6f}; '
                  f'file-mean checkpoint {check:.6f}; best epoch {best_epoch}', flush=True)
        if epoch-best_epoch >= args.patience:
            break
    if best_state is None:
        raise RuntimeError('No valid checkpoint was selected.')
    saved = dict(model=best_state, best_epoch=best_epoch, checkpoint_loss=best_loss,
                 manifest_sha256=digest, settings=vars(args), history=history,
                 parameters=parameter_count(model))
    save_torch(complete, saved)
    print(f'Completed member {member+1}/5: epoch {best_epoch}, file-mean checkpoint loss {best_loss:.6f}.', flush=True)
    return saved


def calibration_sweep(ensemble, manifest, record_loader=load_record, output_dir=OUT):
    files = manifest['calibration_files']
    truth = ground_truth(data.load_coco(), files)
    frames = {}
    for i, name in enumerate(files, 1):
        candidates, features, _ = record_loader(name)
        frames[name] = frame(candidates, ensemble.utility(candidates, features), manifest)
        if i % 10 == 0 or i == len(files):
            print(f'Calibration candidate scoring {i}/{len(files)}', flush=True)
    rows = []
    cutoffs = [round(float(v), 4) for v in np.arange(.10, .70001, .0125)]
    for margin in (None, 0., .025, .05, .075, .10):
        selected = {}
        for name, candidate_frame in frames.items():
            utilities = {id(c):float(u) for c, u in zip(candidate_frame.candidates, candidate_frame.utility)}
            selected[name] = [(mask, utilities[id(c)]) for mask, c in candidate_frame.select(.10, margin)]
        for cutoff in cutoffs:
            predictions = {name:[mask for mask, utility in values if utility >= cutoff]
                           for name, values in selected.items()}
            rows.append(dict(cutoff=cutoff, edit_margin=margin, **compact(score(predictions, truth))))
        best = max((r for r in rows if r['edit_margin'] == margin), key=lambda r:r['pq'])
        write_json(output_dir / 'progress.json', dict(stage='calibration', margin=margin, configurations=len(rows),
                                             best_pq=max(r['pq'] for r in rows)))
        print(f'Calibration margin {margin}: best PQ {best["pq"]:.6f}, cutoff {best["cutoff"]:.4f}', flush=True)
    winner = max(rows, key=lambda row:row['pq'])
    # Independently replay the winner at its actual cutoff, rather than its low-cutoff prefix.
    replay = {name:[mask for mask, _ in candidate_frame.select(winner['cutoff'], winner['edit_margin'])]
              for name, candidate_frame in frames.items()}
    actual = compact(score(replay, truth))
    assert abs(actual['pq']-winner['pq']) < 1e-12, 'Calibration prefix differs from direct final selection.'
    assert all(actual[k] == winner[k] for k in ('tp', 'fp', 'fn'))
    return winner, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--max-epochs', type=int, default=200)
    parser.add_argument('--patience', type=int, default=30)
    parser.add_argument('--batch-size', type=int, default=512)
    args = parser.parse_args()
    if min(args.max_epochs, args.patience, args.batch_size) < 1:
        raise ValueError('Epochs, patience and batch size must be positive.')
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    manifest = read_json(MANIFEST)
    cohorts = [manifest[k] for k in ('fitting_files', 'checkpoint_files', 'calibration_files', 'validation_files')]
    assert list(map(len, cohorts)) == [500, 50, 51, 106], 'Expected the requested unique-image cohorts.'
    assert all(len(v) == len(set(v)) for v in cohorts)
    assert len(set().union(*(set(v) for v in cohorts))) == sum(map(len, cohorts)), 'Image cohorts overlap.'
    verify_dependencies()
    digest = sha256(MANIFEST)
    OUT.mkdir(parents=True, exist_ok=True)
    final_path = OUT / 'ranker.pth'
    if final_path.exists() and (OUT / 'selection.json').exists():
        saved = torch.load(final_path, map_location='cpu', weights_only=True)
        assert saved['manifest_sha256'] == digest
        print('Trained checkpoint and calibration selection already frozen.', flush=True)
        return
    uncalibrated_path = OUT / 'ensemble_uncalibrated.pth'
    if uncalibrated_path.exists():
        checkpoint = torch.load(uncalibrated_path, map_location='cpu', weights_only=True)
        assert checkpoint['manifest_sha256'] == digest
        history = read_json(OUT / 'training_history.json')
        print('Resuming from the completed uncalibrated ensemble.', flush=True)
    else:
        names = manifest['fitting_files'] + manifest['checkpoint_files']
        records = {}
        for i, name in enumerate(names, 1):
            records[name] = load_record(name)
            if i % 100 == 0 or i == len(names):
                print(f'Loaded fitting/checkpoint records {i}/{len(names)}', flush=True)
        x, y, image_ids, _, nonempty_fit = pack(records, manifest['fitting_files'])
        vx, vy, _, spans, nonempty_holdout = pack(records, manifest['checkpoint_files'])
        print(f'500 fitting images ({len(nonempty_fit)} with hypotheses), {len(x)} candidates; '
              f'50 checkpoint images ({len(nonempty_holdout)} with hypotheses), {len(vx)} candidates.', flush=True)
        members = [train_member(member, manifest, digest, x, y, image_ids, vx, vy, spans, args)
                   for member in range(5)]
        history = [row for member in members for row in member['history']]
        checkpoint = dict(kind='standalone_ranker_exact_2x_v1', models=[member['model'] for member in members],
            fitting_files=manifest['fitting_files'], checkpoint_files=manifest['checkpoint_files'],
            training_files=manifest['fitting_files'], inner_holdout_files=manifest['checkpoint_files'],
            calibration_files=manifest['calibration_files'], feature_count=85,
            member_count=5, per_member_parameters=156164, total_parameters=780820,
            baseline_blend=0., manifest_sha256=digest, dependencies=manifest['dependencies'],
            training_settings=vars(args), training_code_sha256=sha256(__file__),
            fitting_hypotheses=len(x), checkpoint_hypotheses=len(vx),
            fitting_files_with_hypotheses=nonempty_fit, checkpoint_files_with_hypotheses=nonempty_holdout,
            best_epochs=[member['best_epoch'] for member in members],
            checkpoint_losses=[member['checkpoint_loss'] for member in members],
            checkpoint_objective='Unweighted mean of calibrated match/conditional-IoU loss over nonempty checkpoint files.',
            ranking_pairs='Random proposal pairs restricted to the same fitting image.',
            caveat=manifest.get('caveat', manifest.get('validation_exposure_caveat', 'Development validation, previously observed.')))
        write_json(OUT / 'training_history.json', history)
        save_torch(uncalibrated_path, checkpoint)
    ensemble = Ensemble(checkpoint)
    assert sum(parameter_count(model) for model in ensemble.models) == 780820
    winner, sweep = calibration_sweep(ensemble, manifest)
    config = {key:winner[key] for key in ('cutoff', 'edit_margin')}
    checkpoint.update(config=config, calibration=winner, metric=METRIC,
                      calibration_files=manifest['calibration_files'])
    save_torch(final_path, checkpoint)
    write_json(OUT / 'training.json', dict(history=history, calibration_sweep=sweep, winner=winner,
        fitting_images=500, checkpoint_images=50, calibration_images=51, validation_images_excluded=106,
        total_parameters=780820, per_member_parameters=156164,
        best_epochs=checkpoint['best_epochs'], checkpoint_losses=checkpoint['checkpoint_losses'],
        fitting_hypotheses=checkpoint['fitting_hypotheses'], checkpoint_hypotheses=checkpoint['checkpoint_hypotheses'],
        fitting_files_without_hypotheses=sorted(set(manifest['fitting_files'])-set(checkpoint['fitting_files_with_hypotheses'])),
        checkpoint_files_without_hypotheses=sorted(set(manifest['checkpoint_files'])-set(checkpoint['checkpoint_files_with_hypotheses'])),
        settings=vars(args), manifest_sha256=digest, training_code_sha256=sha256(__file__)))
    # Freeze this selection before any validation report is generated.
    write_json(OUT / 'selection.json', dict(model='standalone_ranker_2x', config=config, calibration=winner,
        chosen_on='51 training-split calibration files only', manifest_sha256=digest,
        checkpoint_sha256=sha256(final_path), fitting_images=500, checkpoint_images=50, calibration_images=51,
        validation_files_used_for_new_weight_or_selector_fit=False,
        total_parameters=780820, per_member_parameters=156164, expert_config=manifest['expert_config'],
        dependencies=manifest['dependencies'], caveat=checkpoint['caveat']))
    write_json(OUT / 'progress.json', dict(stage='training_and_calibration_complete', calibration_pq=winner['pq'],
                                         config=config, total_parameters=780820))
    print(f'FROZEN 2x standalone ranker: {winner["pq"]:.6f} calibration PQ; config {config}; 780,820 parameters.', flush=True)


if __name__ == '__main__':
    main()
