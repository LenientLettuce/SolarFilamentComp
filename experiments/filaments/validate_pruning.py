"""Paired full-frame validation of a checkpoint and global magnitude pruning.

Run: python -m experiments.filaments.validate_pruning --checkpoint Current_Best_Model/best_model.zip
Uses the checkpoint's held-out files, dense 256px grid, three-view TTA,
fixed threshold, and original COCO annotations. No fitting or threshold tuning.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from pipeline.data import TRAIN_IMAGES, load_coco, load_gray
from pipeline.evaluate import encode, ground_truth, score
from pipeline.metrics import metrics_from_counts, pixel_metrics
from pipeline.models import load_checkpoint
from pipeline.predict import predict_probability, probability_to_instances
from pipeline.report import union_rles


def prune(model, fraction):
    """Select exactly floor(fraction*N) entries, including existing zeros.

    All trainable parameters participate (convolution, bias, BN, auxiliary
    heads); running statistics are buffers and excluded. Stable ties use
    named_parameters order. Removing entries means setting them to zero.
    """
    parameters = list(model.named_parameters())
    values = torch.cat([p.detach().cpu().flatten() for _, p in parameters])
    count = int(fraction * values.numel())
    selected = torch.zeros(values.numel(), dtype=torch.bool)
    selected[torch.argsort(values.abs(), stable=True)[:count]] = True
    rows, offset = [], 0
    with torch.no_grad():
        for name, parameter in parameters:
            mask = selected[offset:offset + parameter.numel()].reshape(parameter.shape)
            before = int((parameter == 0).sum())
            parameter.masked_fill_(mask.to(parameter.device), 0)
            rows.append(dict(parameter=name, total=parameter.numel(), selected=int(mask.sum()),
                             zeros_before=before, zeros_after=int((parameter == 0).sum())))
            offset += parameter.numel()
    assert sum(r['selected'] for r in rows) == count
    assert sum(r['zeros_after'] for r in rows) >= count
    return dict(fraction=fraction, total_parameters=values.numel(), selected=count,
                magnitude_cutoff=float(values.abs()[selected].max()) if count else None,
                zeros_before=sum(r['zeros_before'] for r in rows),
                zeros_after=sum(r['zeros_after'] for r in rows), per_parameter=rows)


def plot_case(name, drawings, maps, out, image_rows, metric_label='Dice', include_pruned=True):
    image = load_gray(TRAIN_IMAGES / name)
    variants = ('baseline', 'pruned_10pct') if include_pruned else ('baseline',)
    masks = [maps[v] >= 0.5 for v in variants]
    for d, drawing in enumerate(drawings):
        target = union_rles(drawing, image.shape)
        errors = []
        for pred in masks:
            rgb = np.repeat(image[..., None], 3, axis=2).astype(np.float32) / 255
            for mask, color in ((pred & target, (0, 1, 0)), (pred & ~target, (1, 0, 0)),
                                (~pred & target, (0, 0.8, 1))):
                rgb[mask] = 0.25 * rgb[mask] + 0.75 * np.array(color)
            errors.append(rgb)
        focus = np.logical_or.reduce([mask != target for mask in masks])
        # Most error-heavy 256px cell; display a surrounding 512px crop.
        cells = focus.reshape(8, 256, 8, 256).sum((1, 3))
        cy, cx = np.unravel_index(cells.argmax(), cells.shape)
        y, x = min(max(cy * 256 - 128, 0), 1536), min(max(cx * 256 - 128, 0), 1536)
        for detail in (False, True):
            fig, axes = plt.subplots(1, 6 if include_pruned else 4,
                                     figsize=(24 if include_pruned else 16, 4.8))
            panels = [image, target, *masks, *errors]
            titles = ['Input', f'Ground truth: annotator {d}', 'Original prediction',
                      '10% pruned prediction', 'Original errors', 'Pruned errors']
            if not include_pruned:
                titles = ['Input', f'Ground truth: annotator {d}', 'Original prediction', 'Original errors']
            for ax, panel, title in zip(axes, panels, titles):
                ax.imshow(panel, cmap='gray', vmin=0, vmax=255 if panel is image else 1,
                          interpolation='nearest')
                ax.set_title(title)
                ax.axis('off')
                if detail:
                    ax.set_xlim(x - .5, x + 511.5)
                    ax.set_ylim(y + 511.5, y - .5)
            b, p = image_rows
            scores = f'original {b:.4f}, pruned {p:.4f}' if include_pruned else f'{b:.4f}'
            fig.suptitle(f'{name} | full-image {metric_label} across annotators: {scores}'
                         '\nErrors: green = true positive, red = false positive, cyan = missed ground truth')
            fig.tight_layout(rect=(0, 0, 1, .88))
            fig.savefig(out / f'{Path(name).stem}_drawing{d}_{"detail" if detail else "full"}.png', dpi=125)
            plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path)
    args = parser.parse_args()
    out = args.out_dir or args.checkpoint.parent / 'full_image_pruning_validation'
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    baseline, checkpoint = load_checkpoint(args.checkpoint, device)
    split = checkpoint['split']
    assert split.get('unit') == 'file_name'
    files = sorted(split['val'])
    assert files and not (set(files) & set(split['train']))
    pruned = copy.deepcopy(baseline)
    pruning = prune(pruned, .1)
    (out / 'pruning.json').write_text(json.dumps(pruning, indent=2))
    pd.DataFrame(pruning['per_parameter']).to_csv(out / 'pruning_by_parameter.csv', index=False)
    saved = {k: v for k, v in checkpoint.items() if k != 'optimizer_state_dict'}
    saved['model_state_dict'] = {k: v.detach().cpu() for k, v in pruned.state_dict().items()}
    saved['pruning_experiment'] = {k: v for k, v in pruning.items() if k != 'per_parameter'}
    torch.save(saved, out / 'pruned_10pct.pth')
    gt = ground_truth(load_coco(), files)
    config = dict(checkpoint=str(args.checkpoint.resolve()),
                  checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                  validation_files=files, training_overlap=0, device=device,
                  gpu=torch.cuda.get_device_name(0) if device == 'cuda' else None,
                  torch_version=torch.__version__, threshold=.5, min_area=0, close_px=0,
                  tile_size=256, stride=256, tta=True, inference_mode='grid',
                  coverage='All 64 tiles per 2048x2048 image; no candidate filtering',
                  ground_truth='Original COCO; each annotator scored separately',
                  pruning='Global lowest absolute magnitude over ALL trainable parameters; no fine-tuning')
    config_path = out / 'configuration.json'
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError('Existing probability cache uses different settings/checkpoint; choose a new --out-dir.')
    config_path.write_text(json.dumps(config, indent=2))
    tables, summaries = {}, {}
    for variant, model in [('baseline', baseline), ('pruned_10pct', pruned)]:
        folder = out / variant
        (folder / 'probabilities').mkdir(parents=True, exist_ok=True)
        rows, drawings, predictions = [], [], {}
        for index, name in enumerate(files):
            path = folder / 'probabilities' / f'{name}.npy'
            if path.exists():
                prob = np.load(path)
                assert prob.shape == (2048, 2048) and np.isfinite(prob).all()
            else:
                image = load_gray(TRAIN_IMAGES / name)
                prob = predict_probability(model, image, device, batch_size=4, tta=True,
                                           candidate_mask=np.ones_like(image, dtype=bool),
                                           inference_mode='grid', seed_budget=0)
                np.save(path, prob)
            predictions[name] = [encode(m) for m in probability_to_instances(prob, .5, 0, 0)]
            pred = prob >= .5
            file_drawings = []
            for d, drawing in enumerate(gt[name]):
                row = dict(file_name=name, drawing_index=d,
                           **pixel_metrics(pred, union_rles(drawing, pred.shape)))
                drawings.append(row)
                file_drawings.append(row)
            counts = {k: sum(r[k] for r in file_drawings) for k in ('tp', 'fp', 'fn', 'tn')}
            instance = score({name: predictions[name]}, {name: gt[name]})
            instance.pop('matched_ious')
            rows.append(dict(file_name=name, drawings=len(file_drawings), **metrics_from_counts(**counts),
                             **{f'instance_{k}': v for k, v in instance.items()}))
            pd.DataFrame(rows).to_csv(folder / 'per_image_metrics.csv', index=False)
            print(f'{variant} {index+1}/{len(files)} {name} Dice={rows[-1]["dice"]:.4f} '
                  f'PQ={instance["pq"]:.4f} elapsed={time.time()-started:.0f}s', flush=True)
        table = pd.DataFrame(rows)
        tables[variant] = table.set_index('file_name')
        pd.DataFrame(drawings).to_csv(folder / 'per_drawing_metrics.csv', index=False)
        instance = score(predictions, gt)
        instance.pop('matched_ious')
        summaries[variant] = dict(files=len(files), drawings=len(drawings), instance=instance,
                                  pixel_micro=metrics_from_counts(**{k: sum(r[k] for r in drawings)
                                                                    for k in ('tp', 'fp', 'fn', 'tn')}),
                                  pixel_macro={k: float(table[k].mean()) for k in
                                               ('dice', 'iou', 'precision', 'recall', 'false_positive_rate')})
        (folder / 'metrics.json').write_text(json.dumps(summaries[variant], indent=2))
        table.sort_values(['dice', 'file_name']).to_csv(folder / 'ranked_worst_dice.csv', index=False)
        table.sort_values(['instance_pq', 'file_name']).to_csv(folder / 'ranked_worst_pq.csv', index=False)
    comparison = tables['baseline'].join(tables['pruned_10pct'], lsuffix='_baseline', rsuffix='_pruned')
    paired = {}
    rng = np.random.default_rng(42)
    bootstrap_indices = rng.integers(0, len(files), size=(10000, len(files)))
    for metric in ('dice', 'iou', 'precision', 'recall', 'instance_pq'):
        delta = comparison[f'{metric}_pruned'] - comparison[f'{metric}_baseline']
        comparison[f'{metric}_delta'] = delta
        boot = delta.to_numpy()[bootstrap_indices].mean(1)
        paired[metric] = dict(mean_delta=float(delta.mean()),
                              image_bootstrap_95_ci=np.quantile(boot, [.025, .975]).tolist(),
                              improved=int((delta > 0).sum()), worsened=int((delta < 0).sum()),
                              unchanged=int((delta == 0).sum()))
    comparison.to_csv(out / 'paired_per_image_comparison.csv')
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for variant, label in [('baseline', 'Original'), ('pruned_10pct', '10% pruned')]:
        axes[0].plot(np.sort(tables[variant]['dice']), label=label)
    axes[0].set(xlabel='Images ranked separately by Dice', ylabel='Full-image Dice', ylim=(0, 1))
    axes[0].legend()
    axes[1].scatter(comparison.dice_baseline, comparison.dice_pruned, s=20, alpha=.7)
    axes[1].plot([0, 1], [0, 1], '--', color='gray')
    axes[1].set(xlabel='Original Dice', ylabel='Pruned Dice', xlim=(0, 1), ylim=(0, 1),
                title='Above diagonal: pruning improves Dice')
    axes[2].hist(comparison.dice_delta, bins=25, color='steelblue')
    axes[2].axvline(0, color='gray', linestyle='--')
    axes[2].set(xlabel='Pruned minus original Dice', ylabel='Images',
                title=f'Mean change: {comparison.dice_delta.mean():+.5f}')
    fig.tight_layout()
    fig.savefig(out / 'pruning_comparison.png', dpi=150)
    plt.close(fig)
    result = dict(models=summaries, paired=paired, elapsed_seconds=time.time()-started,
                  limitation='One existing validation split; this does not establish generalization to unseen external data.')
    (out / 'comparison.json').write_text(json.dumps(result, indent=2))
    worst_names = set()
    for table in tables.values():
        worst_names.update(table.sort_values(['dice']).head(10).index)
        worst_names.update(table.sort_values(['instance_pq']).head(5).index)
    plots = out / 'worst_image_plots'
    plots.mkdir(exist_ok=True)
    for i, name in enumerate(sorted(worst_names)):
        maps = {v: np.load(out / v / 'probabilities' / f'{name}.npy', mmap_mode='r') for v in tables}
        plot_case(name, gt[name], maps, plots,
                  (tables['baseline'].loc[name, 'dice'], tables['pruned_10pct'].loc[name, 'dice']))
        print(f'Plots {i+1}/{len(worst_names)}: {name}', flush=True)
    (plots / 'plotted_images.json').write_text(json.dumps(sorted(worst_names), indent=2))
    report = ['# Full-image validation: original versus 10% pruning', '',
              f'{len(files)} held-out images, all 2048x2048 pixels, three-view TTA, threshold 0.5.',
              'All 64 nonoverlapping 256px tiles are evaluated, without candidate selection.',
              'Original annotation drawings are scored independently. No threshold tuning or fine-tuning.', '',
              '| Metric | Original | 10% pruned |', '|---|---:|---:|']
    for metric in ('dice', 'iou', 'precision', 'recall'):
        report.append(f'| Mean image {metric} | {summaries["baseline"]["pixel_macro"][metric]:.6f} | '
                      f'{summaries["pruned_10pct"]["pixel_macro"][metric]:.6f} |')
    report.append(f'| Pooled instance PQ | {summaries["baseline"]["instance"]["pq"]:.6f} | '
                  f'{summaries["pruned_10pct"]["instance"]["pq"]:.6f} |')
    report += ['', f'Pruned {pruning["selected"]:,} of {pruning["total_parameters"]:,} trainable entries '
               '(including biases, BatchNorm affine parameters and auxiliary heads). Buffers are unchanged.',
               'This creates zero weights in the same dense architecture; it does not imply a speedup.', '',
               'Paired image bootstrap (10,000 resamples; pruning minus original):', '```json',
               json.dumps(paired, indent=2), '```', '',
               'Worst images are ranked by pooled pixel Dice across their annotation drawings; separate PQ rankings are also saved.',
               'Plots include the 10 lowest-Dice and 5 lowest-PQ images from each model (deduplicated),',
               'with separate full-image and error-detail plots for every annotator.', '',
               result['limitation'],
               'The checkpoint was selected using this validation set; a new untouched test set is needed for a stronger generalization claim.', '',
               '## Worst original images', '', tables['baseline'].sort_values('dice').head(10)[['dice', 'iou', 'instance_pq']].to_string(), '',
               '## Worst pruned images', '', tables['pruned_10pct'].sort_values('dice').head(10)[['dice', 'iou', 'instance_pq']].to_string()]
    (out / 'REPORT.md').write_text('\n'.join(report), encoding='utf-8')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
