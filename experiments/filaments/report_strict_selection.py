"""Readable paired results and crop-work comparison for stricter input selection."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path('Current_Best_Model/strict_component_selection_experiment')
LABELS = dict(baseline='Original selection', base_near100='Filter base only',
              seeds_near100='Filter seeds only', both_near100='Filter both + 12 px exception',
              both_hard100='Filter both, hard 100 px cutoff')


def bootstrap_pq(original, changed):
    """Image-paired bootstrap of pooled PQ, preserving all drawings per file."""
    keys = ['tp', 'fp', 'fn']
    a = original.set_index('file_name').sort_index()
    b = changed.set_index('file_name').sort_index()
    assert a.index.equals(b.index)
    ac, bc = a[keys].to_numpy(), b[keys].to_numpy()
    ad = ac[:, 0]+.5*ac[:, 1]+.5*ac[:, 2]
    bd = bc[:, 0]+.5*bc[:, 1]+.5*bc[:, 2]
    ai, bi = a.pq.to_numpy()*ad, b.pq.to_numpy()*bd
    indices = np.random.default_rng(42).integers(0, len(a), (5000, len(a)))
    delta = bi[indices].sum(1)/bd[indices].sum(1)-ai[indices].sum(1)/ad[indices].sum(1)
    return np.quantile(delta, [.025, .975]).tolist()


def main():
    summary = json.loads((ROOT/'summary.json').read_text())
    results = pd.read_csv(ROOT/'comparison.csv')
    crops = pd.read_csv(ROOT/'crop_counts.csv')
    images = pd.read_csv(ROOT/'per_image.csv')
    stats = crops.groupby('selection')[['base_crops', 'seed_crops', 'total_crops', 'removed_baseline_crops', 'new_crops']].sum()
    stats['crop_reduction_percent'] = 100*(1-stats.total_crops/stats.loc['baseline', 'total_crops'])
    stats.to_csv(ROOT/'crop_summary.csv')
    baseline = images[(images.selection=='baseline') & (images.threshold==.65) & ~images.bridge]
    bridge_baseline = images[(images.selection=='baseline') & images.bridge]
    uncertainty = []
    for variant in LABELS:
        for bridge in [False, True]:
            current = images[(images.selection==variant) & (images.threshold==.65) & (images.bridge==bridge)]
            ci = bootstrap_pq(bridge_baseline if bridge else baseline, current)
            uncertainty.append(dict(selection=variant, bridge=bridge, pq_delta_95_ci=ci))
    (ROOT/'paired_uncertainty.json').write_text(json.dumps(uncertainty, indent=2))
    lines = ['# Stricter input component selection', '',
             'Fresh inference with the current best checkpoint on its same 106 held-out files. '
             'No training or production defaults were changed.', '',
             '## Rule', '',
             'Start with the existing selected base mask (after top-2% ranking) and strong seed mask '
             '(already restricted to seeds >=12 px). Keep every eight-connected input component with '
             'at least 100 pixels. A smaller component is kept if another original component is within '
             '12 pixels, measured between nearest foreground pixel centers. Two small components can '
             'preserve each other. No mask dilation, connecting pixels, or re-ranking is applied.', '',
             'Apply the rule to the base selector, seed selector, both, or both with a hard area cutoff '
             '(no proximity exception). The existing weaker body groups retain only surviving strong-seed '
             'centers, with their original group ordering. Crops remain 256x256 raw grayscale /255. '
             'This filters crop requests; retained crops still include their surrounding image content.', '',
             'An input candidate’s area is different from a predicted filament’s area. In particular, '
             'a small dark candidate can select a crop containing a useful much larger filament.', '',
             '## Crop work', '',
             '| Selection | Base crops | Seed crops | Total crops | Reduction |',
             '|---|---:|---:|---:|---:|']
    for v in LABELS:
        row = stats.loc[v]
        lines.append(f'| {LABELS[v]} | {int(row.base_crops)} | {int(row.seed_crops)} | {int(row.total_crops)} | {row.crop_reduction_percent:.2f}% |')
    lines += ['', 'Counts are per deployment of each plan, before three-view TTA. They indicate model crop work, '
              'not measured wall-clock speedups. The experiment inferred shared crops once across plans. '
              'Filtering can also move seed-centered crops when fewer base crops cover their centers.', '',
              '## Fixed threshold 0.65, original output area cutoff 475', '',
              '| Selection | Bridge | PQ | Pixel IoU | SQ | RQ | TP | FP | FN | >=5,000px GT matches |',
              '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    fixed = results[results.threshold==.65].sort_values(['bridge', 'selection'])
    for row in fixed.to_dict('records'):
        lines.append(f'| {LABELS[row["selection"]]} | {row["bridge"]} | '+
                     ' | '.join(f'{row[k]:.6f}' for k in ['pq','iou','sq','rq'])+' | '+
                     ' | '.join(str(int(row[k])) for k in ['tp','fp','fn','large5000_tp'])+' |')
    lines += ['', 'Bridge = the previous best output postprocessing: high threshold 0.65, low threshold 0.30, '
              'maximum 12 px gap, initiating chunks >=100 px, path width radius 2, cutoff 475 after joining.', '',
              '## Best tested setting for each input selection', '',
              '| Selection | Threshold | Bridge | PQ | Pixel IoU | SQ | RQ | TP | FP | FN |',
              '|---|---:|---|---:|---:|---:|---:|---:|---:|---:|']
    best = results.groupby('selection').head(1).set_index('selection').loc[list(LABELS)].reset_index()
    for row in best.to_dict('records'):
        lines.append(f'| {LABELS[row["selection"]]} | {row["threshold"]} | {row["bridge"]} | '+
                     ' | '.join(f'{row[k]:.6f}' for k in ['pq','iou','sq','rq'])+' | '+
                     ' | '.join(str(int(row[k])) for k in ['tp','fp','fn'])+' |')
    lines += ['', 'Threshold sweep without output bridging: 0.30, 0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75. '
              'Output bridging was evaluated at its previous fixed settings, rather than re-tuning bridge parameters.', '',
              '## Large filaments and uncertainty', '']
    for row in fixed[fixed.selection.isin(['baseline','both_near100'])].to_dict('records'):
        lines.append(f'- {LABELS[row["selection"]]}, bridge={row["bridge"]}: >=2,000 px: '
                     f'{int(row["large2000_tp"])}/{int(row["large2000_total"])} matched; '
                     f'>=5,000 px: {int(row["large5000_tp"])}/{int(row["large5000_total"])} matched, '
                     f'mean best IoU {row["large5000_mean_best_iou"]:.6f}.')
    lines += ['']
    for record in uncertainty:
        if record['selection'] == 'both_near100':
            lo, hi = record['pq_delta_95_ci']
            lines.append(f'- Both selectors with proximity exception, bridge={record["bridge"]}: '
                         f'image-paired bootstrap 95% interval for PQ change [{lo:+.6f}, {hi:+.6f}].')
    lines += ['', 'Intervals resample whole images, keeping annotator drawings together. '
              'They describe this fixed validation comparison; tuning and generalization uncertainty remain.', '',
              '## Verification', '',
              'Baseline and previous bridge scores reproduce the saved experiments. The fixed-threshold '
              'variants, both-selector bridge variant and best setting for each selector were independently '
              'checked with pipeline.evaluate.score using COCO RLEs. Synthetic tests check area/proximity '
              'boundaries, small-pair preservation, seed-group filtering and exact agreement with production '
              'TTA/Hann stitching on CPU.', '',
              'The standalone inference entry point was also checked on an actual validation image on CUDA '
              'for the base-only and both-selector proximity variants. Both produced identical threshold-0.65 '
              'binary masks to the experiment; probability differences from batch grouping were below 0.0001.', '',
              f'Fresh baseline vs cached baseline: maximum absolute probability difference '
              f'{summary["fresh_baseline_max_abs_difference"]:.9g}; total pixel disagreements at threshold 0.65: '
              f'{summary["fresh_baseline_total_disagree_at065"]}. The original cached baseline maps are used for reported baseline scores.', '',
              'IoU is pooled semantic pixel IoU against each drawing separately. SQ is mean IoU among matched '
              'instances. PQ matching requires IoU >0.5; TP/FP/FN are pooled over annotator drawings. '
              'These are validation-tuned results, not independent test performance.', '',
              '## Optional inference entry point', '',
              'Use `experiments.filaments.strict_component_selection.predict_strict_probability(model, image, '
              'device="cuda", selection="base_near100")` for base-only filtering. '
              'Other choices are `seeds_near100`, `both_near100`, and `both_hard100`. '
              'The returned probability map accepts existing postprocessing or '
              '`pipeline.bridge_postprocessing.probability_to_bridged_instances`. '
              'The existing production predict CLI and saved best_postprocess.json are unchanged.', '',
              'Run `.venv/Scripts/python.exe -m experiments.filaments.evaluate_strict_selection`, then '
              '`.venv/Scripts/python.exe -m experiments.filaments.report_strict_selection`.', '']
    (ROOT/'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    names = list(LABELS)
    x = np.arange(len(names))
    axes[0].bar(x, stats.loc[names, 'base_crops'], label='Base crops', color='#3678a8')
    axes[0].bar(x, stats.loc[names, 'seed_crops'], bottom=stats.loc[names, 'base_crops'], label='Seed crops', color='#7ac6bd')
    for i, v in enumerate(names):
        axes[0].annotate(f'{int(stats.loc[v, "total_crops"]):,}', (i, stats.loc[v, 'total_crops']),
                         xytext=(0, 4), textcoords='offset points', ha='center', fontsize=9)
    axes[0].set_title('Total model crop requests across 106 images')
    axes[0].set_ylabel('256 x 256 crops (each uses three TTA views)')
    axes[0].legend()
    for offset, bridge, color, label in [(-.18, False, '#3678a8', 'Original output postprocessing'),
                                       (.18, True, '#d99441', '12 px output bridges')]:
        values = [fixed[(fixed.selection==v) & (fixed.bridge==bridge)].iloc[0].pq for v in names]
        bars = axes[1].bar(x+offset, values, width=.35, color=color, label=label)
        for bar, value in zip(bars, values):
            axes[1].annotate(f'{value:.4f}', (bar.get_x()+bar.get_width()/2, value),
                             xytext=(0, 3), textcoords='offset points', ha='center', fontsize=7, rotation=90)
    axes[1].set_ylim(0, .43)
    axes[1].set_title('PQ with fixed threshold 0.65')
    axes[1].set_ylabel('Panoptic quality')
    axes[1].legend(loc='lower right', fontsize=9)
    short = ['Original', 'Base only', 'Seeds only', 'Both + near', 'Both hard']
    for ax in axes:
        ax.set_xticks(x, short, rotation=20, ha='right')
        ax.spines[['top','right']].set_visible(False)
    fig.tight_layout()
    fig.savefig(ROOT/'crop_work_and_pq.png', dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    main()
