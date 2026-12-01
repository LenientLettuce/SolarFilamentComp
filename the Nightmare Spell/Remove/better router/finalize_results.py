"""Consolidate both proposal experiments; policy choices use tuning rows only."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from experiment import write_json


def main():
    run = Path(__file__).resolve().parent / 'run_002'
    original = json.loads((run / 'coverage_report.json').read_text())
    ridge = json.loads((run / 'ridge_coverage_report.json').read_text())
    combined = {s: {**original['results'][s], **ridge['results'][s]}
                for s in ('tuning', 'calibration', 'validation')}
    tuning = combined['tuning']
    new = [k for k in tuning if k not in ('all_grid', 'old_router', 'clahe_seeded')]
    old = tuning['old_router']
    conservative = [k for k in new if tuning[k]['instance_90_pct'] >= old['instance_90_pct'] - .5
                    and tuning[k]['instance_99_pct'] >= old['instance_99_pct'] - .5]
    high = min(conservative, key=lambda k: tuning[k]['tiles'])
    clahe = tuning['clahe_seeded']
    eligible = [k for k in new if tuning[k]['instance_90_pct'] >= clahe['instance_90_pct']
                and tuning[k]['instance_99_pct'] >= clahe['instance_99_pct']]
    balanced = min(eligible, key=lambda k: tuning[k]['tiles'])
    report = dict(results=combined, high_coverage_policy=high, clahe_coverage_policy=balanced,
                  policy_selection='Tuning split only. High coverage permits 0.5 percentage points '
                                   'below old-router 90% and 99% coverage. CLAHE coverage policy '
                                   'must match or exceed both legacy CLAHE tuning coverages.',
                  no_validation_weight_updates=True, router_epochs=24, validation_frames=106,
                  validation_annotator_instances=1264,
                  validation_note=ridge['note'])
    write_json(run / 'comparison.json', report)
    policies = list(dict.fromkeys(['clahe_seeded', 'old_router', 'native_0.95', 'ridge_balanced_native_0.95', high,
                                   balanced, 'ridge_strict', 'ridge_balanced', 'ridge_sensitive']))
    labels = {'clahe_seeded': 'Existing CLAHE + seeds', 'old_router': 'Existing 64px router',
              'native_0.95': 'Native router (95% tile recall)',
              'ridge_balanced_native_0.95': 'Balanced ridge detector + native router',
              high: 'Conservative ridge detector + native router',
              balanced: 'Aggressive ridge detector + native router'}
    lines = ['# Final comparison: better router', '',
             '**24 epochs. No segmentation inference or PQ. No validation gradient updates.**', '',
             '106 validation frames / 1,264 annotator instances. Percentages count instances with '
             'at least 90% or 99% of their mask pixels inside the union of selected tile footprints.', '',
             '| Method | Total tiles | Tiles/frame | >=90% covered | >=99% covered | Empty tiles |',
             '|---|---:|---:|---:|---:|---:|']
    for policy in policies:
        row = combined['validation'][policy]
        lines.append(f'| {labels.get(policy, policy)} | {row["tiles"]} | {row["tiles_per_frame"]:.2f} '
                     f'| {row["instance_90_pct"]:.2f}% | {row["instance_99_pct"]:.2f}% '
                     f'| {row["empty_tile_pct"]:.2f}% |')
    lines += ['', f'High-coverage choice from tuning: **{high}**.', '',
              f'Fewest tiles while matching legacy CLAHE tuning coverage: **{balanced}**.', '',
              'The native 95% tile-recall operating point is shown as a fixed calibrated comparison; '
              'its perfect coverage on these validation frames is not a guarantee on unseen data.', '',
              'The first noise-normalized detector was too broad (97–102 tiles/frame). The refined '
              'detector adds multiscale dark-ridge coherence and fills interior holes in the solar-disk '
              'outline. More selective presets reduce tile counts but miss filaments; all presets '
              'and their router combinations remain in the CSV/JSON reports.', '',
              'The CLAHE baseline uses its real default stride-256 grid plus centered seed crops. '
              'Other methods use a common stride-192 grid of 121 native 256px tiles. This compares '
              'complete crop-selection policies at their measured tile counts, rather than isolating '
              'the effect of stride.', '',
              'The aggressive setting covers only 93.41% of small instances at the 90% mask-coverage '
              'criterion, versus 100% for legacy CLAHE. Its lower total tile count should not be '
              'treated as an across-the-board improvement. The balanced ridge/router preset covers '
              '98.90% of small instances at that criterion.', '',
              'Splits: 481 training, 60 tuning, 60 calibration, 106 validation, all file-disjoint. '
              'The detector revision followed the first diagnostic comparison; the same validation '
              'set was reused for reporting. Detector presets and policy selection use tuning files '
              'only; cutoff calibration uses calibration files only. The 24-epoch weights remain frozen.', '',
              'Seven tests pass, including dark structures in noise, split isolation, overlap geometry, '
              'and exact agreement of sparse/dense coverage calculations on real calibration masks. '
              '`weights_audit.json` verifies original-router immutability and checkpoint provenance.']
    (run / 'COMPARISON.md').write_text('\n'.join(lines) + '\n', encoding='utf8')
    bands = ['1-474', '475-2000', '2001+']
    band_lines = ['# Instance coverage by size', '', 'At least 99% of each instance mask inside selected tiles.', '',
                  '| Method | Small: 1–474px | Medium: 475–2000px | Large: 2001+px |',
                  '|---|---:|---:|---:|']
    # The saved band summaries use >=90%; state that exactly instead of deriving >=99%.
    band_lines[2] = 'At least 90% of each instance mask inside selected tiles.'
    for p in policies[:6]:
        values = [combined['validation'][p]['bands'][b]['instance_90_pct'] for b in bands]
        band_lines.append('| ' + labels.get(p, p) + ' | ' + ' | '.join(f'{v:.2f}%' for v in values) + ' |')
    (run / 'SIZE_BANDS.md').write_text('\n'.join(band_lines) + '\n', encoding='utf8')
    shown = list(dict.fromkeys(['clahe_seeded', 'old_router', high, balanced, 'native_0.95', 'ridge_balanced_native_0.95']))
    shown.sort(key=lambda p: combined['validation'][p]['tiles_per_frame'])
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True, layout='constrained',
                             gridspec_kw={'width_ratios': [1.5, 1]})
    y = list(range(len(shown)))
    values = [combined['validation'][p]['tiles_per_frame'] for p in shown]
    axes[0].barh(y, values, color='#167d8d')
    axes[0].set_yticks(y, [labels.get(p, p).replace('High coverage: ', '').replace('CLAHE coverage: ', '') for p in shown])
    axes[0].set_xlabel('Tiles per frame')
    axes[0].set_xlim(0, max(values)*1.15)
    for pos, value in zip(y, values):
        axes[0].text(value+.6, pos, f'{value:.1f}', va='center', fontsize=9)
    coverage = [combined['validation'][p]['instance_99_pct'] for p in shown]
    axes[1].scatter(coverage, y, color='#d36b23', s=55)
    for pos, value in zip(y, coverage):
        axes[1].annotate(f'{value:.2f}%', (value, pos), xytext=(5, 6), textcoords='offset points', fontsize=9)
    axes[1].set_xlim(min(coverage)-1, 101.1)
    axes[1].set_xlabel('Instances with >=99% mask coverage (%)')
    for ax in axes:
        ax.grid(axis='x', alpha=.2); ax.set_axisbelow(True)
    fig.suptitle('106 frames / 1,264 instances • crop coverage only • frozen 24-epoch router')
    fig.savefig(run / 'final_comparison.png', dpi=170)
    plt.close(fig)
    print(json.dumps(dict(high_coverage_policy=high, clahe_coverage_policy=balanced,
                         validation={p: combined['validation'][p] for p in policies}), indent=2))


if __name__ == '__main__':
    main()
