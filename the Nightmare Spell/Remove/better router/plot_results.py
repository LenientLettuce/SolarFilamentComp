"""Create static coverage/compute figures from a completed experiment."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=Path(__file__).resolve().parent / 'run_002')
    args = parser.parse_args()
    report = json.loads((args.run / 'coverage_report.json').read_text())
    rows = report['results']['validation']
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), layout='constrained')
    for ax, metric, title in zip(axes, ('instance_90_pct', 'instance_99_pct'),
                                ('At least 90% of each instance covered', 'At least 99% of each instance covered')):
        for policy, row in rows.items():
            if policy == 'all_grid':
                continue
            color = ('#475569' if policy in ('clahe_seeded', 'old_router') else
                     '#e87924' if policy.startswith('detector_') else
                     '#087f8c' if policy.startswith('native_') else '#a78bca')
            marker = 's' if policy in ('clahe_seeded', 'old_router') else 'o'
            ax.scatter(row['tiles_per_frame'], row[metric], c=color, marker=marker,
                       s=65 if marker == 's' else 32, alpha=.85)
            if policy in ('clahe_seeded', 'old_router', report['recommended_policy'],
                          'native_0.995', 'detector_sensitive', 'sensitive_native_0.995'):
                label = policy.replace('clahe_seeded', 'CLAHE + seeds').replace('old_router', 'Old router')
                ax.annotate(label, (row['tiles_per_frame'], row[metric]), xytext=(5, 5),
                            textcoords='offset points', fontsize=7)
        ax.set(xlabel='Selected tiles per frame (lower uses less compute)',
               ylabel='Filament instances covered (%)', title=title)
        ax.grid(alpha=.2)
    fig.suptitle('106 validation frames • tile-footprint coverage only • no segmentation/PQ')
    fig.savefig(args.run / 'coverage_vs_tiles.png', dpi=180)
    plt.close(fig)
    bands = ['1-474', '475-2000', '2001+']
    policies = ['clahe_seeded', 'old_router', 'native_0.995', 'detector_sensitive',
                'sensitive_native_0.995', report['recommended_policy']]
    policies = list(dict.fromkeys(policies))
    lines = ['# Coverage by filament size', '',
             'Percentage of annotator instances with at least 90% of mask pixels inside selected tiles.', '',
             '| Policy | 1–474 pixels | 475–2000 pixels | 2001+ pixels |',
             '|---|---:|---:|---:|']
    for policy in policies:
        values = [rows[policy]['bands'][b]['instance_90_pct'] for b in bands]
        lines.append('| ' + policy + ' | ' + ' | '.join(f'{v:.2f}%' if v is not None else 'N/A' for v in values) + ' |')
    (args.run / 'SIZE_BANDS.md').write_text('\n'.join(lines) + '\n', encoding='utf8')
    print(args.run / 'coverage_vs_tiles.png')


if __name__ == '__main__':
    main()
