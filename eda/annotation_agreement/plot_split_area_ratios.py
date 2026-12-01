"""Plot every matched split/merge group and summarize pixel areas by ratio quartile."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

OUT = Path(__file__).resolve().parent
d = pd.read_csv(OUT / 'split_extent_diagnostics.csv')
assert len(d) == 242 and d.type.eq('split_merge').all()
assert np.allclose(d.whole_to_frag_area, d.whole_area / d.fragment_area)
d['fragment_count'] = d[['n_a', 'n_b']].max(axis=1)
d['quartile'], cuts = pd.qcut(d.whole_to_frag_area, 4, labels=['Q1', 'Q2', 'Q3', 'Q4'], retbins=True)
summary = d.groupby('quartile', observed=True).agg(
    groups=('file', 'size'),
    min_ratio=('whole_to_frag_area', 'min'), max_ratio=('whole_to_frag_area', 'max'),
    mean_ratio=('whole_to_frag_area', 'mean'),
    mean_single_mask_pixels=('whole_area', 'mean'),
    mean_combined_fragment_pixels=('fragment_area', 'mean'),
    mean_fragment_count=('fragment_count', 'mean'),
    median_single_mask_pixels=('whole_area', 'median'),
    median_combined_fragment_pixels=('fragment_area', 'median'),
)
summary.to_csv(OUT / 'split_area_ratio_quartiles.csv')
d.to_csv(OUT / 'split_area_ratios_with_quartiles.csv', index=False)

colors = dict(zip(['Q1', 'Q2', 'Q3', 'Q4'], ['#2878b5', '#2e9f85', '#e4a32b', '#ca4967']))
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
low = min(d.whole_area.min(), d.fragment_area.min()) * .7
high = max(d.whole_area.max(), d.fragment_area.max()) * 1.6
x = np.geomspace(low, high, 300)
for ratio, style in [(1, '-'), (2, '--'), (4, ':'), (8, '-.')]:
    axes[0].plot(x, x * ratio, color='#7d8792', ls=style, lw=1, alpha=.8,
                 label=f'{ratio}× single / fragments')
for q, sub in d.groupby('quartile', observed=True):
    axes[0].scatter(sub.fragment_area, sub.whole_area, color=colors[str(q)],
                    s=32, alpha=.78, edgecolors='white', linewidths=.35, zorder=3)
axes[0].set(xscale='log', yscale='log', xlim=(low, high), ylim=(low, high),
    xlabel='Combined fragments: union area (pixels)', ylabel='Single annotation: mask area (pixels)',
    title='Actual mask sizes for every split/merge group')
axes[0].legend(loc='lower right', fontsize=8)
axes[0].set_aspect('equal', adjustable='box')
axes[0].grid(which='major', alpha=.12)

ranked = d.sort_values('whole_to_frag_area').reset_index(drop=True)
ranked['rank'] = np.arange(1, len(ranked)+1)
for q, sub in ranked.groupby('quartile', observed=True):
    axes[1].scatter(sub['rank'], sub.whole_to_frag_area, color=colors[str(q)], s=24, alpha=.85, zorder=3)
for cut in cuts[1:-1]:
    axes[1].axhline(cut, color='#a1a9b2', lw=.8, ls=':', alpha=.8)
axes[1].axhline(1, color='#485562', lw=1, ls='--')
axes[1].text(5, 1.12, 'Equal total area', fontsize=8, color='#485562')
for count in d.groupby('quartile', observed=True).size().cumsum().iloc[:-1]:
    axes[1].axvline(count+.5, color='#dddddd', lw=.8)
axes[1].set(xlabel='Comparison groups ranked by area ratio', ylabel='Single-mask area / combined-fragment area',
    title='How much larger is the single annotation?', xlim=(0, 249), ylim=(0, 9.4))
axes[1].yaxis.set_major_formatter(FuncFormatter(lambda value, pos: f'{value:g}×'))
axes[1].grid(axis='y', alpha=.12)

extreme = ranked.iloc[-1]
axes[0].scatter([extreme.fragment_area], [extreme.whole_area], s=120, facecolors='none', edgecolors='#222222', lw=1.3, zorder=4)
axes[0].annotate('8.47× case', (extreme.fragment_area, extreme.whole_area),
    xytext=(20, 12), textcoords='offset points', fontsize=9,
    arrowprops={'arrowstyle': '-', 'color': '#333333'})
axes[1].annotate(f"8.47×\n{int(extreme.whole_area):,} / {int(extreme.fragment_area):,} px",
    (extreme['rank'], extreme.whole_to_frag_area), xytext=(-145, -8), textcoords='offset points',
    fontsize=9, arrowprops={'arrowstyle': '->', 'color': '#333333'})
fig.suptitle('242 matched split/merge comparisons • Quartiles based on single-mask / fragment-union area ratio', fontsize=12)
handles = [Line2D([0], [0], marker='o', ls='', color=colors[q], label=f'{q}: {cuts[i]:.2f}–{cuts[i+1]:.2f}×')
           for i, q in enumerate(colors)]
fig.legend(handles=handles, loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(.5, .005), fontsize=9)
fig.tight_layout(rect=(0, .07, 1, .94))
fig.savefig(OUT / 'split_area_ratio_scatter.png', dpi=180)
fig.savefig(OUT / 'split_area_ratio_scatter.svg')
plt.close(fig)

assert summary.groups.sum() == 242
assert np.isclose(np.average(summary.mean_single_mask_pixels, weights=summary.groups), d.whole_area.mean())
lines = [
    '# Single-mask versus combined-fragment area', '',
    'All 242 matched split/merge comparison groups. Quartiles rank the ratio of single-mask area to the union area of its matching fragments. Unmatched filaments are excluded.', '',
    '![Scatter plots](split_area_ratio_scatter.png)', '',
    '| Ratio quartile | Ratio range | Groups | Mean single-mask pixels | Mean combined-fragment pixels | Mean ratio |',
    '|---|---:|---:|---:|---:|---:|',
]
for i, (q, row) in enumerate(summary.iterrows()):
    lines.append(f'| {q} | {cuts[i]:.2f}–{cuts[i+1]:.2f}× | {int(row.groups)} | {row.mean_single_mask_pixels:,.0f} | {row.mean_combined_fragment_pixels:,.0f} | {row.mean_ratio:.2f}× |')
lines += ['',
    'Pixels are foreground mask pixels at native 2048 × 2048 resolution, not bounding-box areas. Combined-fragment area is the union, so overlapping fragment pixels count once. A ratio below 1 means the fragments collectively cover more area than the single annotation. Mean ratio is the average of per-group ratios, which differs from dividing the two mean pixel counts.', '',
    f'The highlighted case is {extreme.file}: {int(extreme.whole_area):,} single-mask pixels / {int(extreme.fragment_area):,} combined-fragment pixels = {extreme.whole_to_frag_area:.2f}×.', '',
    'Groups are comparison events across annotation-set pairs; a filament on a three-drawing image can participate in more than one comparison. Each group receives equal weight.', '',
    '[Quartile statistics CSV](split_area_ratio_quartiles.csv) · [All groups with quartile labels](split_area_ratios_with_quartiles.csv) · [Vector plot](split_area_ratio_scatter.svg)', '',
    'Reproduce with `.venv/Scripts/python.exe eda/annotation_agreement/plot_split_area_ratios.py`.',
]
(OUT / 'SPLIT_AREA_QUARTILES.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
print(summary.to_string())
print('Quartile boundaries:', cuts.tolist())
print('Extreme:', extreme[['file','whole_area','fragment_area','whole_to_frag_area']].to_dict())
