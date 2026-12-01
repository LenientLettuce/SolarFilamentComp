# Single-mask versus combined-fragment area

All 242 matched split/merge comparison groups. Quartiles rank the ratio of single-mask area to the union area of its matching fragments. Unmatched filaments are excluded.

![Scatter plots](split_area_ratio_scatter.png)

| Ratio quartile | Ratio range | Groups | Mean single-mask pixels | Mean combined-fragment pixels | Mean ratio |
|---|---:|---:|---:|---:|---:|
| Q1 | 0.49–1.14× | 61 | 4,693 | 5,042 | 0.94× |
| Q2 | 1.14–1.45× | 60 | 4,699 | 3,596 | 1.29× |
| Q3 | 1.45–1.99× | 60 | 4,721 | 2,839 | 1.68× |
| Q4 | 1.99–8.47× | 61 | 8,233 | 2,850 | 3.17× |

Pixels are foreground mask pixels at native 2048 × 2048 resolution, not bounding-box areas. Combined-fragment area is the union, so overlapping fragment pixels count once. A ratio below 1 means the fragments collectively cover more area than the single annotation. Mean ratio is the average of per-group ratios, which differs from dividing the two mean pixel counts.

The highlighted case is 20110502063154Uh.jpeg: 17,037 single-mask pixels / 2,011 combined-fragment pixels = 8.47×.

Groups are comparison events across annotation-set pairs; a filament on a three-drawing image can participate in more than one comparison. Each group receives equal weight.

[Quartile statistics CSV](split_area_ratio_quartiles.csv) · [All groups with quartile labels](split_area_ratios_with_quartiles.csv) · [Vector plot](split_area_ratio_scatter.svg)

Reproduce with `.venv/Scripts/python.exe eda/annotation_agreement/plot_split_area_ratios.py`.
