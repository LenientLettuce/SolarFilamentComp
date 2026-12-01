# Instance coverage by size

At least 90% of each instance mask inside selected tiles.

| Method | Small: 1–474px | Medium: 475–2000px | Large: 2001+px |
|---|---:|---:|---:|
| Existing CLAHE + seeds | 100.00% | 97.71% | 94.79% |
| Existing 64px router | 100.00% | 100.00% | 100.00% |
| Native router (95% tile recall) | 100.00% | 100.00% | 100.00% |
| Balanced ridge detector + native router | 98.90% | 99.28% | 99.74% |
| Conservative ridge detector + native router | 100.00% | 100.00% | 100.00% |
| Aggressive ridge detector + native router | 93.41% | 95.99% | 98.96% |
