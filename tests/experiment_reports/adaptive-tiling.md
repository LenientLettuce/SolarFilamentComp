# Adaptive tiling

Implementation and run configuration are in [Filament_Adaptive_Tiling_Comparison.ipynb](../Filament_Adaptive_Tiling_Comparison.ipynb).

The 17:42 pilot recorded one grid epoch. Compare variants within each run because the tune tile counts differ across runs.

| Run | Variant | Epochs recorded | Best epoch | Best tune Dice |
| --- | --- | --- | --- | --- |
| adaptive_20261024_165544 | grid | 10 | 10 | 0.716325 |
| adaptive_20261024_165544 | adaptive | 10 | 10 | 0.74644 |
| adaptive_20261024_174225 | grid | 1 | 1 | 0.652062 |
| adaptive_20261024_175724 | grid | 10 | 7 | 0.723337 |
| adaptive_20261024_175724 | adaptive | 10 | 10 | 0.744733 |
