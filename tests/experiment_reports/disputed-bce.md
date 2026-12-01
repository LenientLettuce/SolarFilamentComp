# Disputed BCE targets

Implementation and run configuration are in [Filament_Disputed_BCE_AB_Test.ipynb](../Filament_Disputed_BCE_AB_Test.ipynb), [bce_targets.py](../../pipeline/bce_targets.py).

Both runs with a pooled comparison improved PQ under the treatment. The 17:37 and 17:38 launches have no saved comparison table.

| Run | Metric | Control | Treatment | Change |
| --- | --- | --- | --- | --- |
| full_20261111T164443Z_fd92e4a0 | Pooled PQ | 0.327382 | 0.346179 | 0.018797 |
| full_20261111T164443Z_fd92e4a0 | TP | 197 | 207 | 10 |
| full_20261111T164443Z_fd92e4a0 | FP | 205 | 189 | -16 |
| full_20261111T164443Z_fd92e4a0 | FN | 195 | 185 | -10 |
| full_20261111T164443Z_fd92e4a0 | Matched IoU | 0.659749 | 0.658911 | -0.000839 |
| full_20261111T164443Z_fd92e4a0 | Recall <150 px (n=0) | — | — | — |
| full_20261111T164443Z_fd92e4a0 | Recall 150–474 px (n=54) | 0.259259 | 0.296296 | 0.037037 |
| full_20261111T164443Z_fd92e4a0 | Recall 475–999 px (n=101) | 0.613861 | 0.663366 | 0.049505 |
| full_20261111T164443Z_fd92e4a0 | Recall ≥1000 px (n=237) | 0.510549 | 0.523207 | 0.012658 |
| full_20261111T181828Z_e74f6505 | Pooled PQ | 0.37186 | 0.379907 | 0.008046 |
| full_20261111T181828Z_e74f6505 | TP | 462 | 468 | 6 |
| full_20261111T181828Z_e74f6505 | FP | 399 | 394 | -5 |
| full_20261111T181828Z_e74f6505 | FN | 343 | 337 | -6 |
| full_20261111T181828Z_e74f6505 | Matched IoU | 0.670476 | 0.676607 | 0.006132 |
| full_20261111T181828Z_e74f6505 | Recall <150 px (n=3) | 0 | 0 | 0 |
| full_20261111T181828Z_e74f6505 | Recall 150–474 px (n=106) | 0.339623 | 0.301887 | -0.037736 |
| full_20261111T181828Z_e74f6505 | Recall 475–999 px (n=233) | 0.660944 | 0.669528 | 0.008584 |
| full_20261111T181828Z_e74f6505 | Recall ≥1000 px (n=463) | 0.587473 | 0.604752 | 0.017279 |
