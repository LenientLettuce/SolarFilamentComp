# Measured tables

Batch 2; milliseconds per batch; memory in GiB; Conv2d MACs per tile.

| Variant | Compile | Conv GMAC | Params M | Train ms (block range) | Tiles/s | Allocated | Reserved | Single / TTA ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| combined20_12 | True | 2.13 | 1.891 | 36.47 (32.91–36.58) | 54.8 | 0.211 | 0.287 | 4.00 / 10.11 |
| combined20_12 | False | 2.13 | 1.891 | 39.27 (39.19–39.28) | 50.9 | 0.244 | 0.312 | 8.22 / 24.81 |
| narrow16_8 | False | 4.81 | 1.363 | 44.42 (44.40–44.55) | 45.0 | 0.386 | 0.512 | 8.07 / 24.03 |
| narrow20_12 | True | 9.39 | 2.212 | 43.42 (43.14–43.73) | 46.1 | 0.380 | 0.518 | 6.69 / 20.49 |
| narrow20_12 | False | 9.39 | 2.212 | 66.02 (65.82–66.31) | 30.3 | 0.529 | 0.709 | 12.99 / 38.15 |
| native_bn20 | False | 19.36 | 2.643 | 49.42 (49.40–49.48) | 40.5 | 0.648 | 0.824 | 16.59 / 49.16 |
| pointwise20 | False | 10.66 | 2.259 | 89.31 (88.91–89.38) | 22.4 | 0.564 | 0.746 | 14.60 / 43.34 |
| project_first20 | True | 10.70 | 2.643 | 28.22 (27.04–28.24) | 70.9 | 0.280 | 0.424 | 6.33 / 17.99 |
| project_first20 | False | 10.70 | 2.643 | 66.89 (66.86–67.13) | 29.9 | 0.342 | 0.408 | 9.00 / 27.18 |
| reference16 | False | 12.41 | 1.693 | 69.86 (69.70–70.08) | 28.6 | 0.490 | 0.621 | 11.35 / 33.41 |
| reference20 | True | 19.36 | 2.643 | 58.49 (58.28–58.50) | 34.2 | 0.494 | 0.736 | 9.24 / 27.84 |
| reference20 | False | 19.36 | 2.643 | 100.65 (100.50–101.11) | 19.9 | 0.648 | 0.824 | 16.88 / 50.38 |
| reference20 NCHW | False | 19.36 | 2.643 | 88.43 (88.22–88.53) | 22.6 | 0.645 | 0.715 | 16.35 / 48.79 |
| separable20 | False | 12.48 | 2.327 | 92.71 (92.41–92.75) | 21.6 | 0.572 | 0.758 | 14.86 / 44.21 |

## Eager profile kernel attribution

Three training steps. Kernel-name grouping is heuristic; sums use kernel events only, excluding nested CPU/GPU annotations to avoid double counting. Profiling overhead is excluded from benchmark timings.

| Variant | BatchNorm % | Convolution/GEMM % | Resampling/pooling % | Other % |
|---|---:|---:|---:|---:|
| combined20_12 | 66.7 | 13.2 | 7.2 | 12.9 |
| native_bn20 | 5.8 | 38.6 | 24.4 | 31.2 |
| project_first20 | 63.3 | 17.2 | 4.6 | 14.9 |
| reference20 | 52.8 | 21.7 | 11.6 | 14.0 |
| reference20 NCHW | 2.5 | 21.7 | 53.6 | 22.3 |

## Short learning checks

Three epochs, batch 8, 1,790 training and 209 positive validation tiles; these do not establish converged accuracy.

| Variant | Epoch | Train loss | Val loss | Tile Dice | Pooled recall | Small-target Dice | Train seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| combined20_12 | 1 | 0.6057 | 0.4917 | 0.4243 | 0.4903 | 0.0244 | 44.1 |
| combined20_12 | 2 | 0.3970 | 0.4129 | 0.4603 | 0.5004 | 0.0714 | 36.8 |
| combined20_12 | 3 | 0.3551 | 0.3921 | 0.4819 | 0.5115 | 0.0776 | 36.6 |
| narrow20_12 | 1 | 0.5626 | 0.4547 | 0.4447 | 0.4940 | 0.0307 | 65.1 |
| narrow20_12 | 2 | 0.3812 | 0.4183 | 0.4514 | 0.4978 | 0.0369 | 64.1 |
| narrow20_12 | 3 | 0.3512 | 0.3853 | 0.4879 | 0.5444 | 0.0564 | 64.0 |
| project_first20 | 1 | 0.5235 | 0.4335 | 0.4387 | 0.4981 | 0.0313 | 63.6 |
| project_first20 | 2 | 0.3675 | 0.3839 | 0.4959 | 0.5277 | 0.0743 | 63.6 |
| project_first20 | 3 | 0.3459 | 0.3883 | 0.4792 | 0.5154 | 0.0461 | 64.1 |
| reference20 | 1 | 0.5214 | 0.4272 | 0.4485 | 0.4799 | 0.0326 | 99.9 |
| reference20 | 2 | 0.3659 | 0.3967 | 0.4795 | 0.5419 | 0.1185 | 98.8 |
| reference20 | 3 | 0.3448 | 0.3953 | 0.4729 | 0.4860 | 0.0475 | 99.2 |

## Full-frame checks

11 held-out files, fixed threshold 0.5, seeded crops and three-view TTA; original targets scored per drawing.

| Variant | PQ | Pooled Dice | Precision | Recall | FPR | Mean file Dice | Probability prediction s / 11 files |
|---|---:|---:|---:|---:|---:|---:|---:|
| combined20_12 | 0.1607 | 0.5726 | 0.6115 | 0.5383 | 0.001150 | 0.5471 | 18.75 |
| narrow20_12 | 0.1665 | 0.6020 | 0.6411 | 0.5674 | 0.001068 | 0.5792 | 22.45 |
| project_first20 | 0.1649 | 0.5905 | 0.6425 | 0.5463 | 0.001023 | 0.5726 | 18.41 |
| reference20 | 0.1464 | 0.5826 | 0.6773 | 0.5112 | 0.000819 | 0.5644 | 26.97 |

Paired bootstrap over files (5,000 resamples), conditional on these single-seed checkpoints; this does not measure training-seed uncertainty.

| Variant vs reference20 | Mean file-Dice delta | Conditional 95% interval |
|---|---:|---:|
| combined20_12 | -0.0174 | [-0.0340, -0.0013] |
| narrow20_12 | +0.0147 | [-0.0060, +0.0414] |
| project_first20 | +0.0082 | [-0.0026, +0.0204] |
