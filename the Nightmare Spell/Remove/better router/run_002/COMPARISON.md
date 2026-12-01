# Final comparison: better router

**24 epochs. No segmentation inference or PQ. No validation gradient updates.**

106 validation frames / 1,264 annotator instances. Percentages count instances with at least 90% or 99% of their mask pixels inside the union of selected tile footprints.

| Method | Total tiles | Tiles/frame | >=90% covered | >=99% covered | Empty tiles |
|---|---:|---:|---:|---:|---:|
| Existing CLAHE + seeds | 4762 | 44.92 | 97.15% | 96.36% | 46.09% |
| Existing 64px router | 7929 | 74.80 | 100.00% | 99.92% | 72.01% |
| Native router (95% tile recall) | 5851 | 55.20 | 100.00% | 100.00% | 62.96% |
| Balanced ridge detector + native router | 4911 | 46.33 | 99.37% | 99.21% | 56.79% |
| Conservative ridge detector + native router | 7302 | 68.89 | 100.00% | 100.00% | 69.82% |
| Aggressive ridge detector + native router | 3633 | 34.27 | 96.52% | 96.12% | 45.09% |
| ridge_strict | 4138 | 39.04 | 96.52% | 96.12% | 50.72% |
| ridge_balanced | 6588 | 62.15 | 99.37% | 99.21% | 66.88% |
| ridge_sensitive | 9624 | 90.79 | 100.00% | 100.00% | 76.72% |

High-coverage choice from tuning: **ridge_sensitive_native_0.98**.

Fewest tiles while matching legacy CLAHE tuning coverage: **ridge_strict_native_0.95**.

The native 95% tile-recall operating point is shown as a fixed calibrated comparison; its perfect coverage on these validation frames is not a guarantee on unseen data.

The first noise-normalized detector was too broad (97–102 tiles/frame). The refined detector adds multiscale dark-ridge coherence and fills interior holes in the solar-disk outline. More selective presets reduce tile counts but miss filaments; all presets and their router combinations remain in the CSV/JSON reports.

The CLAHE baseline uses its real default stride-256 grid plus centered seed crops. Other methods use a common stride-192 grid of 121 native 256px tiles. This compares complete crop-selection policies at their measured tile counts, rather than isolating the effect of stride.

The aggressive setting covers only 93.41% of small instances at the 90% mask-coverage criterion, versus 100% for legacy CLAHE. Its lower total tile count should not be treated as an across-the-board improvement. The balanced ridge/router preset covers 98.90% of small instances at that criterion.

Splits: 481 training, 60 tuning, 60 calibration, 106 validation, all file-disjoint. The detector revision followed the first diagnostic comparison; the same validation set was reused for reporting. Detector presets and policy selection use tuning files only; cutoff calibration uses calibration files only. The 24-epoch weights remain frozen.

Seven tests pass, including dark structures in noise, split isolation, overlap geometry, and exact agreement of sparse/dense coverage calculations on real calibration masks. `weights_audit.json` verifies original-router immutability and checkpoint provenance.
