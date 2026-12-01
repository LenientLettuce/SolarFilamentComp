# Better router: instance coverage versus tile count

No segmentation models were run; these are tile-footprint coverage metrics, not PQ.

Router training: 481 files; tuning: 60; calibration: 60; final validation: 106. All file-disjoint.

Each annotator filament is counted separately. A 90% covered instance has at least 90% of its native mask pixels inside the union of selected tiles. Empty tiles overlap no annotation from any annotator.

CLAHE baseline uses the existing seeded planner at its default stride 256, including its centered crops. All other policies use the same 121 overlapping 256px tiles at stride 192. Tile count therefore includes every expert request, including overlaps.

Native router cutoffs target 95%, 98%, or 99.5% occupied-tile recall on calibration files; they are not coverage percentages.

| Policy | Total tiles | Tiles/frame | â‰¥50% instances | â‰¥90% instances | â‰¥99% instances | Empty tiles |
|---|---:|---:|---:|---:|---:|---:|
| all_grid | 12826 | 121.00 | 100.00% | 100.00% | 100.00% | 82.50% |
| clahe_seeded | 4762 | 44.92 | 98.34% | 97.15% | 96.36% | 46.09% |
| old_router | 7929 | 74.80 | 100.00% | 100.00% | 99.92% | 72.01% |
| detector_sensitive | 10862 | 102.47 | 100.00% | 100.00% | 100.00% | 79.33% |
| detector_balanced | 10757 | 101.48 | 100.00% | 100.00% | 100.00% | 79.13% |
| detector_strict | 10305 | 97.22 | 100.00% | 100.00% | 100.00% | 78.23% |
| native_0.95 | 5851 | 55.20 | 100.00% | 100.00% | 100.00% | 62.96% |
| sensitive_native_0.95 | 5851 | 55.20 | 100.00% | 100.00% | 100.00% | 62.96% |
| balanced_native_0.95 | 5850 | 55.19 | 100.00% | 100.00% | 100.00% | 62.96% |
| strict_native_0.95 | 5818 | 54.89 | 100.00% | 100.00% | 100.00% | 62.77% |
| native_0.98 | 7418 | 69.98 | 100.00% | 100.00% | 100.00% | 70.25% |
| sensitive_native_0.98 | 7418 | 69.98 | 100.00% | 100.00% | 100.00% | 70.25% |
| balanced_native_0.98 | 7412 | 69.92 | 100.00% | 100.00% | 100.00% | 70.22% |
| strict_native_0.98 | 7339 | 69.24 | 100.00% | 100.00% | 100.00% | 69.94% |
| native_0.995 | 8921 | 84.16 | 100.00% | 100.00% | 100.00% | 75.00% |
| sensitive_native_0.995 | 8917 | 84.12 | 100.00% | 100.00% | 100.00% | 74.99% |
| balanced_native_0.995 | 8911 | 84.07 | 100.00% | 100.00% | 100.00% | 74.97% |
| strict_native_0.995 | 8790 | 82.92 | 100.00% | 100.00% | 100.00% | 74.64% |

Tuning-selected recommendation: **strict_native_0.98**.

Fewest tuning tiles with 90% and 99% instance coverage within 0.5 percentage points of old router. Calibration thresholds fixed independently.

The original router was trained on a larger pool than the new router. Its comparison is still on the same unseen 106 validation files. New expert weights were not loaded. No existing checkpoint or inference default was changed.
