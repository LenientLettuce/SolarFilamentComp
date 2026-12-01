# MOAB full validation

Router-selected 256px native tiles, stride 192, original/H-flip/V-flip TTA, Hann blending

All 106 validation frames; Pooled over every nonempty annotator drawing; organizer all-pairs IoU > 0.5.

## Saved model comparison

| Model | PQ | Matched IoU (SQ) | Pixel IoU |
|---|---:|---:|---:|
| base | 0.339107 | 0.662506 | 0.493903 |
| small | 0.337238 | 0.672720 | 0.455660 |
| large | 0.312070 | 0.650956 | 0.454660 |
| size_rule | 0.340583 | 0.667655 | 0.490804 |
| small_controls_band | 0.354980 | 0.669254 | 0.485089 |
| primary_only | 0.377751 | 0.670090 | 0.457474 |
| learned_primary_and_supplement | 0.371341 | 0.672601 | 0.418428 |
| supplements_at_primary_cutoff | 0.379391 | 0.669308 | 0.457541 |
| primary_only_at_supplement_cutoff | 0.368312 | 0.673302 | 0.416814 |
| pixel_gate | 0.338755 | 0.662741 | 0.494337 |

Illustrated mixed model: **supplements_at_primary_cutoff**. Strongest mixed variant in the pre-existing saved validation report; no new tuning.

## Mixed model by filament size (native mask pixels)

| Area | PQ | Matched IoU (SQ) | Mean best GT IoU | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| 1-99 | 0.000000 | 0.000000 | 0.000000 | 0 | 0 | 1 |
| 100-474 | 0.331368 | 0.675768 | 0.374641 | 89 | 93 | 92 |
| 475-2000 | 0.385579 | 0.662544 | 0.458658 | 426 | 340 | 272 |
| 2001-2499 | 0.387165 | 0.703937 | 0.452695 | 44 | 30 | 42 |
| 2500+ | 0.394320 | 0.674636 | 0.441571 | 147 | 58 | 151 |

TP/FN attributed to GT area; globally unmatched FP attributed to predicted area. matched_iou_sq averages qualifying pairs; mean_best_gt_iou includes misses as zero.

The smoke run checked the training and routing workflow. The full report used the local-001 checkpoints on 106 held-out frames. See the [runner](run.py) and [validation script](validation_report.py).
