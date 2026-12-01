# Nightmare Spell: balanced ridge detector + native router + 50/50 experts

Balanced multiscale dark-ridge proposals + native 256px router; stride 192, original/H-flip/V-flip TTA, Hann blending

All 106 validation frames; Pooled over every nonempty annotator drawing; organizer all-pairs IoU > 0.5.

## Saved model comparison

| Model | PQ | Matched IoU (SQ) | Pixel IoU |
|---|---:|---:|---:|
| base | 0.364580 | 0.673282 | 0.498322 |
| small | 0.351626 | 0.675348 | 0.467601 |
| large | 0.343150 | 0.662884 | 0.471333 |
| size_rule | 0.375402 | 0.677848 | 0.497899 |
| small_controls_band | 0.377598 | 0.676992 | 0.500613 |
| primary_only | 0.393176 | 0.678157 | 0.495063 |
| learned_primary_and_supplement | 0.407800 | 0.681230 | 0.492937 |
| supplements_at_primary_cutoff | 0.393411 | 0.678457 | 0.494729 |
| primary_only_at_supplement_cutoff | 0.407039 | 0.680917 | 0.492192 |
| pixel_gate | 0.366936 | 0.672259 | 0.499009 |

## Change from original router (same frozen selector policy)

| Metric | Original router | Balanced ridge + native router | Change |
|---|---:|---:|---:|
| pq | 0.408240 | 0.407039 | -0.001200 |
| precision | 0.580430 | 0.578947 | -0.001483 |
| recall | 0.619462 | 0.617880 | -0.001582 |
| tp | 783.000000 | 781.000000 | -2.000000 |
| fp | 566.000000 | 568.000000 | +2.000000 |
| fn | 481.000000 | 483.000000 | +2.000000 |
| Routed tiles | 7929 | 4911 | -3018 |

All expert, pixel-gate and filament-selector weights, segmentation settings and the illustrated selector policy are frozen. Only crop selection changed. This policy was explicitly chosen after the earlier coverage study; these remain diagnostic development validation results.

Illustrated mixed model: **primary_only_at_supplement_cutoff**. Frozen baseline selector policy; only crop routing changed. No weights, segmentation thresholds, or selector cutoffs refitted; no validation tuning.

## Mixed model by filament size (native mask pixels)

| Area | PQ | Pixel IoU | Matched IoU (SQ) | Mean best GT IoU | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1-99 | 0.000000 | 0.000000 | 0.000000 | 0.006657 | 0 | 0 | 1 |
| 100-474 | 0.330705 | 0.274769 | 0.683959 | 0.387235 | 88 | 95 | 93 |
| 475-2000 | 0.412326 | 0.390951 | 0.672766 | 0.504753 | 471 | 368 | 227 |
| 2001-2499 | 0.426521 | 0.330495 | 0.702505 | 0.521383 | 51 | 31 | 35 |
| 2500+ | 0.437966 | 0.435088 | 0.695367 | 0.499017 | 171 | 74 | 127 |

TP/FN attributed to GT area; globally unmatched FP attributed to predicted area. matched_iou_sq averages qualifying pairs; mean_best_gt_iou includes misses as zero. Band pixel IoU pools mask intersection/union, assigning qualifying predictions to their highest-IoU GT area band and all other predictions to their own area band.

## Nine inference walkthroughs

Three PQ scores closest to arithmetic mean of all image PQ scores. Mean per-image PQ: 0.386436.

Full-frame scores include all annotators; each annotator error overlay is shown separately.

### Highest — 20180804234530Lh.jpeg — PQ 0.771377

![Inference walkthrough](highest_20180804234530Lh_walkthrough.png)

### Highest — 20151013144654Bh.jpeg — PQ 0.748132

![Inference walkthrough](highest_20151013144654Bh_walkthrough.png)

### Highest — 20210812044930Lh.jpeg — PQ 0.623110

![Inference walkthrough](highest_20210812044930Lh_walkthrough.png)

### Average — 20170702133730Ch.jpeg — PQ 0.384523

![Inference walkthrough](average_20170702133730Ch_walkthrough.png)

### Average — 20110728084714Th.jpeg — PQ 0.382608

![Inference walkthrough](average_20110728084714Th_walkthrough.png)

### Average — 20150315082034Lh.jpeg — PQ 0.391551

![Inference walkthrough](average_20150315082034Lh_walkthrough.png)

### Worst — 20200116073250Uh.jpeg — PQ 0.000000

![Inference walkthrough](worst_20200116073250Uh_walkthrough.png)

### Worst — 20200110073230Lh.jpeg — PQ 0.000000

![Inference walkthrough](worst_20200110073230Lh_walkthrough.png)

### Worst — 20180801232450Bh.jpeg — PQ 0.000000

![Inference walkthrough](worst_20180801232450Bh_walkthrough.png)

## Reproducibility

All 106 candidate caches were verified with the checkpoint/code hash and image identity. The nine illustrated frames were freshly inferred and checked against cached PQ. Existing checkpoints and calibration settings were used without retraining. The snapshotted balanced ridge detector and native 256px router replaced the original router. The original experts, pixel gate and filament selector were kept frozen, as was the baseline selector policy. No weights or cutoffs were fitted on validation data.
