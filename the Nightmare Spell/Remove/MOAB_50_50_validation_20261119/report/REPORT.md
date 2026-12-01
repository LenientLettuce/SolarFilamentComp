# Nightmare Spell: 50/50 UNet3+ experts + MOAB helper models

Router-selected 256px native tiles, stride 192, original/H-flip/V-flip TTA, Hann blending

All 106 validation frames; Pooled over every nonempty annotator drawing; organizer all-pairs IoU > 0.5.

## Saved model comparison

| Model | PQ | Matched IoU (SQ) | Pixel IoU |
|---|---:|---:|---:|
| base | 0.365126 | 0.673358 | 0.498289 |
| small | 0.353067 | 0.675580 | 0.468269 |
| large | 0.343293 | 0.663279 | 0.470821 |
| size_rule | 0.375971 | 0.677992 | 0.498220 |
| small_controls_band | 0.379005 | 0.677223 | 0.501469 |
| primary_only | 0.394179 | 0.678732 | 0.495415 |
| learned_primary_and_supplement | 0.408999 | 0.681492 | 0.493119 |
| supplements_at_primary_cutoff | 0.394412 | 0.679030 | 0.495081 |
| primary_only_at_supplement_cutoff | 0.408240 | 0.681181 | 0.492374 |
| pixel_gate | 0.367487 | 0.672360 | 0.498983 |

Illustrated mixed model: **primary_only_at_supplement_cutoff**. Best of the four frozen MOAB selector policies on the 12 calibration images; no weights refitted and no validation tuning. These training images were seen by the 50/50 experts; the 106 validation images were excluded from all training.

## Mixed model by filament size (native mask pixels)

| Area | PQ | Pixel IoU | Matched IoU (SQ) | Mean best GT IoU | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1-99 | 0.000000 | 0.000000 | 0.000000 | 0.006657 | 0 | 0 | 1 |
| 100-474 | 0.335887 | 0.280619 | 0.684984 | 0.391518 | 89 | 93 | 92 |
| 475-2000 | 0.413090 | 0.391574 | 0.673021 | 0.505893 | 472 | 368 | 226 |
| 2001-2499 | 0.426521 | 0.330612 | 0.702505 | 0.521383 | 51 | 31 | 35 |
| 2500+ | 0.437965 | 0.435045 | 0.695366 | 0.499010 | 171 | 74 | 127 |

TP/FN attributed to GT area; globally unmatched FP attributed to predicted area. matched_iou_sq averages qualifying pairs; mean_best_gt_iou includes misses as zero. Band pixel IoU pools mask intersection/union, assigning qualifying predictions to their highest-IoU GT area band and all other predictions to their own area band.

## Nine inference walkthroughs

Three PQ scores closest to arithmetic mean of all image PQ scores. Mean per-image PQ: 0.387774.

Full-frame scores include all annotators; each annotator error overlay is shown separately.

### Highest — 20180804234530Lh.jpeg — PQ 0.771377

![Inference walkthrough](highest_20180804234530Lh_walkthrough.png)

### Highest — 20151013144654Bh.jpeg — PQ 0.748132

![Inference walkthrough](highest_20151013144654Bh_walkthrough.png)

### Highest — 20210812044930Lh.jpeg — PQ 0.623110

![Inference walkthrough](highest_20210812044930Lh_walkthrough.png)

### Average — 20170702133730Ch.jpeg — PQ 0.384523

![Inference walkthrough](average_20170702133730Ch_walkthrough.png)

### Average — 20150315082034Lh.jpeg — PQ 0.391551

![Inference walkthrough](average_20150315082034Lh_walkthrough.png)

### Average — 20110728084714Th.jpeg — PQ 0.382608

![Inference walkthrough](average_20110728084714Th_walkthrough.png)

### Worst — 20200116073250Uh.jpeg — PQ 0.000000

![Inference walkthrough](worst_20200116073250Uh_walkthrough.png)

### Worst — 20200110073230Lh.jpeg — PQ 0.000000

![Inference walkthrough](worst_20200110073230Lh_walkthrough.png)

### Worst — 20180801232450Bh.jpeg — PQ 0.000000

![Inference walkthrough](worst_20180801232450Bh_walkthrough.png)

## Reproducibility

All 106 candidate caches were verified with the checkpoint/code hash and image identity. The nine illustrated frames were freshly inferred and checked against cached PQ. Existing checkpoints and calibration settings were used without retraining. The saved 20/20 router, pixel gate and filament selector were transferred unchanged to the 50/50 experts. The illustrated selector configuration was selected using calibration images, without validation tuning.
