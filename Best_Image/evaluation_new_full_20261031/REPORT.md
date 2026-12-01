# Existing Best_Image checkpoints: new inference, full validation

Evaluated 2026-10-31 using the current production pipeline. No retraining.
Both models use all 106 filename-disjoint validation images (174 original annotator drawings), rather than the old 32-image holdout. None of these images occur in either checkpoint's training split.

Inference: native 256-pixel crops, cleaned component selection (minimum 100 pixels, neighbor gap 12), seeded mode with up to 32 extra crops, original/horizontal/vertical TTA, Hann blending, stride 256, batch size 4, CUDA FP16 model inference with float32 probability maps. The checkpoints' recorded architecture, fusion order and BatchNorm settings are preserved.

The unchanged pipeline sweep evaluates 250 combinations: thresholds 0.55/0.60/0.65/0.70/0.75, minimum areas 250/400/475/550/650, no closing, no bridges or bridges at low thresholds 0.25/0.30/0.40 and gaps 8/12/24. Both winners were verified against the independent COCO RLE scorer. These are the best settings within that grid.

## Full validation, retuned postprocessing

| Model | PQ | SQ | RQ | Instance precision | Instance recall | TP / FP / FN | Pixel Dice | Pixel IoU |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| baseline mode | 0.373333 | 0.676335 | 0.551994 | 50.1943% | 61.3133% | 775 / 769 / 489 | 0.666887 | 0.500248 |
| Experitmental model | 0.370527 | 0.679455 | 0.545329 | 48.3201% | 62.5791% | 791 / 846 / 473 | 0.663775 | 0.496754 |

## Original 32-image holdout (53 drawings)

| Model | Old pipeline, saved PQ | New inference, old output settings | New fixed production preset | New full-validation-tuned settings |
|---|---:|---:|---:|---:|
| baseline mode | 0.359986 | 0.358276 | 0.366475 | 0.373111 |
| Experitmental model | 0.344431 | 0.348881 | 0.357552 | 0.356457 |

The fixed production preset uses threshold 0.65, minimum area 475, no closing, and bridges at low threshold 0.30 / gap 12 / initiating area 100 / radius 2 / search margin 20. The old-output-settings comparison keeps each model's saved threshold and area cutoff and disables bridges, while using new input cleanup, crops and inference.

## Selected settings

| Model | Threshold | Minimum area | Bridge low threshold | Bridge maximum gap | End-to-end evaluation minutes |
|---|---:|---:|---:|---:|---:|
| baseline mode | 0.75 | 475 | 0.25 | 24 | 8.34 |
| Experitmental model | 0.6 | 475 | 0.25 | 24 | 8.39 |

## Interpretation and scope

Full-validation results include 32 images used for checkpoint selection, the original 32-image holdout, and 42 additional validation images. comparison.csv also reports the 74-image cohort excluding checkpoint-selection images and the additional 42-image cohort separately.

Postprocessing was optimized and measured on the same 106 validation images. Its scores are validation tuning results, not an untouched test estimate. The original-holdout scores using the fixed production preset or old output settings do not retune on that holdout. The full-data score cannot be directly interpreted as an improvement over the old 32-image score because the evaluated cohort differs.

All data means data_fraction=1 for the pipeline's validation evaluation. Training images are excluded from performance estimates. Competition test images have no local ground truth and were not scored; no submission or retraining was requested.

## Paired image bootstrap

The following 95% intervals resample validation filenames, preserving all drawings per image (5,000 resamples, seed 42). They condition on the already selected settings and do not account for postprocessing selection uncertainty.

| Settings | Baseline PQ 95% interval | Experimental PQ 95% interval | Experimental minus baseline 95% interval |
|---|---|---|---|
| new_full_validation_tuned | [0.343561, 0.403539] | [0.342803, 0.399377] | [-0.013670, 0.008452] |
| new_fixed_production_preset | [0.341282, 0.398311] | [0.338148, 0.394896] | [-0.013378, 0.006772] |

## Artifacts

comparison.csv contains all 24 model/settings/cohort combinations. Each model directory contains sweep.csv, best_postprocess.json, instance_metrics.json, matched_ious.csv, instance_per_drawing.csv, comparison_settings.json, provenance.json and diagnostics/ (pixel metrics, per-image tables and best/typical/worst prediction and error galleries).

Reproduce from the repository root: .venv/Scripts/python.exe -u Best_Image/evaluate_new_full.py, then .venv/Scripts/python.exe Best_Image/summarize_new_full.py. Logs are in Best_Image/evaluation_new_full_20261031.log.
