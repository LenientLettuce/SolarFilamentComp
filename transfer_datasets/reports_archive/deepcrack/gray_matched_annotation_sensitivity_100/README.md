# DeepCrack annotation boundary sensitivity

Same100 gray-matched protected synthetic images and exactly the same saved predictions as the preceding evaluation. The model and input images were not changed or rerun. Original annotations remain intact; derived variants are stored separately.

These are sensitivity results, not newly validated annotations. Photometric transformations do not specify a unique correct boundary. No derived labels were fitted to the predictions, and all prespecified variants are reported. Inputs already used ground-truth-assisted texture protection.

| Annotation | Pixel IoU | Dice | PQ proxy | Component TP | FP | FN | GT components | Empty GT images |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 42.454% | 59.604% | 0.073401 | 53 | 177 | 672 | 725 | 0 |
| Gaussian-smoothed sigma0.75px, threshold0.5 | 42.667% | 59.813% | 0.065488 | 53 | 177 | 796 | 849 | 0 |
| Expanded1px | 45.233% | 62.291% | 0.147403 | 55 | 175 | 247 | 302 | 0 |
| Contracted1px | 33.835% | 50.562% | 0.016789 | 20 | 210 | 1204 | 1224 | 6 |
| Smoothed sigma0.75px, then expanded1px | 45.675% | 62.708% | 0.108575 | 57 | 173 | 457 | 514 | 0 |

## Interpretation

Expansion raises pixel IoU modestly, from42.45% to45.23%. It also merges many fragmented GT components:725 become302. This strongly changes the PQ denominator, so the increase from0.0734 to0.1474 is not a doubling of model ability. Smoothing fragments some thin labels, increasing GT components to849. Contraction increases fragmentation and removes all foreground in6 images. Those images stay in scoring and all predicted components on them count as false positives.

## Processing

Expansion/contraction use an elliptical3x3 kernel (radius1px), with zero outside the image. Smoothing applies Gaussian sigma0.75 and thresholds at0.5. Masks are binary at256x256. PQ is the same IoU>0.5 connected-component proxy, with explicit FP accounting for empty derived GT.

All500 saved annotation/prediction comparisons were independently checked using pixel counts. Per-image instance counts were independently checked with direct integer mask intersections and the existing scorer for nonempty GT. Prediction hashes were checked before/after rescoring.

`summary.json` contains complete pooled pixel and component metrics for every variant; `per_image.csv` contains all500 rows. `manifest.json` records parameters and prediction hashes. Each variant folder contains its100 derived masks.

Combined variant: Gaussian sigma0.75 smoothing, threshold0.5, followed by radius1px dilation. This is a sequential composition. It produces514 GT components, versus302 for dilation alone, explaining why PQ falls despite slightly higher pixel IoU. Model predictions remain unchanged.
