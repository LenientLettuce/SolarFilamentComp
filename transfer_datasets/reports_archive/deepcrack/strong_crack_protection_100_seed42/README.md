# DeepCrack: reduced solar texture on annotated cracks

Same 100 DeepCrack image pairs, same frozen Nightmare Spell base50/50 UNet3+, grayscale 256x256, threshold >=0.5, no training or TTA.

The full strong solar-like texture is applied to the background. At annotated crack pixels the additive texture amplitude is 25%; a 1px dilated, Gaussian-sigma1 feather smooths the transition. Both strong variants have identical base smoothing, contrast and texture seeds. Pixels with weight1 are exactly identical between variants.

**Label-assisted diagnostic:** the evaluation ground-truth masks control where texture is attenuated. This introduces information about target location into input construction. These numbers measure response to that constructed appearance and are not independent deployment/generalization scores.

| Variant | Pixel IoU | Component PQ proxy | Matched components | FP components |
| --- | ---: | ---: | ---: | ---: |
| Plain grayscale | 6.727% | 0.002799 | 2 | 192 |
| Earlier mild texture | 6.007% | 0.005780 | 4 | 154 |
| Strong uniform texture | 4.632% | 0.000000 | 0 | 103 |
| Strong texture, cracks at25% | 31.313% | 0.031164 | 21 | 135 |

PQ treats 8-connected components of semantic GT as proxy instances; these labels do not provide separate crack identities. Pixel IoU is pooled across images. All 200 saved prediction masks were independently checked against ground truth; per-image component counts were independently checked with integer intersections.

`manifest.json` records the full setup, `per_image.csv` contains individual scores, `weight_maps/` preserves the label-derived weights, `strong_uniform/` and `strong_crack25/` contain inputs, and `predictions/` and `probabilities/` preserve model outputs.
