# Gray-matched synthetic DeepCrack: complete 100-image scores

Same 100 DeepCrack image/mask pairs as earlier, fixed sample seed42. Existing Nightmare Spell base50/50 UNet3+ unchanged; no training. Inputs are256x256 grayscale, /255; threshold >=0.5, no area filtering, TTA or bridging.

Strong solar-like synthetic images with25% texture over annotated cracks were histogram-matched to100 distinct native256px solar crops selected from the solar training split (reference seed20261120). The five-image preview used different references from solar validation; those reference crops were not reused for this100-image evaluation.

**Label-assisted diagnostic:** crack annotations controlled texture attenuation in the synthetic inputs. These constructed-image results are not independent deployment/generalization estimates. PQ uses8-connected components of semantic crack masks as proxy instances, not original per-crack IDs.

## Comparison on the same100 images

| Input | Pooled pixel IoU | Pooled PQ proxy | Component TP | Component FP | Component FN |
| --- | ---: | ---: | ---: | ---: | ---: |
| Plain grayscale | 6.727% | 0.002799 | 2 | 192 | 723 |
| Mild solar texture | 6.007% | 0.005780 | 4 | 154 | 721 |
| Strong uniform texture | 4.632% | 0.000000 | 0 | 103 | 725 |
| Strong texture; cracks at25% | 31.313% | 0.031164 | 21 | 135 | 704 |
| Protected texture + gray matching | 42.454% | 0.073401 | 53 | 177 | 672 |

## Pixel scores, pooled across all100 images

| Metric | Value |
| --- | ---: |
| IoU | 42.4541% |
| Dice / F1 | 59.6039% |
| Precision | 55.3991% |
| Recall / sensitivity | 64.4993% |
| Specificity | 98.0741% |
| False-positive rate | 1.9259% |
| Accuracy | 96.8734% |
| True-positive pixels | 151,167 |
| False-positive pixels | 121,702 |
| False-negative pixels | 83,203 |
| True-negative pixels | 6,197,528 |

## Component-proxy instance scores

| Metric | Value |
| --- | ---: |
| PQ | 0.073401 |
| SQ (mean matched IoU) | 0.661299 |
| RQ | 0.110995 |
| Precision | 0.230435 |
| Recall | 0.073103 |
| Matched components | 53 |
| False-positive components | 177 |
| Missed components | 672 |
| GT split-overlap diagnostic | 25 |
| Prediction merge-overlap diagnostic | 28 |

Ground-truth components: 725; predicted components: 230. Images with positive PQ: 47/100; images with any prediction: 90/100.

Mean image IoU: 38.5624%; median image IoU: 40.0025%; mean image Dice: 49.8063%; mean image PQ: 0.202230. Image means and pooled scores weight images/objects differently.

## All100 images

The complete per-image CSV includes all pixel counts, precision, recall, accuracy, Dice, IoU, component PQ/SQ/RQ, component counts, source IDs and reference filenames. Inputs, references, probabilities and prediction labels are preserved in the corresponding subfolders.

| Index | Source image | Pixel IoU | Dice | PQ proxy | Component TP | FP | FN |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | train_11179-1 | 30.34% | 46.55% | 0.000000 | 0 | 1 | 1 |
| 2 | train_11123-5 | 27.71% | 43.39% | 0.101453 | 1 | 0 | 8 |
| 3 | train_IMG33-2 | 14.85% | 25.86% | 0.273050 | 1 | 0 | 2 |
| 4 | train_IMG25-2 | 0.00% | 0.00% | 0.000000 | 0 | 0 | 1 |
| 5 | train_IMG12-2 | 0.00% | 0.00% | 0.000000 | 0 | 0 | 4 |
| 6 | train_11189-2 | 24.42% | 39.25% | 0.000000 | 0 | 2 | 4 |
| 7 | train_11175-2 | 0.00% | 0.00% | 0.000000 | 0 | 1 | 27 |
| 8 | train_11165-1 | 18.01% | 30.52% | 0.000000 | 0 | 3 | 2 |
| 9 | test_11289-8 | 61.06% | 75.83% | 0.610639 | 1 | 0 | 0 |
| 10 | train_11132 | 81.31% | 89.69% | 0.813080 | 1 | 0 | 0 |
| 11 | train_11130 | 7.40% | 13.78% | 0.000000 | 0 | 2 | 1 |
| 12 | train_11167-1 | 18.34% | 31.00% | 0.000000 | 0 | 16 | 7 |
| 13 | train_IMG11-3 | 0.00% | 0.00% | 0.000000 | 0 | 2 | 3 |
| 14 | train_IMG14-1 | 0.00% | 0.00% | 0.000000 | 0 | 0 | 12 |
| 15 | test_IMG_6536-4 | 61.65% | 76.28% | 0.000000 | 0 | 1 | 2 |
| 16 | train_11123 | 15.27% | 26.50% | 0.000000 | 0 | 13 | 101 |
| 17 | train_7Q3A9064-12 | 40.38% | 57.53% | 0.000000 | 0 | 2 | 2 |
| 18 | test_11289-5 | 70.47% | 82.68% | 0.704687 | 1 | 0 | 0 |
| 19 | train_IMG11-5 | 0.00% | 0.00% | 0.000000 | 0 | 3 | 5 |
| 20 | test_11300 | 58.78% | 74.04% | 0.274944 | 1 | 0 | 2 |
| 21 | train_IMG33-5 | 27.64% | 43.30% | 0.000000 | 0 | 1 | 5 |
| 22 | train_11116-2 | 66.82% | 80.11% | 0.203964 | 1 | 2 | 4 |
| 23 | train_11197-4 | 0.00% | 0.00% | 0.000000 | 0 | 0 | 71 |
| 24 | test_IMG_6542-2 | 60.62% | 75.48% | 0.353484 | 1 | 1 | 0 |
| 25 | test_11236-4 | 56.99% | 72.61% | 0.191015 | 1 | 0 | 4 |
| 26 | test_IMG_6536-3 | 51.58% | 68.06% | 0.000000 | 0 | 1 | 9 |
| 27 | train_11159 | 0.00% | 0.00% | 0.000000 | 0 | 0 | 5 |
| 28 | train_11178-2 | 28.15% | 43.93% | 0.000000 | 0 | 2 | 67 |
| 29 | test_IMG_6472-1 | 63.54% | 77.71% | 0.425121 | 1 | 1 | 0 |
| 30 | test_11258-2 | 17.68% | 30.05% | 0.000000 | 0 | 1 | 3 |
| 31 | train_11289-2 | 0.00% | 0.00% | 0.000000 | 0 | 6 | 1 |
| 32 | train_11141-4 | 68.18% | 81.08% | 0.712467 | 2 | 0 | 0 |
| 33 | train_11140-6 | 44.91% | 61.99% | 0.273003 | 1 | 2 | 0 |
| 34 | train_7Q3A9060-4 | 46.25% | 63.25% | 0.000000 | 0 | 6 | 2 |
| 35 | train_11141-1 | 62.29% | 76.77% | 0.622930 | 1 | 0 | 0 |
| 36 | train_7Q3A9060-12 | 0.00% | 0.00% | 0.000000 | 0 | 0 | 1 |
| 37 | test_11289-9 | 48.97% | 65.74% | 0.000000 | 0 | 1 | 1 |
| 38 | train_11289-6 | 60.96% | 75.74% | 0.593245 | 2 | 0 | 0 |
| 39 | test_11171 | 33.04% | 49.67% | 0.169072 | 1 | 2 | 3 |
| 40 | train_11187-5 | 0.00% | 0.00% | 0.000000 | 0 | 0 | 3 |
| 41 | test_11271-5 | 42.47% | 59.62% | 0.000000 | 0 | 2 | 1 |
| 42 | train_11123-2 | 52.10% | 68.51% | 0.174662 | 1 | 0 | 4 |
| 43 | test_11247-5 | 31.71% | 48.15% | 0.000000 | 0 | 5 | 13 |
| 44 | train_IMG13-6 | 0.00% | 0.00% | 0.000000 | 0 | 0 | 12 |
| 45 | train_IMG33-12 | 6.84% | 12.80% | 0.000000 | 0 | 7 | 3 |
| 46 | train_11151-4 | 60.34% | 75.26% | 0.226161 | 1 | 0 | 4 |
| 47 | test_11308-2 | 22.59% | 36.86% | 0.155049 | 2 | 1 | 13 |
| 48 | train_7Q3A9060-3 | 50.67% | 67.26% | 0.152390 | 1 | 5 | 1 |
| 49 | train_11134 | 13.50% | 23.79% | 0.000000 | 0 | 2 | 34 |
| 50 | train_IMG33-3 | 0.00% | 0.00% | 0.000000 | 0 | 0 | 4 |
| 51 | train_11190-7 | 56.44% | 72.15% | 0.329873 | 1 | 0 | 2 |
| 52 | test_11289-10 | 61.24% | 75.96% | 0.612444 | 1 | 0 | 0 |
| 53 | test_11215-4 | 73.45% | 84.70% | 0.493333 | 1 | 0 | 1 |
| 54 | test_11215-13 | 58.20% | 73.58% | 0.000000 | 0 | 5 | 4 |
| 55 | test_11296-4 | 67.93% | 80.91% | 0.000000 | 0 | 1 | 5 |
| 56 | test_11296-14 | 65.81% | 79.38% | 0.185831 | 1 | 0 | 4 |
| 57 | train_7Q3A9060-14 | 58.99% | 74.21% | 0.589891 | 1 | 0 | 0 |
| 58 | train_IMG5 | 0.00% | 0.00% | 0.000000 | 0 | 2 | 6 |
| 59 | train_11168-2 | 74.66% | 85.49% | 0.298733 | 1 | 0 | 3 |
| 60 | test_11240-3 | 62.79% | 77.14% | 0.178716 | 1 | 1 | 4 |
| 61 | train_11134-2 | 27.49% | 43.13% | 0.000000 | 0 | 5 | 6 |
| 62 | train_11123-3 | 40.85% | 58.00% | 0.106369 | 1 | 2 | 6 |
| 63 | test_11231-3 | 31.55% | 47.97% | 0.180647 | 1 | 2 | 3 |
| 64 | train_11179-3 | 56.57% | 72.26% | 0.565704 | 1 | 0 | 0 |
| 65 | test_11266-5 | 32.52% | 49.08% | 0.187376 | 1 | 4 | 0 |
| 66 | train_11190-5 | 76.64% | 86.77% | 0.766368 | 1 | 0 | 0 |
| 67 | test_IMG_6469-6 | 73.51% | 84.73% | 0.735097 | 1 | 0 | 0 |
| 68 | test_11296-10 | 32.28% | 48.81% | 0.067749 | 1 | 0 | 14 |
| 69 | train_11179 | 32.79% | 49.39% | 0.000000 | 0 | 3 | 5 |
| 70 | test_11296-16 | 44.70% | 61.78% | 0.318399 | 3 | 0 | 6 |
| 71 | train_11141-3 | 73.17% | 84.51% | 0.731685 | 1 | 0 | 0 |
| 72 | test_IMG_6516-3 | 11.34% | 20.37% | 0.000000 | 0 | 1 | 28 |
| 73 | test_IMG_6542-5 | 74.25% | 85.22% | 0.246967 | 1 | 1 | 3 |
| 74 | train_IMG13-3 | 0.00% | 0.00% | 0.000000 | 0 | 0 | 5 |
| 75 | test_11215-8 | 25.26% | 40.33% | 0.000000 | 0 | 21 | 2 |
| 76 | test_11289-3 | 77.55% | 87.36% | 0.775529 | 1 | 0 | 0 |
| 77 | train_7Q3A9060-15 | 56.97% | 72.59% | 0.231309 | 1 | 0 | 5 |
| 78 | train_11162-4 | 66.36% | 79.78% | 0.332345 | 1 | 1 | 1 |
| 79 | train_7Q3A9060-18 | 76.09% | 86.42% | 0.760908 | 1 | 0 | 0 |
| 80 | train_7Q3A9060-10 | 61.55% | 76.20% | 0.248912 | 1 | 3 | 0 |
| 81 | train_11176 | 80.19% | 89.01% | 0.801945 | 1 | 0 | 0 |
| 82 | test_11231-8 | 74.11% | 85.13% | 0.741122 | 1 | 0 | 0 |
| 83 | train_11187-6 | 26.30% | 41.65% | 0.000000 | 0 | 2 | 1 |
| 84 | test_11240-2 | 66.23% | 79.69% | 0.349697 | 2 | 0 | 4 |
| 85 | test_11236-5 | 74.41% | 85.33% | 0.744139 | 1 | 0 | 0 |
| 86 | test_11218-3 | 85.82% | 92.37% | 0.858171 | 1 | 0 | 0 |
| 87 | train_11134-3 | 41.82% | 58.98% | 0.000000 | 0 | 1 | 13 |
| 88 | test_11194 | 53.54% | 69.74% | 0.000000 | 0 | 2 | 1 |
| 89 | test_11301-3 | 24.23% | 39.01% | 0.000000 | 0 | 1 | 1 |
| 90 | train_11164-2 | 75.33% | 85.93% | 0.753340 | 1 | 0 | 0 |
| 91 | train_IMG33-11 | 8.25% | 15.25% | 0.000000 | 0 | 1 | 4 |
| 92 | test_IMG_6472-5 | 26.24% | 41.57% | 0.000000 | 0 | 8 | 1 |
| 93 | train_11184-1 | 0.00% | 0.00% | 0.000000 | 0 | 2 | 39 |
| 94 | test_IMG_6537-3 | 30.56% | 46.81% | 0.000000 | 0 | 1 | 5 |
| 95 | train_IMG13-7 | 0.00% | 0.00% | 0.000000 | 0 | 1 | 7 |
| 96 | test_11301-6 | 27.24% | 42.81% | 0.000000 | 0 | 1 | 1 |
| 97 | train_11188-1 | 1.50% | 2.96% | 0.000000 | 0 | 6 | 19 |
| 98 | test_11216 | 5.44% | 10.33% | 0.000000 | 0 | 2 | 5 |
| 99 | test_11239-1 | 16.60% | 28.47% | 0.000000 | 0 | 2 | 1 |
| 100 | train_IMG33-6 | 39.63% | 56.76% | 0.000000 | 0 | 1 | 5 |

Independent verification reproduced every histogram transform, verified all reference files belong to the training split, and recomputed all pixel counts from saved masks. Per-image component counts were independently checked using direct integer mask intersections.
