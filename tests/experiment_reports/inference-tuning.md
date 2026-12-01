# Inference tuning and precision

## Adaptive tiling and small-mask filtering

The 0.98 small-mask cutoff was selected on the tuning split. It increased
matched small masks from 7 to 9 of 47 on the confirmation split, and the
paired confirmation PQ interval for the change included zero
(−0.00108 to +0.00632).

| Split | Adaptive PQ | Adaptive + small-mask cutoff PQ |
| --- | ---: | ---: |
| Tune | 0.385599 | 0.387120 |
| Confirmation | 0.375134 | 0.377157 |
| Shared training date | 0.366118 | 0.366668 |
| All original validation | 0.378882 | 0.380528 |

## Saved-model retuning

The tuning winner used seeded inference with a 0.75 threshold, retuned
bridging and a 475 px² minimum area. Tune PQ was 0.359577.

| Configuration | Confirmation PQ | Shared-training-date PQ |
| --- | ---: | ---: |
| Saved baseline | 0.335860 | 0.344733 |
| Small-mask and adaptive rules combined | 0.343665 | 0.353499 |
| Tune winner | 0.342239 | 0.361497 |

[Adaptive tiling notebook](../Filament_Adaptive_Tiling_Comparison.ipynb) ·
[Inference implementation](../../pipeline/predict.py)

## Competition proposal precision

The lower-false-positive configuration scored 0.394820 PQ on 106 validation
images and 174 nonempty drawings. It recorded 693 matches, 402 unmatched
predictions, and 571 unmatched ground-truth instances. Matched median IoU was
0.676805.

[Lower-false-positive competition notebook](../../competition%20submission/Pipeline_competition_lower_fp.ipynb) ·
[Proposal scoring implementation](../../pipeline/proposal_scorers.py)
