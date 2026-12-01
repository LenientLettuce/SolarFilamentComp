# CrackVision12K transfer

Both runs compare synthetic crack pretraining with a solar-only control over the full original held-out MAGFiLO validation set. Each configuration used one seed. Solar-only training had higher full-frame PQ in both runs.

| Width / fit fraction | Arm | Synthetic epochs | Solar epochs | Selected solar epoch | Minutes | Full-frame IoU | Instance PQ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16/16, 30% | Transfer | 20 | 26 | 21 | 148.8 | 0.474658 | 0.217301 |
| 16/16, 30% | Solar-only | 0 | 26 | 17 | 82.0 | 0.474735 | 0.240081 |
| 24/24, 50% | Transfer | 4 | 10 | — | 298.1 | 0.468098 | 0.214149 |
| 24/24, 50% | Solar-only | 0 | 15 | — | 298.1 | 0.478407 | 0.235418 |

The 16/16 transfer stopped during epoch 27, and each arm was evaluated at its own selected checkpoint. Transfer duration uses the last heartbeat. The 24/24 runs stopped at the five-hour cap with unequal solar exposure. Both comparisons used 256 px tiles, a 0.5 threshold, original per-drawing labels and organizer-compatible instance scoring. Synthetic masks used smoothing and one-pixel expansion with a training-only solar texture spectrum.

See the [MOAB transfer evaluation code](evaluate_transferred.py) and [transfer dataset findings](../transfer_datasets/LESSONS_LEARNED.md).
