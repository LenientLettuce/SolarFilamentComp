# Solar Filament Competition

The active Nightmare Spell pipeline segments solar filaments in MAGFiLO
images. Its frozen final run scored **0.402631 PQ** across 180 MAGFiLO test
images evaluated against the public Dataverse annotations.
[Nightmare Spell results and inference instructions](the%20Nightmare%20Spell/README.md)

Install the Python dependencies from `reqs.txt`. For training or evaluation,
place the MAGFiLO competition release in `MAGFiLO_1.0_Kaggle_2026/`.
See [cache preparation](CACHE.md) and the [pipeline CLI](pipeline/README.md).
The active inference checkpoints are included in the Git file selection.
Local datasets, generated caches, and historical training checkpoints are
ignored.

## Experiment results

- Architecture and training: [depth and width](tests/experiment_reports/unet3plus-depth.md), [projection order](tests/experiment_reports/unet3plus-projection.md), [Muon and AdamW](tests/experiment_reports/muon-vs-adamw.md), [loss functions](tests/experiment_reports/loss-functions.md), [CLAHE pruning](tests/experiment_reports/clahe-pruning.md), and [Flat U-Net](tests/experiment_reports/flat-unet.md).
- Labels and supervision: [2× cache policy](tests/Good%20and%20using/CACHE_POLICY_COMPARISON.md) and [disputed BCE targets](tests/experiment_reports/disputed-bce.md).
- Inference: [adaptive tiling](tests/experiment_reports/adaptive-tiling.md), [gap re-inference](tests/experiment_reports/gap-reinference.md), [inference fixes](tests/experiment_reports/inference-fixes.md), [SPINE inputs](tests/experiment_reports/unet3plus-spine.md), [dynamic SPINE](tests/experiment_reports/dynamic-spine.md), and [inference tuning and precision](tests/experiment_reports/inference-tuning.md).
- Larger runs: [MOAB validation](MOAB/VALIDATION.md), [CrackVision12K transfer](MOAB/CRACKVISION_TRANSFER.md), [SPINE expert training](the%20Nightmare%20Spell/Base%20Model/README.md), and [transfer dataset findings](transfer_datasets/LESSONS_LEARNED.md).
