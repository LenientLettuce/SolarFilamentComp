# UNet3+ SPINE input comparison

Implementation and run configuration are in [Filament_UNet3Plus_Spine_Comparison.ipynb](../Filament_UNet3Plus_Spine_Comparison.ipynb).

| Model | Tile size | Epochs | Fit minutes | PQ | Precision | Recall |
| --- | --- | --- | --- | --- | --- | --- |
| baseline_20_20 | 256 | 29 | 120 | 0.336743 | 0.438576 | 0.60443 |
| spine_16_16_2x | 384 | 21 | 120 | 0.316742 | 0.403471 | 0.588608 |
| spine_16_16_1p5x | 384 | 21 | 120 | 0.269415 | 0.333974 | 0.549842 |
