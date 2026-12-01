# UNet3+ projection order

Implementation and run configuration are in [Filament_UNet3Plus_Projection_Comparison.ipynb](../Filament_UNet3Plus_Projection_Comparison.ipynb), [build_projection_comparison_notebook.py](../build_projection_comparison_notebook.py).

Resize-first led the seed-42 comparison by 0.0063 in best tile Dice. The earlier launch has no final training summary.

| Run | Variant | Seed | Epochs | Best tile Dice |
| --- | --- | --- | --- | --- |
| projection_comparison_20261028_222017_df675f | resize_first | 42 | 20 | 0.588265 |
| projection_comparison_20261028_222017_df675f | project_first | 42 | 20 | 0.581971 |
