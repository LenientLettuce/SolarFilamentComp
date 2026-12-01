# CLAHE U-Net pruning and batch-normalization sparsity

Implementation and run configuration are in [Filament_CLAHE_UNet_Pruning_Comparison.ipynb](../Good%20But%20Not%20Using%20No%20More/Filament_CLAHE_UNet_Pruning_Comparison.ipynb), [Filament_Background_Gamma_UNet_POC.ipynb](../Failed/Filament_Background_Gamma_UNet_POC.ipynb).

| Run | Model | Dice | IoU | Parameters | Median ms |
| --- | --- | --- | --- | --- | --- |
| clahe_bn_sparsity_comparison | baseline | 0.628923 | 0.458707 | 466593 | 2.1571 |
| clahe_bn_sparsity_comparison | dynamic_pruned | 0.640844 | 0.471502 | 150227 | 2.18035 |
| clahe_pruning_comparison | baseline | 0.617274 | 0.446419 | 29481 | 14.777711 |
| clahe_pruning_comparison | dynamic_pruned | 0.619131 | 0.448363 | 21449 | 14.178252 |
