# Loss function comparisons

Implementation and run configuration are in [Filament_Loss_Functions.ipynb](../Filament_Loss_Functions.ipynb), [Filament_Mixed_IoU_Lovasz.ipynb](../Filament_Mixed_IoU_Lovasz.ipynb), [build_mixed_loss_notebook.py](../build_mixed_loss_notebook.py).

Tune IoU is the selection metric. Compare losses within a run because the runs use different configurations.

| Run | Loss | Epochs recorded | Best epoch | Best tune IoU |
| --- | --- | --- | --- | --- |
| losses_20261029_193443 | baseline_bce_dice | 10 | 7 | 0.548031 |
| losses_20261029_193443 | composite | 4 | 4 | 0.492265 |
| losses_20261029_203550 | baseline_bce_dice | 10 | 7 | 0.544766 |
| losses_20261029_203550 | instance_weighted_bce | 10 | 10 | 0.5438 |
| losses_20261029_212349 | baseline_bce_dice | 15 | 12 | 0.557727 |
| losses_20261029_212349 | bce_lovasz_hinge | 15 | 13 | 0.555145 |
| losses_20261029_212349 | bce_soft_iou | 15 | 14 | 0.566991 |
| mixed_20261029_225931 | bce_iou_lovasz | 30 | 28 | 0.584919 |
