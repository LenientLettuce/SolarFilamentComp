# UNet3+ depth and width

Implementation and run configuration are in [Filament_UNet3Plus_Depth_Comparison.ipynb](../Filament_UNet3Plus_Depth_Comparison.ipynb).

The time-budgeted depth sweep recorded the following completed rows.

| Run | Depth | Seed | Best tune Dice | Train tiles/s | Parameters |
| --- | --- | --- | --- | --- | --- |
| unet3plus_depth_comparison | 6 | 43 | 0.760163 | 58.46289 | 364578 |
| unet3plus_depth_comparison | 5 | 43 | 0.788005 | 70.38462 | 107577 |
| unet3plus_depth_comparison | 4 | 43 | 0.787069 | 91.750694 | 33256 |
| unet3plus_depth_comparison | 2 | 43 | 0.804688 | 190.536168 | 2294 |

The depth/width trials below use validation IoU. The final comparison recorded 24 baseline epochs and one shallow epoch.

| Run | Variant | Epochs recorded | Best epoch | Best tile IoU |
| --- | --- | --- | --- | --- |
| 20261112T144012778341Z | baseline | 1 | 1 | 0.005493 |
| 20261112T144012778341Z | shallow | 1 | 1 | 0.1875 |
| 20261112T144216113864Z | baseline | 1 | 1 | 0.005493 |
| 20261112T144216113864Z | shallow | 1 | 1 | 0.1875 |
| 20261112T145249892978Z | baseline | 1 | 1 | 0 |
| 20261112T145249892978Z | shallow | 1 | 1 | 0.012749 |
| 20261112T150226811819Z | baseline | 24 | 24 | 0.554859 |
| 20261112T150226811819Z | shallow | 1 | 1 | 0.294235 |
