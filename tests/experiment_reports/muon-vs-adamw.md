# Muon versus AdamW

Implementation and run configuration are in [Filament_UNet3Plus_Muon_vs_AdamW.ipynb](../Filament_UNet3Plus_Muon_vs_AdamW.ipynb).

Muon gained 0.00547 PQ and 0.03560 recall at matched training exposure. Fit time increased by 26.25 minutes, with 115 additional false positives.

| Optimizer | Epochs | Examples | Fit minutes | PQ | Precision | Recall | FP |
| --- | --- | --- | --- | --- | --- | --- | --- |
| adamw | 29 | 486904 | 120 | 0.336743 | 0.438576 | 0.60443 | 978 |
| muon | 29 | 486904 | 146.25 | 0.34221 | 0.425342 | 0.640032 | 1093 |
