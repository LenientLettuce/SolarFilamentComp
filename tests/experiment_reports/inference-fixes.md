# Inference fixes

Implementation and run configuration are in [Filament_Inference_Fixes.ipynb](../Good%20and%20using/Filament_Inference_Fixes.ipynb), [execute_inference_fixes_notebook.py](../execute_inference_fixes_notebook.py).

Canonical mask agreement: **0.8958 → 1.0000** over 1264 annotations. This measures conversion, not prediction quality.

The full-drawing union aggregation reproduces the reported formatting issue: **0.9112 → 1.0000** with canonical COCO targets.

**boundary_only**: PQ 0.3407 → 0.3381, Δ -0.0026, paired interval [-0.0166, +0.0112].

**isolation_only**: PQ 0.3407 → 0.3614, Δ +0.0207, paired interval [+0.0034, +0.0375].

**calibrated_baseline**: PQ 0.3407 → 0.3506, Δ +0.0100, paired interval [-0.0011, +0.0225].

**combined**: PQ 0.3407 → 0.3825, Δ +0.0418, paired interval [+0.0211, +0.0617].

Centered seed views change mean center coverage from 24.2% to 91.3%; compare isolation PQ above to assess its usefulness.

Original validation was previously inspected. Use a new time/source-held-out set for a final generalization claim. Rebuild masks with coco_mask and retrain to fully remove legacy supervision mismatch; no such retraining was performed.

| Variant | PQ | Precision | Recall | Pixel IoU | TP | FP | FN |
| --- | --- | --- | --- | --- | --- | --- | --- |
| adaptive_reference | 0.361912 | 0.463843 | 0.649783 | 0.506274 | 449 | 519 | 242 |
| boundary_only | 0.338064 | 0.45268 | 0.57453 | 0.480089 | 397 | 480 | 294 |
| calibrated_baseline | 0.35062 | 0.507565 | 0.534009 | 0.465054 | 369 | 358 | 322 |
| combined | 0.382498 | 0.550206 | 0.578871 | 0.469174 | 400 | 327 | 291 |
| isolation_only | 0.361392 | 0.447293 | 0.681621 | 0.511671 | 471 | 582 | 220 |
| saved | 0.340658 | 0.436605 | 0.617945 | 0.486377 | 427 | 551 | 264 |
