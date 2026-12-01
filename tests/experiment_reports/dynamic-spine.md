# Dynamic SPINE proposal inference

Implementation and run configuration are in [Filament_Dynamic_Spine.ipynb](../Filament_Dynamic_Spine.ipynb), [dynamic_spine_experiment.py](../dynamic_spine_experiment.py).

The two validation settings scored 0.13850 and 0.16125 PQ. Smoke rows cover development subsets and provide execution checks.

| Settings signature | Scope | PQ | Precision | Recall | TP | FP | FN |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 995bddea815d9803a1d140ec | Validation | 0.138504 | 0.134924 | 0.581176 | 741 | 4751 | 534 |
| f250bf5dae2985a7d297a980 | Validation | 0.161246 | 0.163099 | 0.577344 | 739 | 3792 | 541 |
| 064ed2e66096a3bde5007937 | Smoke | 0 | 0 | 0 | 0 | 0 | 15 |
| 679b299bb256dfa1c17f4f10 | Smoke | 0 | 0 | 0 | 0 | 9 | 15 |
| f901aa2e9de0fc676a6ccde0 | Smoke | 0 | 0 | 0 | 0 | 38 | 15 |
