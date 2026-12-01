# Standalone 2x ranker

The active checkpoint is [run_001/ranker.pth](run_001/ranker.pth). It contains five networks with 156,164 trainable parameters each. Each network reads 85 candidate features and predicts match probability and mask quality. The selected rank cutoff is 0.275 and the edit margin is 0.0.

- `ranker2x.py` loads the balanced ridge router, the three frozen segmentation experts and the ranker ensemble. It averages the five candidate scores.
- `expert_candidates.py` builds and describes masks from the expert probability maps, then applies duplicate and overlap rules to the candidates scored by the ensemble. The candidate edit and selection rules come from the previous calibration code.
- `prepare2x.py` streams predictions from the frozen experts and regenerates compact candidate records in `run_001/cache/`. It uses the original image split and expert settings recorded in [manifest.json](run_001/manifest.json).
- `train2x.py` fits the ensemble on the 500 fitting files, selects member checkpoints on 50 files and calibrates the selector on 51 files. The 106 validation files are reserved for reporting.

The [training history](run_001/training_history.json) records the five members' training curves and checkpoint choices. The [validation report](run_001/report/REPORT.md) records the original comparison with earlier rankers. The [checkpoint selection](run_001/selection.json) records the final calibration. The training manifest remains byte-for-byte intact to preserve checkpoint provenance. [Runtime dependency hashes](run_001/runtime_dependencies.json) cover the retained implementation and frozen inference inputs.

From the repository root, run the default predictor or check it against the archived masks.

```powershell
.\.venv\Scripts\python.exe 'the Nightmare Spell/inference.py' --image 'path/to/image.jpeg' --output predictions.json
.\.venv\Scripts\python.exe 'the Nightmare Spell/standalone ranker 2x/verify2x.py'
.\.venv\Scripts\python.exe 'the Nightmare Spell/standalone ranker 2x/prepare2x.py' --workers 2
```
