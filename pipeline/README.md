# Run Pipeline.ipynb on Kaggle

1. ZIP this entire `pipeline/` folder, including `cache.py`, `metrics.py`, and
   `report.py`. Both a ZIP containing `pipeline/...` and a ZIP of its contents work.
2. Upload the ZIP as a private Kaggle dataset. Attach that dataset and the MAGFiLO
   competition data to `Pipeline.ipynb`, then run the notebook from the top.
3. Set `CODE_ZIP` or `DATASET_ROOT` only if automatic discovery finds multiple
   attached versions. `DATASET_ROOT` must contain `train/` and `test/`.
4. Set `RUN_FRACTION=1` for the complete dataset; the default `0.1` produces a
   partial submission. Set the model, epoch and batch settings in the same cell.
5. Set `MAX_TRAINING_MINUTES` (default `60`, or `None` for no runtime budget).
   Split/cache preparation is excluded. Model setup, compilation, training and
   validation count. A batch already running, final validation and checkpoint
   saving can exceed the soft deadline. At least one optimizer batch runs.
   Partial final epochs are validated; downstream stages load `best_model.pth`,
   selected by mean validation-tile Dice, rather than the last checkpoint.

The code is prepared below `/kaggle/working/pipeline_code/`. Outputs and splits
are below `/kaggle/working`; the rebuildable cache uses
`/tmp/solar_filament_pipeline_cache`. Nothing writes into `/kaggle/input`.
Local runs retain the repository's data, cache, split and output locations.

The kernel needs PyTorch, OpenCV, pycocotools, Pillow, NumPy, pandas, matplotlib,
and tqdm. CUDA compilation additionally needs compatible Triton; set
`COMPILE_MODEL=False` to run eagerly. The package needs no root-level project
files. DDP workers inherit dataset/output paths from the notebook environment.

Training progress and history include Dice and IoU. Precision, recall, FPR,
confusion counts and overlap metrics are saved for training and validation.
Final full-frame reports compare each annotation drawing separately and include
raw versus postprocessed scores, component-selection coverage, instance metrics,
training curves, confusion/distribution plots, and best/typical/worst prediction
and error-detail galleries. Typical examples are closest to median image Dice.
Test labels are unavailable, so scored diagnostics use validation data.

The inference gate retains the largest `ceil(0.02 * eligible_component_count)`
components by area. Re-run validation before using an older postprocessing JSON;
submission rejects settings with an older component percentage.

Checks from the repository:

```text
python -m pipeline.check
python -m unittest discover -s tests -p test_pipeline_runtime_reporting.py -v
```
