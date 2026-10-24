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

For kernel autotuning without CUDA Graph pools, keep `COMPILE_MODEL=True` and set
`COMPILE_MODE="max-autotune-no-cudagraphs"`. The batch size and model are unchanged.
This mode can improve execution speed but spends longer compiling/tuning, which
counts against `MAX_TRAINING_MINUTES`. It does not provide CUDA Graph replay's
Python/launch overhead reduction. Measure steady-state epoch time to compare it
with `default`; it is not guaranteed to be faster. Both `reduce-overhead` and
`max-autotune` enable CUDA Graphs and can use more GPU memory.

The training loop clears gradients before forward and releases batch outputs
after metrics so previous CUDA Graph outputs do not stay live into the next
forward. These changes preserve the batch size, model, loss and optimizer steps.
They can reduce peak memory, but fitting `reduce-overhead` still needs checking
on the target GPU. Epoch logs/history now report peak allocated and reserved
GPU memory; DDP reports the maximum across workers for each phase. CPU runs
record zero. A sampled GPU-usage reading can miss a transient training peak.

For an additional experiment retaining CUDA Graphs, PyTorch's native allocator
supports `graph_capture_record_stream_reuse:True` in `PYTORCH_CUDA_ALLOC_CONF`.
Set it before importing PyTorch in a fresh kernel (append it to any existing
allocator options); DDP workers inherit the environment. This experimental
setting can reuse buffers during multi-stream graph capture, but can increase
capture time and is not guaranteed to reduce memory for this model. It does not
set a fixed GiB budget or change batch size. Check support in the installed
PyTorch version. Documentation:
https://docs.pytorch.org/docs/stable/notes/cuda.html#optimizing-memory-usage-with-pytorch-cuda-alloc-conf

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
