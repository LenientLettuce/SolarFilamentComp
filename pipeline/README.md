# Run Pipeline.ipynb on Kaggle

## Portable notebook and learned proposal inference

Upload `pipeline.zip` alongside `Pipeline.ipynb` and the MAGFiLO dataset, or
keep the notebook beside the complete `pipeline/` folder for local runs.
The default `PROPOSAL_PRESET="train"` uses only the MAGFiLO dataset. The
notebook trains UNet3Plus first, then fits the center detector, mask scorers,
and center agreement scorers from random initialization. The detector and
center scorers use the checkpoint's selected training images. The mask scorers
use up to 47 of those images, selected by seed to fit the training budget.
Proposal evaluation uses the checkpoint's held-out validation split.

Segmenter training defaults to `shared_segmentation_v2` with BCE and min/max
Soft IoU using the same native-resolution confidence map across drawings of
each fitting frame. With two drawings, agreement uses 1.00 or 0.00. Disputed
foreground uses 0.47 within 3 Euclidean pixels of the other drawing's
foreground and 0.26 elsewhere. With three or more drawings, confidence is the
fraction that marks each pixel. Hard masks remain the reference for tile
metrics, and validation uses the original annotations. The shared target cache
is stored separately from the hard-mask cache. `--bce-targets disputed_bce_v1`
selects the earlier BCE-only policy.
To reproduce binary BCE, set `BCE_TARGETS = "binary"` in the notebook or pass
`--bce-targets binary` to `python -m pipeline.train`.

Each full segmenter training epoch draws four distinct orientations per cached
tile from the eight possible square-tile orientations, including quarter-turn
rotations and both horizontal and vertical flips. The image, hard mask, and any
soft BCE target receive the same transform. Validation uses the original
orientation. The cache size stays the same, and a full epoch has four times
as many training samples. CyclicLR half-cycles measured in epochs also take more
updates. Set `TILE_AUGMENTATION="random"` in the notebook or pass
`--tile-augmentation random` to sample one orientation per tile per epoch.

The proposal stage uses the notebook's `COMPILE_MODEL` and `USE_DDP` settings.
On reruns it reuses a completed proposal bundle bound to the exact segmenter
checkpoint. The report, proposal weights, and submission are in the run's
`proposals/` folder. `PROPOSAL_PRESET=None` disables learned proposals.

```powershell
python -m pipeline.train_proposals --checkpoint runs/my_run/best_model.pth --compile --out runs/my_run/proposals/weights.pt
python -m pipeline.evaluate --checkpoint runs/my_run/best_model.pth --proposal-preset runs/my_run/proposals/weights.pt --out-dir runs/my_run/proposals
python -m pipeline.predict --checkpoint runs/my_run/best_model.pth --proposal-preset runs/my_run/proposals/weights.pt --out runs/my_run/proposals/submission.csv
```

The detector draws four orientations of one crop per fitting frame each
epoch, rotating its center heatmap and swapping width and height on quarter
turns. The mask and center scorers regenerate features and labels for up to
four views per fitting frame. Mask IoU uses rotated COCO masks and center
matches use peaks mapped back to native coordinates. The scorers average
over all prepared drawings, including empty ones. The bundle records how
many scorer views and examples fit in the preparation budget.

The proposal trainer defaults to a shared 45-minute wall-clock budget for
data preparation and fitting and may finish earlier. Set
`PROPOSAL_TRAINING_MINUTES` in the notebook or pass `--max-training-minutes`
on the command line to use a different positive, finite budget.
Use `--no-compile` for eager training. For compiled DDP on two GPUs, run the
following on a single Linux/WSL2 or Kaggle host with NCCL and Triton available.

```bash
torchrun --standalone --nproc-per-node=2 -m pipeline.train_proposals --checkpoint runs/my_run/best_model.pth --compile --out runs/my_run/proposals/weights.pt
```

Each worker fits a shuffled shard with a per-worker batch rounded up from the
original batch size divided by the worker count. The sampler may repeat examples
to give every worker the same number of steps. Rank zero prepares the shared
training data and saves the bundle. Compilation counts toward the budget.
Compiled and DDP runs check the clock before training, after the first step, and
every 16 steps thereafter, so a stage can finish past its allotted time.

Detector supervision includes annotations from 200 pixels upward. The trainer
writes a bundle once every component has received updates. Scratch proposal
selection uses the trained mask and center scores with fixed mask selection
rules.

Training now defaults to **0.2 BCE + 0.8 Soft IoU**, with IoU smoothing 0.5
and float32 per-tile reductions, averaged equally across deep-supervision heads.
This applies to UNet3Plus and U-Net. No Lovasz term is included.
`LOSS="bce_dice"` / `--loss bce_dice` restores each model's baseline loss.

The default **triangular CyclicLR** runs from `1e-4` to `5e-3` and back,
with two training epochs per half-cycle and unchanged Adam momentum.
Notebook controls are `LR_SCHEDULE`, `CLR_MIN_LR`, `CLR_MAX_LR`, and
`CLR_HALF_CYCLE_EPOCHS`; CLI equivalents are `--lr-schedule`, `--clr-min-lr`,
`--clr-max-lr`, and `--clr-half-cycle-epochs`. Half-cycles use batches per
worker (respecting `--max-batches`), so DDP does not multiply cycle length.
The scheduler advances after successful optimizer updates, skips AMP overflows,
and stays fixed during validation. `LR_SCHEDULE="constant"` /
`--lr-schedule constant` uses `LEARNING_RATE` / `--lr` instead.
History records starting, last-used and next LR plus successful/skipped updates;
checkpoints save the loss recipe, cycle configuration and scheduler state.
Notebook run names and reuse checks distinguish loss and schedule settings.
Best checkpoints use mean validation-tile IoU. The notebook uses an IoU-specific
run directory so a checkpoint selected under the previous policy is kept separate.


New UNet3Plus training uses **projection before upsampling** from the projection
comparison notebook. Each upsampling path applies its existing Conv/BatchNorm/ReLU
on the source grid, then bilinearly resizes the projected features. Pooling paths
still pool before projection. Set `FUSION_ORDER="resize_first"` in `Pipeline.ipynb`
or `--fusion-order resize_first` on the CLI for the original decoder.
Checkpoints record `fusion_order`, and evaluation/submission reconstruct it
automatically. Checkpoints without this field retain resize-first behavior.
New run folders include the order, and notebook reuse checks enforce it. Matching
weight shapes do not make the two orders equivalent: train a fresh projection-first
model rather than relabeling old weights.

New models default to **native CUDA BatchNorm** (`--batch-norm-backend native`,
or `BATCH_NORM_BACKEND="native"` in `Pipeline.ipynb`). The BatchNorm operator
disables cuDNN only for normalization; convolution dispatch and global cuDNN
flags stay unchanged. CPU, AMP, compilation and ordinary BatchNorm state keys
are supported. `--batch-norm-backend cudnn` restores ordinary PyTorch dispatch
for comparisons. New checkpoints record the backend; checkpoints without that
field load with the original dispatch. Notebook run names include the backend.
The local study found a strong eager speed benefit, but compiled performance
and memory depend on hardware and batch size; the gains are not additive.

For longer decoder comparisons, run
`tests/Filament_UNet3Plus_Projection_Comparison.ipynb`. Defaults are 50 equal
epochs per model, BASE=CAT=20, a 10% filename-disjoint cohort and native
BatchNorm in both models. It builds a fresh experiment cache, saves best and
resumable last checkpoints (including optimizer/scaler/RNG state), and compares
tile/small-target metrics, full-frame Dice/PQ/FPR and training time/memory.
Set `RUN_DIR_OVERRIDE` to resume and optionally increase `EPOCHS`. The notebook
bundles pipeline sources for standalone Kaggle use and prefers local code when
available. The comparison explicitly builds the resize-first reference even though
production now defaults to projection-first. Its full training checkpoints also
load through the ordinary pipeline inference loader.

Training defaults to the **2× plus one-to-one agreement policy** (`--annotation-policy ratio2`).
Below 2× single-mask / fragment-union area, retain the single mask. At exactly
2× and above, discard the whole mask and retain the original smaller fragments.
The chosen masks replace the disputed group in each participating training drawing;
no new bridges or hulls are painted. Original validation/test annotations and PQ
scoring stay unchanged. Split/merge matching, three-rater conflict handling and
candidate selection follow the standalone comparison notebook. Conflicting
three-rater choices are left unchanged and included in the audit.

Additionally, original masks in isolated one-to-one overlap components are compared
using symmetric foreground support within 3 native Euclidean pixels. If agreement
is strictly below 50%, the larger annotation is replaced by the smaller original
annotation in that drawing, preserving per-drawing sample multiplicity. Any shared
pixel links masks for this rule; groups containing multiple masks from one drawing
are excluded. Unmatched masks, scores at/above 50%, and equal-area pairs stay unchanged.
For three drawings, compare original masks and resolve replacement chains toward
smaller masks; an unaffected third drawing is preserved. Decisions are audited as
`one_to_one_smaller`. Policy version `ratio2-one-to-one-3px-v2` creates separate caches
and prevents notebook reuse of checkpoints trained under the previous policy.

Include **`annotation_policy.py`** in the pipeline ZIP. Training writes a derived
annotation JSON and `audit.csv` under `CACHE_DIR/annotation_policy/<signature>/`;
the original dataset JSON is never overwritten. The signature includes original
annotations, policy version and selected training filenames, so a changed split
or policy gets a separate cache. `annotation_policy.json` in the run directory
and checkpoint metadata record provenance and the audit location. Run names and
notebook checkpoint checks prevent silently reusing original-label checkpoints.
Training now retains positive 256×256 grid crops and adds annotation-guided crops
from the dense notebook: 128-pixel walks along large instances, capped at three
views including the anchor, plus up to two containing checkpoints for small
instances clipped by grid boundaries. All walk views are retained and coordinates
are deduplicated per drawing. Every crop uses the full drawing-union target after
the 2× policy. Validation retains original masks and fixed grid crops; inference
continues to use the configured image-only seeded mode. The cache signature
includes crop settings and training drawing IDs, and notebook run names/checkpoint
guards prevent reuse of grid-only training. Include **`crops.py`** in the ZIP.

Set `ANNOTATION_POLICY="none"` in the notebook or `--annotation-policy none` on
the CLI to use original targets. This policy does not impose the ablation's
equal-sample cap on normal training: ordinary positive-tile sampling is retained.

`NEGATIVE_TILE_RATIO=0.25` in the notebook adds up to one negative per four
positive tiles in both the training and validation sets. The CLI enables it
with `--neg-ratio 0.25`. Each negative has at least 80% detected solar-disk
coverage and no filament pixels in any original drawing of that image. The
sampler uses the existing tile cache, and checkpoints record the ratio and rule.
Set the ratio to `0` for positive tiles only.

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
   validation count. `DEADLINE_CHECK_STEPS=16` checks the budget on the same
   completed-step schedule on every rank, with a check immediately after the
   guaranteed first batch. Up to N batches (including compilation during those
   batches), final validation and saving can exceed the soft deadline with constant LR. Set N=1
   for the original cadence. Checks finish queued work on the current CUDA
   stream before sampling the clock; DDP then shares one stop decision.
   At least one optimizer batch runs. CLR boundaries are also checked so the
   stop cadence cannot skip past the end of a pending cycle.
   With cyclical LR, the time limit requests a stop at the end of the current
   full up/down cycle, when LR returns to its minimum. The pending stop persists
   across epochs and counts only successful optimizer updates. No new cycle is
   started after that boundary. This can exceed the budget by the remaining
   cycle duration plus validation/saving; `NUM_EPOCHS` / `--epochs` remains a
   hard cap. Constant LR retains the batch-level soft stop.
   Partial final epochs are validated; downstream stages load `best_model.pth`,
   selected by mean validation-tile IoU.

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

`COMPILE_LOSS=True` (CLI `--compile-loss`, effective only with `--compile`)
compiles forward and the unchanged loss together. Only scalar loss and detached
primary logits leave that region; all auxiliary gradients, float32 reductions,
per-tile Dice smoothing of 1 and equal head weights are preserved. DDP wraps the
complete training module before compilation. The optimizer and saved weights
still use the original model. Set `COMPILE_LOSS=False` / `--no-compile-loss` to
compare model-only compilation. Larger regions can cost more compilation time
and memory; measure steady-state epoch times and peaks. Notebook run folders
and checkpoint checks distinguish these configurations.

Metrics cover every tile and accumulate on device. Rank-zero progress copies
two values at most every five seconds; final totals and memory peaks transfer
together after epoch reductions. TP and foreground areas derive FP/FN/TN with
three mask reductions instead of four Boolean combinations. Float32 sigmoid is
retained at threshold 0.5 because tiny negative logits can round to 0.5, changing
the hard mask if replaced with `logits >= 0`.

For profiling, set `PROFILE_STEPS=8` (CLI `--profile-steps 8`). The first epoch
writes `profile_rank<N>.json` Chrome traces and `.summary.json` operation tables
under the run directory. Named regions separate deadline checks, forward/loss,
backward/optimizer and metrics; tables include scalar extraction, `contiguous`,
`clone`, `copy_` and `_to_copy`. Inspect trace call sites to distinguish gradient
layout copies from unrelated transfers before changing channels-last. Compare
the loss switch and deadline intervals using identical model/batch/compile
settings. First-step traces include compilation and profiling overhead; use
`PROFILE_STEPS=0` and later epochs for ordinary timing. Profiling does not repeat
batches or reduce metric coverage.

A local synthetic comparison on an RTX 4060 (PyTorch 2.13.0+cu132, batch 2,
256x256 tiles, five-level base/cat-4 UNet3Plus, deep supervision, FP16 AMP,
channels-last, fused Adam, default compile mode) measured 34.2 ms/step for
model-only compilation and 27.9 ms/step for forward plus loss. Peak allocated
memory was 0.0918 versus 0.0911 GiB, essentially unchanged. These are 12 timed
steps after three setup steps in separate processes, excluding compilation,
I/O and profiling. This single synthetic comparison does not establish full-run
speed or an OOM fix; compare the actual training workload with the controls above.

For an additional experiment retaining CUDA Graphs, PyTorch's native allocator
supports `graph_capture_record_stream_reuse:True` in `PYTORCH_CUDA_ALLOC_CONF`.
Set it before importing PyTorch in a fresh kernel (append it to any existing
allocator options); DDP workers inherit the environment. This experimental
setting can reuse buffers during multi-stream graph capture, but can increase
capture time and is not guaranteed to reduce memory for this model. It does not
set a fixed GiB budget or change batch size. Check support in the installed
PyTorch version. Documentation:
https://docs.pytorch.org/docs/stable/notes/cuda.html#optimizing-memory-usage-with-pytorch-cuda-alloc-conf

Training progress and history include mean tile IoU. Precision, recall, FPR,
confusion counts and overlap metrics are saved for training and validation.
Final full-frame reports compare each annotation drawing separately and include
raw versus postprocessed scores, component-selection coverage, instance metrics,
training curves, confusion/distribution plots, and best/typical/worst prediction
and error-detail galleries. Typical examples are closest to median image IoU.
Test labels are unavailable, so scored diagnostics use validation data.

Training and validation masks use canonical COCO rasterization, including
fractional polygons and COCO RLE. Rasterizer metadata separates new caches from
OpenCV caches. `Pipeline.ipynb` uses a `_coco_v1` run suffix and checks checkpoint
target metadata. Existing checkpoints are not retrained automatically.

Cached mask tiles store COCO RLE `counts` bytes directly in SQLite, with no
additional zlib compression. Height and width come from the existing tile
columns. Images store raw uint8 bytes with no compression or decompression step.
The cache codec signature creates a separate cache path from older compressed
image or uint8-mask caches. Rebuild old caches through the pipeline;
the dataset rejects older codecs with a rebuild message.

Inference defaults to `--inference-mode seeded --seed-budget 32 --tta` with
cleaner component selection on both base and strong-seed routes. After the
existing top-2% base selection and >=12px strong-seed extraction, retain
components >=100 pixels and smaller components within 12 pixels of another
original candidate. Nearby small components can preserve each other. Distances
use nearest foreground pixel centers at native resolution. Seed body groups
keep only surviving strong-seed centers and retain their original ordering.
The model receives raw grayscale /255 in 256x256 crops, with three-view TTA and
Hann blending. Cleanup selects crops; it does not mask pixels inside a crop.
An explicit `candidate_mask` overrides base selection/cleanup, while seeded
mode still cleans its independently detected seeds. `grid` disables seed crops;
use `--no-clean-components --inference-mode grid` for the legacy grid selector.

Output processing runs in this order: high threshold, supported low-threshold
bridges, optional closing, connected instances, final area cutoff. The tested
starting preset is high threshold 0.65, low threshold 0.30, max gap 12 pixels,
initiating chunks >=100 pixels, bridge radius 2, local search margin 20, and
output area cutoff 475 pixels. The input 100-pixel cutoff and output bridge
100-pixel initiating size are separate settings.

`python -m pipeline.evaluate --checkpoint <checkpoint>` compares the original
crop plan with up to two adaptive 64-pixel shifts across straight cutoffs of at
least 8 pixels. The shift trigger uses the fixed 0.65/475/0.30/12 preset, so
adaptive maps can be reused across the output tuning grid. Both crop plans
use the same three-view averaging and Hann blending for seeded inference.

The PQ sweep tests pixel thresholds 0.55 through 0.80, area cutoffs
150/200/250/400/475/550/650, bridge low thresholds 0.25/0.30/0.40 and gaps
8/12/24, with a no-bridge control. It also tests retaining components down
to 100 or 200 pixels when the mean probability of the final mask is at least
0.95 or 0.98. All larger components follow the normal area rule. Ties favor
the original crop plan and simpler output rules. Use `--no-adaptive-crops`
or `--no-small-mask-rescue` to omit either search dimension, or set
`--small-min-areas` and `--small-confidences` to change the rescue grid.

Configure the input policy with `--selection-min-area`,
`--selection-neighbor-gap`, and `--[no-]clean-components`. Input settings are
fixed during each run: changing them requires fresh model inference and a new
PQ sweep. Tune output bridges with `--bridge-low-thresholds`,
`--bridge-max-gaps`, `--bridge-seed-min-areas`, `--bridge-radii`, and
`--bridge-path-box-margin`; `--no-bridge` excludes bridge candidates.

Tuning and final instance scoring follow the organizers' supplied self-evaluation
notebook: every pair with float32 IoU > 0.5 is a TP; predictions/GT with no
qualifying partner are FP/FN. Counts and IoUs are pooled over nonempty annotator
drawings, with no consensus or one-to-one assignment. Empty drawings are absent
from its GT CSV and are omitted from instance scoring. Zero-denominator PQ is 0.
Split/merge diagnostics count any positive overlap. Pixel metrics retain their
existing conventions. This matches the supplied reference, not a confirmed
hidden leaderboard implementation. The postprocessing search and final
RLE check both use this metric. Scores selected on validation are tuning estimates.

`best_postprocess.json` schema 3 saves the metric version, cleaner selection,
adaptive trigger and shift settings, small-mask rescue rule, bridge configuration, threshold, area cutoff,
closing, raw component filter, mode/budget, stride, TTA, and inference batch
size. `sweep.csv` records both input policy and every bridge candidate. The
selected PQ and counts are checked against the independent COCO RLE scorer.
Use `python -m pipeline.predict --checkpoint <checkpoint> --postprocess
<best_postprocess.json> --out submission.csv` to reproduce validation settings;
the notebook does this automatically. CLI overrides require revalidation for a
comparable PQ. Omit `--postprocess` to use the new tested preset. Older saved
JSONs without cleaner-selection/bridge fields keep both disabled, preserving
their original behavior. Historical direct calls to `probability_to_instances`
also retain non-bridged behavior unless a bridge dictionary is supplied.

Checks from the repository:

```text
python tests/pipeline_check.py
python -m unittest discover -s tests -p test_pipeline_runtime_reporting.py -v
python -m pytest tests/test_pipeline_training_optimizations.py -q
# Optional real CUDA/Inductor validation (set FILAMENT_TEST_CUDA=1 first):
python -m pytest tests/test_pipeline_training_optimizations.py -k cuda_inductor -q
```
