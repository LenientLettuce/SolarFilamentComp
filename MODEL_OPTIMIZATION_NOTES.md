# UNet3Plus memory and extra-operation optimization notes

Date: 2026-10-24. Based on the current `pipeline/models.py`, `pipeline/train.py`,
and `pipeline/predict.py`, plus the reported **11 GiB peak allocated**.
These are investigation notes, not measured speedups. The compile mode associated
with that 11 GiB reading still needs to be recorded. Keep compilation enabled,
the training batch size unchanged, and the reference model/loss intact for the
first experiments.

## What the memory figures suggest

For the configuration in the earlier Kaggle log—base channels 32, cat channels
32, five levels, deep supervision—the implementation has **6,755,365 parameters**.
Computed directly from the model on CPU:

| Storage | Approximate size per GPU |
|---|---:|
| FP32 parameters | 25.77 MiB |
| FP32 gradients | 25.77 MiB |
| Adam's two FP32 moment buffers | 51.54 MiB |
| Those four arrays combined | **103.08 MiB** |

This excludes BatchNorm buffers, DDP buckets, optimizer temporary buffers,
activations, convolution workspaces, allocator reservations and graph pools.
Nevertheless, model/optimizer state is far smaller than an 11 GiB peak.
**Activations, temporary tensors, layout conversions, workspaces and graph
allocation/reuse are the stronger candidates to profile.** This is an inference
from sizes and code, not a measured allocation breakdown.

With global batch 16 across two DDP workers, each GPU processes eight tiles.
For that local batch and FP16 storage:

| One tensor | Size |
|---|---:|
| `[8, 32, 256, 256]` | 32 MiB |
| `[8, 160, 256, 256]` | 160 MiB |
| `[8, 512, 256, 256]` | **512 MiB** |

`FullScaleFusion` resizes each incoming feature **before** its projection.
At the finest decoder, this includes expanding the 512-channel bottleneck to
256×256 before the 512→32 convolution. The five projected paths together occupy
160 MiB; concatenation creates another 160 MiB tensor; the fusion output is
another 160 MiB. These are individual tensor sizes, not an additive prediction
of peak memory: their lifetimes, backward requirements and compiler reuse matter.

An allocated peak of 11 GiB leaves nominal headroom on a 14.56 GiB device, but
also record reserved memory and total device usage. Allocated memory is contained
inside reserved memory; do not add the two. CUDA Graph private pools contain
useful tensors as well as retained storage, so the earlier 9.76 GiB private-pool
figure cannot all be called wasted overhead. Different compile modes need their
own measurements. [PyTorch CUDA memory documentation](https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-memory-management)

## Recommended order

| Priority | Avenue | Primary opportunity | Changes training mathematics? |
|---|---|---|---|
| 1 | Reduce logging/deadline synchronizations | Throughput, launch overlap | No; deadline cadence needs explicit handling |
| 2 | Compile forward and loss together | Fusion, temporary reuse, fewer layout copies | Intended no; verify loss/gradient parity |
| 3 | Profile full-resolution fusion and layout conversions | Identify the large allocations and expensive kernels | No |
| 4 | Restrict unnecessary graph captures; test allocator reuse | Graph-mode peak memory | Intended no |
| 5 | Selective recomputation in the largest decoder region | Activation memory | Intended same objective; numerical/buffer behavior needs checking |
| 6 | DDP bucket/copy settings | Small memory saving, fewer copies/launches | Intended no |
| 7 | Data-loading overlap | Throughput if GPUs wait for inputs | No, with reproducible worker seeding |
| Later | Narrower decoder or different projections | Larger architecture-level savings | **Yes**; retrain and compare quality |

## 1. Remove avoidable synchronization and metric work

Location: `pipeline/train.py`, `run_epoch`.

**Progress display currently calls `.item()` twice on CUDA tensors every batch.**
This happens even on workers with `progress=False`, because the arguments to
`bar.set_postfix(...)` are evaluated before calling it. `mininterval=5` limits
bar redraws, not those conversions. Guard display work by rank/progress and a
CPU timer; keep accumulating metrics on GPU for every tile, then transfer the
small final totals once per epoch. This preserves complete epoch Dice/IoU and
does not require reducing metric coverage. Device `.item()` calls can synchronize
CPU and GPU execution. [PyTorch tuning guide](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html#avoid-unnecessary-cpu-gpu-synchronization)

**The runtime-budget check allocates a GPU flag, performs a distributed
all-reduce, and calls `.item()` every batch.** Explore checking every fixed number
of optimizer steps instead. Every rank must execute the same collective schedule
and stop decision; independent per-rank exits can hang DDP. Document the resulting
soft-deadline overrun allowance. Start by profiling this cost rather than removing
the synchronization that makes stopping safe.

**Metrics can use fewer full-tile passes.** At probability threshold 0.5,
thresholding logits at zero avoids computing a separate float32 sigmoid for the
hard mask. Check behavior around floating-point ties before replacing the current
implementation. Compute TP, predicted foreground area and target foreground area,
then derive FP/FN/TN instead of constructing all four Boolean combinations.
These are bandwidth/launch reductions, unlikely to save multiple GiB alone.

## 2. Compile the loss with forward

Locations: `pipeline/train.py` model compilation; `pipeline/models.py`,
`UNet3PlusLoss.forward`.

Currently only the model is compiled. The five-head BCE/Dice loss runs outside
that region, creating float32 logits/probabilities, unreduced BCE tensors and
reductions. Investigate a training wrapper that compiles forward plus the same
loss, exposing only the scalar loss and the primary output needed for metrics.
This gives the compiler an opportunity to fuse pointwise work and reuse
temporaries across the model/loss boundary. Savings are a hypothesis to measure.

Preserve the float32 loss reductions, per-tile Dice smoothing of 1, equal head
weighting, AMP behavior and all auxiliary gradients. Compare scalar losses,
parameter gradients and short training histories against the reference. Wrapping
with DDP/compilation must still synchronize every parameter. Larger compiled
regions can increase initial compilation time and memory.

The original OOM happened in an AOTAutograd
`contiguous(memory_format=...)` conversion. That makes **gradient-layout copies
at the compiled-model/eager-loss boundary** a specific profiling target—not proof
that channels-last itself is wrong. Look for `aten::contiguous`, `clone`, `copy_`
and `_to_copy` before changing the memory format globally.

## 3. Profile the highest-resolution fusion first

Location: `pipeline/models.py`, `FullScaleFusion.forward`.

Inspect allocation lifetimes for interpolation, path projections, concatenation
and the final fusion convolution. Wide features resized to 256×256 are a strong
candidate; autograd may need their values for convolution weight gradients.
Simply deleting a Python list will not release tensors still needed by backward.

Keep channels-last and AMP as the initial baseline. Check whether resampling,
concatenation, loss gradients or DDP communication introduce layout conversions.
Changing layout at every boundary can erase convolution benefits. Compare a
layout alternative only after finding substantial copies in a trace.

## 4. Improve CUDA Graph reuse without shrinking the batch

The latest loop already clears gradients before forward and deletes batch outputs
after metrics. Confirm the updated ZIP is the version actually loaded on Kaggle.

Compare `default`, `reduce-overhead`, `max-autotune-no-cudagraphs`, and plain
`max-autotune` in separate fresh worker processes. Plain `max-autotune` also
enables CUDA Graphs, so it is not automatically an OOM fix. Record compilation
and graph-capture peaks separately from stable replay where possible.

Use `TORCH_LOGS=recompiles,perf_hints` for a short diagnostic run. Check whether a
smaller final batch or graph breaks create extra variants. The DDP validation
path already runs the raw model eagerly on rank zero, so that path does not add
compiled validation captures. A smaller final training batch remains a possible
additional shape. Do not casually drop tiles or pad them: padding changes
BatchNorm statistics even when padded entries are excluded from the loss.
[CUDA Graph Trees documentation](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/torch.compiler_cudagraph_trees.html)

Test the experimental native allocator option
`graph_capture_record_stream_reuse:True` in a fresh process, preserving any
existing allocator options. It targets buffer reuse during multi-stream capture;
its benefit is workload dependent. It is neither a GiB cap nor a guarantee of
smaller graph pools. Avoid changing several allocator options simultaneously.
[Allocator option documentation](https://docs.pytorch.org/docs/main/notes/cuda.html#optimizing-memory-usage-with-pytorch-cuda-alloc-conf)

## 5. Selective recomputation, if the memory gain enables faster execution

Given 11 GiB rather than an immediate OOM, aggressive checkpointing is not the
first choice: it trades memory for extra computation. A targeted experiment is
the finest-scale fusion region, especially its large resize/projection inputs.
Prefer selectively recomputing inexpensive operations over blindly replaying
all expensive convolutions. Test whether the saved memory enables graph replay
to produce a net throughput improvement. PyTorch offers selective checkpointing
and an experimental compiler activation-memory budget; the latter is a relative
activation tradeoff, **not a total-VRAM or private-pool budget**.
[PyTorch checkpointing overview](https://pytorch.org/blog/activation-checkpointing-techniques/)

This model uses BatchNorm throughout. Recomputing training blocks can repeat
buffer updates, so check BatchNorm running statistics as well as gradients and
loss. A naive wrapper around every block is not a sufficiently validated change.
Do not remove existing in-place operations or change normalization without
checking compatibility and numerical behavior.

## 6. Smaller DDP and input-pipeline opportunities

`gradient_as_bucket_view=True` can reduce separate gradient/bucket storage and
copies. Here the gradient payload is only about 25.77 MiB, so expect a modest
memory saving, not a multi-GiB solution. In PyTorch versions offering
`batched_grad_copy`, compare that option too: documentation specifically discusses
its interaction with `zero_grad(set_to_none=True)`. Check the installed version
and measure steady-state behavior. Do not toggle buffer synchronization blindly;
the model has BatchNorm buffers.
[DDP documentation](https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html)

`CachedFilamentTileDataset` does SQLite lookup, zlib decompression and augmentation
on the CPU. `num_workers=0` is currently the default. If traces show input stalls,
try a small worker count per DDP process, then measure pinned-memory transfer and
prefetching. More workers can increase host RAM, CPU contention and SQLite reads;
this helps GPU idle time, not the decoder's VRAM footprint. Do not pre-load the
entire tile cache onto the GPU.

## Validation and inference have separate costs

Rank-zero tile validation currently uses the full global batch (16), whereas
each DDP training worker uses eight. Validation has no backward activations, but
compare its peak independently while training graph pools remain resident.
Changing only the evaluation batch can be investigated without changing the
training batch, if evaluation becomes the memory bottleneck.

Full-frame validation/submission uses three sequential TTA forwards (original,
horizontal flip, vertical flip) per selected tile batch in `predict_probability`.
That extra work is intentional. With spare inference memory, benchmark batching
the three views together and aligning/averaging the same predictions afterward;
this spends memory to potentially improve utilization while leaving the training
batch unchanged. Check numerical agreement and peak memory. Reducing TTA views
is a quality/speed ablation, not a training-loop optimization. Time model
inference separately from CPU component selection, stitching and instance
extraction before attributing end-to-end delays to the network.

## Architecture experiments, only after changes that preserve behavior

These require new checkpoints and quality comparisons:

- **Reduce CAT_CHANNELS independently of encoder width.** At five levels,
  32→16 changes decoder width from 160→80. That halves the size of those decoder
  activations and quarters the MAC count of the same-resolution fusion
  convolution itself. It does not imply half the total VRAM or fourfold overall
  throughput. Measure effects on thin filaments, recall, full-frame Dice/IoU and PQ.
- **Compress before expensive upsampling.** A low-resolution bottleneck followed
  by resize can avoid expanding 512 channels to full resolution. Moving the
  current 3×3 projection/BatchNorm/ReLU before interpolation is not mathematically
  equivalent; treat this as a redesigned fusion path, not a free refactor.
- **Replace some 3×3 projections with 1×1, or use additive fusion.** Potentially
  substantial compute/concatenation savings, with changed receptive fields and
  feature mixing. Validate segmentation quality rather than only tile loss.
- **Deep-supervision ablation.** The current four auxiliary outputs are resized
  to full resolution and each receives loss. Native-resolution auxiliary losses,
  fewer heads or disabling supervision change the training objective. Also,
  single-channel heads are much smaller than 160/512-channel decoder features;
  removing them may save less memory than expected.
- **Convolution biases before BatchNorm.** The encoder already omits them;
  fusion projections/fusion convolutions still have them. Cleaning these up is
  a small optimization, not a GiB-scale memory fix, and needs checkpoint migration
  or retraining rather than silently ignoring mismatched keys.

## Measurement plan and acceptance criteria

1. Record GPU model, PyTorch/CUDA versions, compile mode, allocator options,
   channel widths, global/local batch size and deep-supervision setting. Establish
   which phase and mode produced the reported 11 GiB.
2. Run the same cached tiles in the same order for each comparison. Keep batch
   size, augmentation policy and optimizer steps fixed. Separate first-use
   compilation/capture from warmed-up execution; both still count toward the
   actual runtime budget.
3. Measure global tiles/second or seconds per optimizer step, training/validation
   time separately, and allocated/reserved peaks per rank. Use CUDA events or
   explicit synchronization around a bounded timing window, not every batch.
   The current history aggregates GPU peaks by maximum across training workers;
   validation peaks describe rank zero's evaluation.
4. Profile only a short window with CPU/CUDA activities and memory tracking.
   Inspect resampling, convolutions, concatenation, copies, reductions, host
   synchronization and NCCL separately. Enable shapes/stacks only when needed:
   the profiler can retain tensor references and perturb the very memory reuse
   being investigated. Repeat final measurements without the profiler.
   [Profiler documentation](https://docs.pytorch.org/docs/stable/profiler.html)
5. For behavior-preserving changes, verify loss/gradient agreement and full tile
   coverage. For architecture/objective changes, compare held-out full-frame
   Dice, IoU, precision, recall, FPR and instance PQ over the same files.
6. Keep changes that improve warmed-up throughput or provide useful memory
   headroom without an unacceptable quality loss. Low VRAM utilization by itself
   is not a failure, and filling spare VRAM is not a performance objective.

Avoid starting with per-batch `empty_cache()`, CPU optimizer offload, FSDP, or
indiscriminate checkpointing. They do not target the strongest evidence in this
particular model. Existing AMP, channels-last, fused Adam, early gradient
clearing and prompt batch-output release should remain the initial baseline.
