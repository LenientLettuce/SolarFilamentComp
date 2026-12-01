# Local UNet3+ computation study

This report accompanies [the reproducible measurement tables](MEASUREMENTS.md),
[run instructions](README.md), and raw JSON/trace evidence in `results/`.
Final observations are based on the measurements and checks described below.

**The best first execution experiment is native CUDA BatchNorm: 2.04x eager
training throughput with the original architecture and compatible state.** It
has measurable floating-point gradient differences and keeps eager memory use,
so validate its trajectory and target-batch memory before adopting it.

**The best architectural candidate is projection before upsampling: 2.07x
compiled training throughput and 43% less allocated memory versus the compiled
reference.** Its short-run full-frame PQ is 0.165 versus 0.146 reference, with
slightly higher Dice but lower precision. The 11-file Dice interval includes no
change. It is promising, not a demonstrated final-accuracy improvement.

The aggressive combined decoder is fastest in the compiled inference
microbenchmark but slower than projection-first for compiled training. Its
full-frame Dice regresses in this short check, so it is not the first model to
promote. No production pipeline, original checkpoint or existing cache was
edited. All new code, data and artifacts are in this folder.

## Scope and controls

The study runs on an 8 GiB NVIDIA RTX 4060 under Windows, using the existing
Python 3.14.2 / PyTorch 2.13.0+cu132 environment. All model configurations have
BASE and CAT <= 20. The five-level encoder's derived channels reach 320; the
limit applies to the BASE/CAT hyperparameters, as requested.

The selected data fraction is 0.10 of the existing training and validation file
splits separately, seed 42. Production rounding gives 61/601 training files and
11/106 validation files: 72/707 total, approximately 10.18%. All annotator
drawings for those files remain in their respective split. Training-only ratio2
annotation handling and dense crops are preserved; validation annotations are
original. No test files are used.

A new timestamped cache was built in this folder before any model run. It built
120 drawing sources and 8,254 total crops, with zero reused sources. The default
positive-only training selection gives 1,790 training and 209 validation crops.
SQLite integrity and exact source-file membership were checked. Preparation
took 81.08 seconds. `data_manifest.json` records paths, hashes, selected files,
source IDs, and sample IDs. Existing caches and model files were not changed.

The GPU is a desktop display device, not a dedicated benchmark machine. Model
variants run sequentially in fresh subprocesses. Three timing blocks quantify
short-run variability but are not independent machine/session repetitions.
Timings must not be extrapolated as measured speedups for a larger model or a
different GPU. The permitted increase to 30% is not required for the hardware
cost comparisons; accuracy confidence has separate limits below.

## Where the reference spends arithmetic

At BASE=CAT=20, five levels, tile size 256, the model has 2,643,145 parameters.
Forward Conv2d work, including training auxiliary heads, totals 19.363 GMAC per
tile. A MAC means one multiply-accumulate; this is not a count of every operator
or backward work and is not reported as GFLOPs.

| Region | Forward Conv2d GMAC/tile | Share |
|---|---:|---:|
| All encoder blocks | 1.663 | 8.59% |
| All decoder blocks | 17.621 | 91.00% |
| Finest decoder alone (included above) | 13.448 | 69.45% |
| Primary + auxiliary output heads | 0.079 | 0.41% |

`FullScaleFusion` resizes every source to the destination resolution before a
3x3 convolution/BatchNorm/ReLU projection. At the finest stage, the 320-channel
16x16 bottleneck becomes 320x256x256 before being reduced to 20 channels. This
one expanded tensor is 40 MiB per tile in FP16 (80 MiB at benchmark batch 2).
The concatenated decoder width is 100. Its final 100->100 3x3 convolution costs
5.898 GMAC per tile; the bottleneck's resized 320->20 projection costs 3.775.
This is large spatial work, even though the checkpoint is relatively small.

FP32 parameters, gradients and Adam's two moment arrays together are only about
40.3 MiB at this width (excluding temporary buffers and allocations). This is
small relative to the measured training peaks. The primary and auxiliary output
heads together account for only 0.41% of forward convolution arithmetic, so
removing supervision heads does not directly address the dominant decoder work.

Moving the bottleneck projection to 16x16 reduces *that projection's* convolution
arithmetic by 256x and upsamples 20 rather than 320 channels. It does not reduce
the whole model by 256x, and the convolution/nonlinearity/resize ordering changes
the learned function and BatchNorm statistics.

## What eager profiling adds

The warmed reference trace contains approximately 282.7 ms of GPU kernel time
over three training steps. Kernel-name grouping attributes approximately 52.8%
to BatchNorm, 21.7% to convolution/GEMM and 11.6% to resampling/pooling. Remaining
kernels include loss, activation, copy, reduction and optimizer work. This is an
eager trace with profiler overhead, not a prediction of compiled execution.

These shares use raw `kernel` trace events, excluding nested user annotations
and CPU operator totals so their GPU time is not double counted. The grouping
is heuristic: exact algorithm/kernel classification can be refined in a vendor
profiler. The main implication is well supported: theoretical convolution MAC
reduction alone is insufficient to predict training speed here.

## Candidate definitions and mathematical changes

| Variant | BASE/CAT | Change relative to reference |
|---|---|---|
| reference20 | 20/20 | Production architecture at the local width cap |
| reference16 | 16/16 | Both encoder and decoder narrower |
| narrow20_12 | 20/12 | Encoder unchanged; decoder width 100 -> 60 |
| narrow16_8 | 16/8 | Smaller encoder, decoder width 40 |
| project_first20 | 20/20 | Conv/BN/ReLU before resize on upsampling paths only |
| pointwise20 | 20/20 | Path projections 3x3 -> 1x1, same resize order |
| separable20 | 20/20 | Fusion 3x3 -> depthwise 3x3 + pointwise 1x1 |
| combined20_12 | 20/12 | Narrower CAT + 1x1 paths + projection before upsampling + separable fusion |
| native_bn20 | 20/20 | Original architecture; native PyTorch CUDA BatchNorm instead of cuDNN |

All retain five levels, primary output, four full-resolution auxiliary heads,
and the existing loss and deep-supervision weighting. All benchmarks check five
correctly shaped outputs, finite loss and finite gradients for every parameter.
The projection-first model starts from identical reference weights to isolate
operation order. Separable-only models retain the reference projection weights;
other tensor shape changes require a new decoder initialization. Shared-width
encoders have identical initialization.

All architecture variants require retraining and quality comparison. The
native-BN backend experiment retains the original BatchNorm equations and state
and is checked separately for floating-point output/loss/gradient/buffer parity.
Even the
same-parameter-count projection-first model is not a checkpoint-preserving
refactor. The combined result bundles several changes and cannot assign its
speedup or accuracy change to an individual factor.

## Measurement interpretation

Microbenchmarks measure resident-input computation: actual cached grayscale
tiles and masks, batch 2, FP16 AMP, channels-last, float32 loss, fused Adam,
eight warmup steps, then three blocks of 15 optimizer steps. CPU/GPU synchronize
only around timed blocks. Dataset decode, host-to-device transfer, metrics,
deadline checks, DDP communication, full-frame planning and stitching are
excluded. The input and model/optimizer allocations are included in allocated
memory figures. Reserved memory includes allocator/capture pools; it is not
added to allocated memory. Inference measurements are separate single-view and
three sequential TTA views. They include sigmoid and view alignment, not CPU
stitching. Compiled inference also compiles its eval graph.

The compiled comparisons use default mode and compile the existing model and
unchanged loss together. Compilation, CUDA/cuDNN initialization and graph
warmup are excluded from steady-state timing. Preflight and warmup durations are
saved separately where instrumented; compiler caches are local to this folder
and may be reused. These are not universal cold-cache compile-time estimates.
Short-run savings must amortize setup costs in a real training budget.

Learning probes use all selected positive tiles for three epochs, batch 8,
learning rate 1e-4, identical shuffle order and flip/rotation RNG seeds. They use
eager execution to compare architecture learning under the same execution
settings. Training loss averages all five heads; eval loss uses the primary
head. Their absolute values should not be compared as the same objective.
Experimental checkpoints are the final third epoch, not independently selected
best epochs. Full-frame quality therefore compares identical data exposure.
Learning and full-frame checks disable cuDNN algorithm search to avoid its
per-shape startup cost in short runs. The speed benchmarks enable it; learning
epoch times are consequently not a direct validation of those microbenchmarks.

Full-frame checks use all 11 selected validation files, original annotations,
seeded inference with the default 32 additional-crop budget, stride 256, three
TTA views, threshold 0.5 and no closing/area filter. Pixel counts and instance PQ
include false positives and uncovered pixels. No threshold is tuned on these
files. Frame timings include planning/stitching and initial shape setup, so they
are descriptive end-to-end timings, not the warmed microbenchmark.

## Accuracy limits

Three epochs on one seed and 11 held-out files cannot establish converged
segmentation quality or a reliable thin-filament/PQ ranking. Small-target tile
Dice (<=256 target pixels) is an area proxy, not a direct filament-width metric.
Positive-tile validation alone misses empty-region false positives, which is why
the full-frame check is also included. A larger data fraction alone would not
resolve limited training duration, seed variability or changed convergence
behavior. Architecture adoption needs a longer controlled run and matching
full-frame validation. This study can establish compute savings while leaving
final model quality unresolved.

The projection-first and combined experiments are not production checkpoint
formats. If adopted, `fusion_kind` must become explicit model/checkpoint metadata
and be reconstructed by the loader. Projection-first has identical tensor keys
and shapes to the original decoder: blindly loading its weights into the
original forward would silently execute a different model. The study's separate
experimental checkpoint format prevents accidental use through the production
loader.

## Findings from the controlled timing comparisons

1. **Target the full-resolution decoder before shrinking the encoder.** Reducing
   CAT from 20 to 12 cuts forward convolution work from 19.36 to 9.39 GMAC/tile.
   Eager training improves 100.65 -> 66.02 ms/step. Under default compilation,
   the improvement remains, 58.49 -> 43.42 ms/step (1.35x throughput), with
   allocated memory 0.494 -> 0.380 GiB. This is a useful configurable baseline
   ablation, but changes decoder capacity and needs retraining.

2. **Projection before upsampling is more promising than arithmetic counts alone
   suggest.** With BASE=CAT=20 and exactly the same parameter count, eager
   training improves 100.65 -> 66.89 ms. Compiled training improves 58.49 ->
   28.22 ms (2.07x throughput), allocated memory 0.494 -> 0.280 GiB, single-view
   inference 9.24 -> 6.33 ms and three-view inference 27.84 -> 17.99 ms.
   Its 10.70 GMAC/tile exceeds narrow20_12's 9.39, yet it is faster when compiled.
   Removing wide high-resolution intermediates is consistent with this result;
   the exact compiled-kernel explanation needs a compiled trace, not the eager
   trace alone. Convolution-MAC rankings are not runtime rankings.

3. **Replacing just the convolution type gives modest eager gains here.** The
   pointwise-only variant takes 89.31 ms/step and the separable-fusion-only
   variant 92.71, versus 100.65 reference. Each leaves the expensive resize-first
   paths/large-spatial normalization largely intact. These isolated changes are
   less compelling than projection order or narrower decoder paths, regardless
   of their attractive arithmetic reduction.

4. **Combining changes is the strongest eager speed result.** combined20_12
   reaches 39.27 ms/step (2.56x throughput vs eager reference), allocated memory
   0.244 GiB (62% lower), and 2.13 convolution GMAC/tile (89% lower). Its encoder
   is unchanged, but the decoder changes substantially. Accuracy, convergence
   and the compiled comparison must determine whether this extra complexity
   earns its place over projection-first alone.

   **Compiled result:** 36.47 ms/step, slower than projection-first's 28.22 ms
   despite much lower MACs. Its three blocks range 32.91–36.58 ms, so this
   comparison is noisier than the others, but all blocks remain slower than
   projection-first. Allocated memory is lower at 0.211 GiB; single-view
   inference is 4.00 ms and TTA 10.11 ms, faster than projection-first. It is an
   inference-oriented candidate, not the training-speed winner. The reason for
   its weaker compiled training benefit is unresolved; an expensive gradient
   kernel or compiler interaction is a hypothesis, not a measured diagnosis.

5. **Compilation helps, but has a real setup cost.** Reference training improves
   100.65 -> 58.49 ms/step with stable GradScaler scale during timing. Its first
   training warmup takes 218.97 seconds, versus 1.05 seconds for eager warmup,
   after separate preflight/CUDA/cuDNN setup. At this batch/shape, dividing the
   additional warmup cost by the 42.16 ms step saving gives roughly 5,170 steps
   to amortize it (about 10,340 tiles), ignoring eval compilation and cache
   reuse. This illustrative break-even is machine/cache/workload-specific.
   The production notebook already enables compilation, so architecture gains
   should primarily be assessed against the compiled reference, not the eager
   one. An additional allocator or cache tweak is not a substitute for removing
   expensive model work.

6. **Layout is worth measuring rather than assuming.** A contiguous NCHW eager
   reference takes 88.43 ms/step versus 100.65 ms channels-last (about 14% higher
   throughput), but its single-view inference is only slightly faster, 16.35 vs
   16.88 ms. This is not a compiled-layout comparison and does not justify
   changing the compiled production path on its own. The channels-last compiled
   projection-first result remains the strongest tested training candidate.
   The production checkpoint loader creates ordinary contiguous weights; this
   study's architecture/inference comparisons use channels-last consistently.
   Validate a production inference layout change separately if adopting it.

   The NCHW eager trace attributes only 2.5% of kernel time to BatchNorm but
   53.6% to resampling/pooling, versus 52.8% and 11.6% channels-last. Switching
   layout trades one hotspot for another. A native-CUDA BatchNorm backend check
   therefore isolates the normalization implementation while retaining
   channels-last convolution and interpolation. Generated Inductor source in
   this study's cache already includes fused native-BatchNorm/gradient Triton
   kernels, so any eager-native-BN advantage must not be assumed to add to the
   existing compiled speedup.

## Real-data learning results

All four models complete the same 672 training batches across three epochs.
Every epoch covers all 1,790 selected training crops. Final positive-tile Dice
is 0.4729 for reference20, 0.4879 for narrow20_12, 0.4792 for project_first20,
and 0.4819 for combined20_12. These small differences are not evidence of a
converged accuracy ranking. None of the variants shows an obvious learning
collapse in this check.

Ordinary eager, batch-8 training epochs take approximately 99 s reference,
64–65 s narrow, 64 s projection-first, and 37 s combined, with peak allocated
memory 2.435, 1.992, 1.227 and 0.858 GiB respectively. These include real cache
loading, augmentation, H2D, loss, backward and optimizer work, but exclude
validation and checkpoint saving. They disable cuDNN search and use a different
batch size from the autotuned compute microbenchmarks. The saving survives the
actual data path; the magnitudes are not interchangeable with batch-2 timings.

Final small-target tile Dice is only 0.0475 / 0.0564 / 0.0461 / 0.0776 in that
same model order. All models therefore still struggle on these 36 small-target
tiles. The positive-tile sample is not enough to establish thin-filament quality,
and short-run similarity must not conceal that unresolved weakness.

Native-BN parity uses identical weights and the same two actual cached tiles,
in both FP32 and FP16 autocast. Its observed absolute loss errors are 1.13e-6
and 4.77e-7; relative L2 gradient differences are 1.06% and 1.82%; maximum
running-buffer differences are 1.30e-5 and 2.00e-5. This passes the declared
exploratory thresholds (loss <1e-3, gradient relative L2 <2%, buffers <1e-3),
but does not imply bitwise equivalence or a validated long optimizer trajectory.
Raw checks are saved in `results/native_bn_parity.json`.

## Native BatchNorm backend result

The original BASE=CAT=20 architecture with channels-last and native CUDA
BatchNorm reaches **49.42 ms/step**, versus 100.65 ms for cuDNN eager BatchNorm:
**2.04x throughput**, with identical 19.36 GMAC/tile and 2,643,145 parameters.
This also beats the measured default-compiled reference's 58.49 ms/step by about
18% in throughput, without its 219-second training compile warmup. The native
eager warmup itself is 0.64 seconds after separate cuDNN convolution preflight.
Inference remains effectively unchanged (16.59 ms single-view, 49.16 ms TTA).

This isolates a substantial local normalization-backend cost. It does not
require a redesigned decoder or a different loss. State keys, buffers and
parameter shapes remain compatible with the reference. The existing
`BatchNorm2d.forward` handles its normal counter, momentum and running-stat
updates; only the cuDNN dispatch is disabled around BatchNorm calls, and restored
for convolutions. It is an execution-backend choice, not removal of normalization.

Peak allocated memory remains 0.648 GiB, the same as eager reference and higher
than compiled reference's 0.494 GiB. A native-eager switch could therefore lose
valuable memory headroom at a larger training batch. Compiled native-BN,
native-BN plus projection-first, Kaggle hardware, and long-run training parity
have not been benchmarked. Do not add the measured speedups together. The
generated compiled source already contains fused native-BN Triton kernels;
that is a different implementation from the native CUDA backend tested here.

This is the lowest-change candidate for a local execution trial, subject to
the numerical differences and batch-memory constraints above. Projection-first
remains the fastest measured compiled training candidate and offers much larger
memory savings.

## Full-frame results and practical recommendation

The fixed evaluation covers 11 held-out files, 547 selected tiles per model,
three-view TTA and original annotator drawings. Full results and paired bootstrap
intervals are in MEASUREMENTS.md.

| Model | Pooled Dice | Instance PQ | Pixel precision / recall | Probability prediction seconds, all 11 files |
|---|---:|---:|---:|---:|
| Reference 20/20 | 0.5826 | 0.1464 | 0.6773 / 0.5112 | 26.97 |
| Narrow 20/12 | 0.6020 | 0.1665 | 0.6411 / 0.5674 | 22.45 |
| Projection-first 20/20 | 0.5905 | 0.1649 | 0.6425 / 0.5463 | 18.41 |
| Combined 20/12 | 0.5726 | 0.1607 | 0.6115 / 0.5383 | 18.75 |

All models in this full-frame table use eager channels-last inference, batch 4,
with cuDNN search disabled. Prediction timing includes crop planning, transfers,
three model views and stitching, but excludes image decoding, instance extraction
and metric scoring. It is not a compiled end-to-end deployment benchmark.
Separate image-only crop-planning calls total 8.86–9.26 seconds over these files;
those extra diagnostic calls are outside the prediction timing window. Their
cost shows why model-kernel speedups do not transfer directly to the full data
path. Projection-first is 1.46x faster for this probability-prediction workload,
versus 1.85x for its eager resident-input TTA microbenchmark. Compiled inference
must be integrated and timed separately before claiming its end-to-end benefit.

Narrow and projection-first improve recall at the expense of precision. Their
background FPR rises from 0.000819 reference to 0.001068 and 0.001023. Their
mean file-Dice differences have conditional bootstrap intervals crossing zero:
narrow +0.0147 [-0.0060,+0.0414], projection-first +0.0082 [-0.0026,+0.0204].
This does not prove either accuracy superiority or non-inferiority.

Combined regresses mean file Dice by -0.0174, with conditional interval
[-0.0340,-0.0013], and has the lowest pixel precision / highest FPR (0.001150).
Its higher PQ than reference does not erase that pixel-quality tradeoff. The
interval is conditional on these trained checkpoints, not a final architecture
verdict across seeds or longer training.

Recommended order:

1. Trial native-CUDA BatchNorm on the original architecture/checkpoint, comparing
   short loss/gradient/metric histories and memory at the actual per-GPU batch.
   The local eager result is strong, but the production compiled path and target
   GPU need their own comparison. It preserves the architecture and checkpoint
   structure and avoids redesign/retraining as a prerequisite to the trial.
2. Run a longer controlled projection-first versus reference training comparison,
   preserving encoder width, batch, data, optimizer and training budget. This is
   the strongest tested compiled training/memory improvement. Keep narrow CAT as
   a simple supported ablation; both candidates need thin-target and false-positive
   checks before deployment.
3. Keep the combined decoder as an inference/size research option rather than
   the first production training change. It saves the most theoretical compute
   but does not win compiled training and shows a short-run full-frame regression.
4. After model acceleration, profile crop planning, transfers/stitching and
   instance extraction in the real pipeline. Image-only crop plans can potentially
   be reused across model/postprocessing comparisons with complete preprocessing
   keys; that reuse was not implemented in production by this study.

The 10% cohort suffices to establish these local compute-cost differences. It
does not establish final segmentation quality; three-epoch duration, one seed,
only 11 validation files and poor small-target performance limit that conclusion.
Expanding to 30% would not by itself resolve convergence or seed uncertainty.
