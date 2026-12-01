# Non-solar transfer experiments: findings and retained artifacts

Date: 21 November 2026. This is an archive of completed exploratory experiments.
The user requested deletion of non-solar datasets, synthetic caches and heavy
experiment artifacts, retaining reports, figures, lessons and the best solar-only
baseline model. Original MAGFiLO solar data and unrelated solar models are retained.

## What was tried

Retinal vessels, plant roots and crack masks were explored as thin-structure
surrogates. Frozen-model tests used 100 sampled image/mask pairs per dataset.
Crack images were progressively styled with strong solar-like texture, attenuation
to 25% texture over annotated cracks, and whole-tile histogram matching to solar
training crops. Training masks used Gaussian sigma0.75 smoothing (replicate border),
threshold 0.5, then one-pixel elliptical expansion with zero outside for dilation.

| DeepCrack input | Pixel IoU | Connected-component PQ proxy |
| --- | ---: | ---: |
| Original grayscale |6.73%|0.00280|
| Mild solar texture |6.01%|0.00578|
| Strong uniform texture |4.63%|0|
| Strong texture, protected annotated cracks |31.31%|0.03116|
| Protected texture plus matched gray levels |42.45%|0.07340|
| Same predictions, smoothed and expanded scoring labels |45.68%|0.10858|

Frozen retinal and root results were weak: plain IoU 1.607% and 3.345%; with mild
texture 1.427% and 3.123%. Their PQ proxies were near zero. DeepRootLab correction
strokes were rejected as incomplete supervision rather than treated as full masks.
Compact original reports and per-image tables are under reports_archive/.

These are label-assisted constructed-image diagnostics: annotations controlled
texture protection, and changing annotations changed the scoring target. Semantic
mask connected components were proxy instances. Higher constructed-image scores
did not demonstrate improved real-solar generalization.

## Actual solar training comparisons

CrackVision12K contained 9,600 train / 1,200 validation / 1,200 test pairs. Deduplication
retained 9,562 unique training pairs (38 exact duplicate image/mask pairs removed).
Crack validation/test data were excluded from fitting. Synthetic training exposed
all 8 square orientations. Solar training used 4 seeded sampled orientations per crop.
Both arms shared initial seed 42 weights, fitting filenames, augmentation schedule
and solar loss/LR settings. Adam and scheduler reset at the solar transition.
The objective was 0.2 BCE + 0.8 Soft IoU, with existing ratio2/shared-segmentation solar
targets; triangular LR 1e-4 to 5e-3 with 2-epoch half-cycles. Validation targets stayed
original; full-frame evaluation used threshold 0.5, grid 256, no TTA or area filtering.

| Experiment | Transfer full epochs (synthetic + solar) | Baseline full solar epochs | Transfer IoU/PQ | Baseline IoU/PQ |
| --- | --- | --- | --- | --- |
| UNet3+ 24/24, 50% cohort, 5h/arm |4+10, plus partial epochs|15, plus partial|46.8098% /0.214149|47.8407% /0.235418|
| UNet3+ 16/16, 30% cohort, recovered comparison |20+26|26|47.4658% /0.217301|47.4735% /0.240081|

The 24/24 run had unequal completed solar exposure; it was not an equal-epoch
comparison. Its epoch selection used positive validation tiles; full-frame scoring
still covered all 106 held-out solar frames.

For 16/16, the cohort was 181 of 601 solar training filenames (4,630 positive grid/dense
crops) and 2,869 synthetic pairs. Epoch validation covered all 11,136 tiles from 106 held-out
frames / 174 annotator drawings: 1,773 nonempty and 9,363 empty (5.28:1 empty:nonempty).
Pooled validation IoU selected checkpoints; mean tile IoU was inflated by empty
tiles. Transfer failed with non-finite loss at solar epoch 27, step 454. Its last
completed epoch was 26. Baseline was then run for 26 complete epochs (about 82 minutes).
The user requested each model's OWN best checkpoint, not exactly epoch 26:

| Selected model | Solar epoch | Full-frame pixel IoU | Original solar-instance PQ | Instance FP |
| --- | ---: | ---: | ---: | ---: |
| Synthetic then solar |21|47.4658196%|0.217300506|2,915|
| Solar-only baseline |17|47.4735351%|0.240081317|2,524|

IoU was effectively tied (baseline +0.00772 percentage points), while baseline PQ
was about 10.48% higher, with 391 fewer false-positive instances. This experiment
does not support synthetic crack pretraining improving the solar model.

## Lessons

- Photometric resemblance and high label-assisted surrogate scores were insufficient
  evidence for useful transfer. The real-solar comparison is the relevant result.
- Training budgets can produce unequal real-data exposures. Report actual epochs
  and updates, and state whether comparing fixed epochs or each model's best.
- Include empty validation tiles and report pooled foreground IoU; the empty-tile
  mean alone can look good while foreground segmentation is weak.
- Similar pixel IoU can coexist with materially different instance PQ/false positives.
- Training/validation were volatile, and one arm produced non-finite loss. Keep
  the best finite checkpoint and report the failure. Its cause was not diagnosed;
  no claim is made that the LR alone caused it.
- Batch 32 caused memory pressure with 24/24. For 16/16 it was stable. Compilation
  improved the measured batch-32 steady update from~0.830s to ~0.227s (3.65x); first
  compilation and new tail-batch shapes added one-time overhead. Windows required
  one compiler thread for this environment.
- Results are single-seed validation-selected exploratory comparisons, not an
  independent test-set or multi-seed conclusion.

## Kept baseline

Best 16/16 solar-only model: ../MOAB/crackvision12k_transfer_16_16_30pct_20261121/baseline/best_model.pth
Metadata: best_model.metadata.json beside the model. Architecture: UNet3+, base=cat=16,
5 levels, projection-first fusion, native BatchNorm, one grayscale input and one
output, tile 256, threshold 0.5. Its selected solar epoch is 17. Use the retained
pipeline.models.load_checkpoint(path,device) for inference; this checkpoint stores
architecture metadata and ordinary model weights. pipeline/ and .venv/ are retained.

Archived reports refer to historical source/cache paths. Those data, predictions,
probability arrays and discarded checkpoints are intentionally unavailable after
cleanup. Retraining/re-scoring raw outputs requires reacquiring data and rebuilding
caches. The original solar dataset and the best baseline remain available.

## Cleanup verification

Cleanup removed 30,241 files (10.738 GiB logical size; approximately 10.8 GiB of measured free space gained). The baseline SHA-256 and original solar annotation SHA-256 were verified before and after deletion. The older shared solar tile cache remains; only the newer cache referenced exclusively by these experiments was removed. See cleanup_manifest.json for the exact targets and hashes.
