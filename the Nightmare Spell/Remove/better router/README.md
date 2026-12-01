# Better initial proposals and native-resolution router

Start with `run_002/COMPARISON.md` and `run_002/final_comparison.png` for the
complete results from both detector revisions. The balanced refined ridge/router
preset selects 46.33 tiles/frame with 99.21% of validation instances at >=99%
mask coverage, versus legacy CLAHE's 44.92 tiles/frame and 96.36% coverage.
The native router alone at its fixed 95% tile-recall cutoff selects 55.20
tiles/frame with 100% instance coverage at that criterion on these frames.
The original router selected 74.80 tiles/frame. These are measured crop-footprint
coverage results; they do not imply perfect segmentation.

This is an isolated experiment. Existing inference files and model checkpoints
are unchanged. No segmentation models are loaded and no PQ scores are computed.

`proposals.py` replaces CLAHE percentile selection with a lightly denoised raw
image, two background subtraction scales, and locally noise-normalized dark
response. Strong seeds must support weaker connected bodies. Absolute response,
minimum seed support, permissive elongation, and minimum per-tile component
support suppress isolated noise. There is no required top percentage or maximum
filament length. These are proposals for full raw tiles, never output masks.
Three fixed sensitivity presets expose the coverage/compute tradeoff. The small
disk-edge guard and thresholds can miss limb/faint structures; measured coverage
determines whether the detector is useful.

That first detector proved too permissive. `coherent_proposals.py` is the refined
version: locally noise-normalized, multiscale Hessian dark-ridge response, seed/body
hysteresis, shape checks for every component, and filled solar-disk outlines to
avoid erasing dark interior targets. `benchmark_ridges.py` compares four fixed
presets and their combinations with the frozen native router. Its selection uses
tuning files only; validation frames are reused diagnostically. The strict preset
saves more tiles but loses small instances; inspect the size-band report.

`router.py` accepts native 256x256 grayscale plus a derived local contrast
channel. It has 26,490 parameters, four convolutional stages, pooled tile
classification, and an auxiliary spatial head supervised by max-pooled union
masks. Training samples occupied tiles, hard empty tiles accepted by the old
router, and ordinary empty tiles. Random rotations/flips preserve target
alignment. A positive label includes any annotated pixel; small fragments are
not silently relabeled as negatives.

The 601 original training files are deterministically split into 481 router
training, 60 tuning, and 60 threshold calibration files. The original 106
validation files are kept untouched for final comparison. Each JPEG belongs to
one split regardless of annotator count. Tuning average precision selects the
checkpoint; calibration chooses cutoffs at 95%, 98%, and 99.5% occupied-tile
recall. Sampling balance means router scores should not be interpreted as
calibrated probabilities.

The experiment compares the actual legacy CLAHE seeded planner, the original
64px MOAB router, every detector preset alone, the native router alone, and all
detector/router combinations. It measures instance coverage from the union of
tile footprints at 50%, 90%, and 99% of instance area, tiles/frame, empty-tile
percentage, area-weighted coverage, and size bands. Annotator instances are
counted separately. Empty means no overlap with any available annotation,
which is not proof that no physical filament exists.

The CLAHE baseline uses its default 256px stride plus centered seed tiles. The
router/detector comparisons use the same 121 tiles at stride 192; their ablations
therefore share geometry. The original MOAB router runs directly on this grid,
without the CLAHE planner before it. The older router used a larger training
pool, so this is a practical replacement experiment rather than a controlled
architecture-only study.

Run from the repository root:

```powershell
.\.venv\Scripts\python.exe -u 'the Nightmare Spell/better router/experiment.py' --epochs 24 --out 'the Nightmare Spell/better router/run_002'
.\.venv\Scripts\python.exe -m pytest 'the Nightmare Spell/better router/test_experiment.py' -q
```

`run_002/REPORT.md`, `coverage_summary.csv`, and `coverage_report.json` contain
the longer 24-epoch trial results. `run_001` is the initial eight-epoch trial;
its raw-image/target preparation cache was reused by `run_002`.
After all 24 epochs completed, the longer trial's redundant CLAHE pass was
stopped and `reuse_proposals.py` reused the first trial's fixed detector/CLAHE
proposals. All 226 native-router score arrays were recomputed using the 24-epoch
checkpoint. `proposal_cache_provenance.json` verifies matching splits, data and
detector code; `run_002_coverage.log` records the completed coverage evaluation.
`fast_coverage.py` computes the same footprint coverage using foreground pixel
coordinates; its result is tested against dense indexing on real masks.
`ridge_coverage_report.json` and `ridge_coverage_summary.csv` hold the refined
detector results; `comparison.json` and `COMPARISON.md` consolidate both phases.
Run `finalize_results.py` to rebuild the combined table and figure.
`manifest.json` records exact splits, data identities, and code hashes;
changed inputs/code/settings require a fresh `--out` directory. Raw images and
spatial targets are memory-mapped instead of held in GPU memory. A completed
preparation cache and trained checkpoint can be reused after interruption.

`inference.CropSelector` is an opt-in adapter returning native crop coordinates
for an explicitly named policy; no production default is replaced. Prefer a
policy supported by the measured coverage table. The primary recommendation is
chosen on tuning files by minimum tile count while keeping both 90% and 99%
instance coverage within 0.5 percentage points of the original router. Validation
is reported once, rather than used to select a threshold.
