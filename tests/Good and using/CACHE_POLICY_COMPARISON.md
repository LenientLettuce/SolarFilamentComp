# Training-cache 2× policy ablation

Use the [cache policy notebook](../Filament_Cache_Policy_2x_Comparison.ipynb) to reproduce the comparison. The saved notebook starts with cleared output cells.

The notebook embeds a snapshot of the current pipeline and its own policy/runner. Uploading this notebook plus the MAGFiLO dataset is sufficient; it does not import the repository's `pipeline/`, EDA outputs, or authoring helpers at runtime. Dependencies are listed in its introduction. The embedded code materializes under the selected output directory, leaving the repository package and original data unchanged.

- Baseline: original per-drawing masks.
- Policy: below 2× single-mask/fragment-union area, discard the fragments and retain the single mask. At exactly 2× and above, discard the whole mask and retain the original smaller fragments separately. Apply the winning geometry to contributing training drawings to remove contradictory targets. Keep original source-drawing multiplicity.
- Cross-drawing overlap grouping uses >=20 intersecting pixels and >=25% of the smaller mask. One-to-one and unmatched components remain unchanged. Conflicting three-drawing decisions remain unchanged and are audited; no arbitrary split/merge is forced. If multiple candidates in the agreed family remain, mean group-union overlap support and then drawing ID select one original candidate set.
- Tune/test annotations remain original. Full fraction gives 601 train, 53 tune and 53 internal test files, using the saved base split and earlier seeded tune/test partitioning method. These internal holdouts have already been explored; interpret the comparison as exploratory. Competition test images lack labels locally.
- Same UNet3Plus width 4, cat channels 4, five levels, deep supervision, Adam at 1e-4, positive-only 256-pixel tiles, flip/rot90 augmentation, and seeded three-view inference as the current Pipeline. Both arms start from the same seeded weights, train for ten epochs by default, and use the same positive sample cap per epoch (the smaller available arm count). An initialization hash and actual training exposure audit enforce comparability. No wall-clock cutoff.
- Each arm selects its best checkpoint on original tune Dice. It chooses post-processing from the same original tune-PQ grid. Both choices freeze before strict original-label test PQ. A shared-baseline post-processing score is also reported, along with paired bootstrap intervals over test images.

Set `DATASET_ROOT` only if autodetection is ambiguous; adjust `RUN_FRACTION` for a pilot, then use a new output directory for a full run. The cache-preparation cell fails if the selected training subset has no actual policy changes. Interrupted training is not silently resumed: use a new output directory. Completed matching runs may be reused. Restart the kernel before changing experiments after the embedded package has been imported.

Outputs include a full config/source/data fingerprint, original split, training-only decision audit, per-arm content-addressed SQLite caches, training histories/checkpoints, initial-weight and budget audit, tune sweeps, frozen inference settings, per-drawing test counts, aggregate PQ/SQ/RQ and pixel scores, paired bootstrap results and a comparison plot. The score is normal strict one-to-one PQ; grouped annotation IoU is not substituted for it.

## Recorded pilot results

The pilots used 6 and 16 internal-test files respectively. Compare arms within a pilot and post-processing setting.

| Run | Arm | Post-processing | Test files | Drawings | PQ | Pixel IoU | TP | FP | FN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ratio2_20261026_221244 | baseline | own_tuned | 6 | 8 | 0.217901 | 0.438245 | 26 | 50 | 52 |
| ratio2_20261026_221244 | baseline | shared_baseline | 6 | 8 | 0.217901 | 0.438245 | 26 | 50 | 52 |
| ratio2_20261026_221244 | policy_2x | own_tuned | 6 | 8 | 0.23256 | 0.467836 | 27 | 42 | 51 |
| ratio2_20261026_221244 | policy_2x | shared_baseline | 6 | 8 | 0.223763 | 0.467483 | 27 | 48 | 51 |
| ratio2_20261026_222511 | baseline | own_tuned | 16 | 22 | 0.291073 | 0.479413 | 110 | 183 | 95 |
| ratio2_20261026_222511 | baseline | shared_baseline | 16 | 22 | 0.291073 | 0.479413 | 110 | 183 | 95 |
| ratio2_20261026_222511 | policy_2x | own_tuned | 16 | 22 | 0.290863 | 0.483893 | 105 | 166 | 100 |
| ratio2_20261026_222511 | policy_2x | shared_baseline | 16 | 22 | 0.273957 | 0.466237 | 97 | 160 | 108 |
