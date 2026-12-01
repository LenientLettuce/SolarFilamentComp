# Local MAGFiLO 1.0 cache

The retained main-pipeline cache is `cache/filament_tiles_684b23a882cd3f45.sqlite3`.
Its metadata identifies the original MAGFiLO 1.0 training images, 256 px tiles,
and the `ratio2-one-to-one-3px-v2` annotation policy. It was built with a
361-file training scope. Its matching annotation bundle is
`cache/annotation_policy/83a95ea93040731d1d8a5e57/`.

The current default split has 601 training files. Run `python build_cache.py`
from the repository root to build a cache for that split, or pass
`--split-path` to choose another split. Each split and preprocessing recipe
has its own cache identity. Caches and source images are local Git-ignored files.

## Historical non-solar transfer cleanup — 2026-11-21

At the user's explicit request, non-solar crack/root/retinal datasets, their downloads, synthetic arrays, transfer experiment training caches and redundant weights were deleted. This overrides the earlier retain-unique-weights policy for these experiments. Reports, figures, compact metric/provenance records, a consolidated transfer_datasets/LESSONS_LEARNED.md and the best 16/16 solar-only baseline (epoch17) remain. Removed 30,241 files / 10.738 GiB logical size, with about10.8 GiB measured free space gained. Checksums and CPU inference verified the retained baseline. MAGFiLO source data and unrelated solar models/caches were preserved. See transfer_datasets/cleanup_manifest.json and cleanup_verification.json.

# Persistent tile cache

## Storage policy updated 2026-11-19

The user identified `MOAB/` and `the Nightmare Spell/` as the main future work
areas. Other experiment folders are stale for future training: retain their
reports, findings, configurations, code, and unique trained weights, but excess
derived training caches may be removed after checking active dependencies.
Keep original images/annotations and the core prediction data needed to support
reports. Shared caches may be consolidated only when readers and writers remain
safe; identical arrays that training overwrites in place must not be hardlinked.

The cleanup reclaimed 27,369,619,456 bytes (25.49 GiB) of measured free space on
`D:`. It removed 18 derived raw tile databases and sidecars, cleared generated
Python/test caches, and transparently compressed historical diagnostic arrays.
Active Nightmare Spell expert/gate maps and checkpoint dependencies were verified
afterward. Broader historical array deletion was rejected by automatic approval
review, so those arrays remain available for reports.

Detailed manifests and archived regeneration metadata:

- `transfer_datasets/local_provenance/storage_cleanup_2026-11-19.json`
- `transfer_datasets/local_provenance/moab_training_cache_cleanup_2026-11-19.json`

The descriptions below explain cache generation and invalidation.

The main training pipeline and `build_cache.py` now default to the **2× training
annotation policy**. A single matched mask is retained below 2× the union area
of its corresponding fragments; at/above 2× it is discarded in favor of those
fragments. Only training filenames are transformed; validation and test targets
retain their original masks. `--annotation-policy none` restores original labels.

The default policy also replaces the larger original mask in isolated one-to-one
matches when symmetric foreground agreement within 3 native Euclidean pixels is
strictly below 50%. The smaller original mask is used in the affected drawing;
sample multiplicity is retained. Any-overlap groups with split/merge ambiguity,
unmatched masks, equal areas, and agreement at/above 50% are excluded from this
new rule. Three-drawing comparisons use original masks and preserve unaffected
drawings. Version `ratio2-one-to-one-3px-v2` invalidates previous derived targets
and cache identities without overwriting old files.

Policy preparation creates an immutable derived annotation JSON, decision audit
and manifest under `cache/annotation_policy/<signature>/`. Version, original
annotation hash and training-file scope determine its identity; its content hash
then determines the SQLite filename. A different split/fraction cannot silently
reuse differently cleaned targets.
The low-level `pipeline.cache.build_cache()` still rasterizes the annotation file
it is explicitly given; policy application is handled by training/CLI preparation.

Training and validation targets use canonical COCO rasterization through
`pycocotools`: fractional polygon coordinates, multipart polygons and COCO RLE
are preserved. `pycocotools` is required; there is no OpenCV/Pillow fallback.
The `pycocotools-coco-v1` rasterizer identifier participates in the cache hash,
so default cache paths automatically rebuild masks separately from old OpenCV
caches. An explicitly supplied old cache path is rejected on metadata mismatch.

`filament_cache.py` replaces the notebook's in-memory `all_tiles` payload with a
single SQLite file. The database is both a manifest and a data store: each stable
`sample_id` maps to raw uint8 image bytes, COCO RLE mask counts, and source metadata.
Images have no compression or decompression step. The codec signature selects a
new cache path automatically. Compressed caches require a rebuild for the
current reader.

Build (or resume) the default 256-pixel cache:

```powershell
python build_cache.py
```

The filename is derived from the annotation content and preprocessing settings.
The builder commits one source annotation record at a time. Rerunning it skips a
complete record when its JPEG size and modification time still match; incomplete
or changed records are rebuilt atomically.

`Pipeline.ipynb` builds the 256-pixel cache automatically and trains only on tiles
with a positive annotation mask. Tile size is part of the cache signature.

In `old/AnalyzeFilaments.ipynb`, keep the existing split creation and replace the
`all_tiles` construction plus `FilamentTileDataset` setup with:

```python
from filament_cache import (
    CachedFilamentTileDataset,
    default_cache_path,
    sample_ids_for_source_images,
)

annotation_path = file_path
cache_path = default_cache_path("cache", annotation_path, tile_size=256)

train_sample_ids = sample_ids_for_source_images(
    cache_path, train_ids, only_positive=True
)
val_sample_ids = sample_ids_for_source_images(
    cache_path, val_ids, only_positive=True
)

train_dataset = CachedFilamentTileDataset(cache_path, train_sample_ids[:6000])
val_dataset = CachedFilamentTileDataset(cache_path, val_sample_ids[:1000])
```

The existing `DataLoader` and training loop can remain unchanged. Set
`num_workers` above zero to enable parallel reads; every worker opens its own
read-only SQLite connection after it starts. Grid-only caches contain no
train/validation field. Dense caches include the selected training scope in their
configuration and must use the matching split.

# Annotation-guided training crops

Main training and `build_cache.py` add the dense notebook's annotation-guided
crops after the existing 2× split/merge policy: shift 128, at most three views
including the initial anchor, and up to two checkpoints for small clipped
instances. Positive grid crops remain; empty grid crops remain available for
`--neg-ratio`. Targets are the complete adjusted drawing union in every crop.
Validation drawings keep original masks and grid coordinates. Inference does
not use annotation-guided coordinates.

`default_cache_path` and `build_cache` accept `dense_image_ids` for the training
scope. The scope and crop policy are part of the cache signature, so old caches
remain separate. Low-level calls without this keyword retain grid-only behavior.
Off-grid samples have exact pixel `y`/`x` coordinates; `tile_row`/`tile_col` are
their containing grid cells and need not be unique. Sample IDs use exact pixel
coordinates for drawings with dense crops. No existing cache is overwritten.

