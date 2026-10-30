# Persistent tile cache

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
reuse differently cleaned targets. Original files and old caches are retained.
The low-level `pipeline.cache.build_cache()` still rasterizes the annotation file
it is explicitly given; policy application is handled by training/CLI preparation.

Training and validation targets use canonical COCO rasterization through
`pycocotools`: fractional polygon coordinates, multipart polygons and COCO RLE
are preserved. `pycocotools` is required; there is no OpenCV/Pillow fallback.
The `pycocotools-coco-v1` rasterizer identifier participates in the cache hash,
so default cache paths automatically rebuild masks separately from old OpenCV
caches. An explicitly supplied old cache path is rejected on metadata mismatch.
Existing caches and model weights are retained; retrain to learn COCO targets.

`filament_cache.py` replaces the notebook's in-memory `all_tiles` payload with a
single SQLite file. The database is both a manifest and a data store: each stable
`sample_id` maps to raw uint8 image bytes, COCO RLE mask counts, and source metadata.
Images have no compression or decompression step. The codec signature selects a
new cache path automatically; existing compressed caches are retained and must
be rebuilt before use with the current dataset reader.

Build (or resume) the default 256-pixel cache:

```powershell
python build_cache.py
```

The filename is derived from the annotation content and preprocessing settings.
The builder commits one source annotation record at a time. Rerunning it skips a
complete record when its JPEG size and modification time still match; incomplete
or changed records are rebuilt atomically.

`Pipeline.ipynb` builds the 256-pixel cache automatically and trains only on tiles
with a positive annotation mask. Tile size is part of the cache signature, so
older 512-pixel caches are kept separate and are never reused as 256-pixel tiles.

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

