# Persistent tile cache

`filament_cache.py` replaces the notebook's in-memory `all_tiles` payload with a
single SQLite file. The database is both a manifest and a data store: each stable
`sample_id` maps to one compressed image/mask tile and its source metadata.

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
read-only SQLite connection after it starts. The cache contains no train/validation
field, so the same cached tiles can be reused with different split files.
