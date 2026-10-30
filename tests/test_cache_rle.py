"""Exercise real cache writing and dataset loading across the RLE codec change."""
import json
import sqlite3

import numpy as np
import pytest
from PIL import Image
from pycocotools import mask as mu

from pipeline import cache


@pytest.mark.parametrize('legacy_codec', ['zlib-uint8-v1', 'zlib-image-coco-rle-mask-v1'])
def test_rle_cache_roundtrip_resume_and_legacy_rejection(tmp_path, legacy_codec):
    image = np.arange(16 * 24, dtype=np.uint8).reshape(16, 24)
    Image.fromarray(image).save(tmp_path / 'image.png')
    expected = np.zeros_like(image)
    expected[1:4, 2:7] = 1  # asymmetric: catches RLE orientation errors
    expected[8:16, 0:8] = 1  # full tile, with empty tiles elsewhere
    rle = mu.encode(np.asfortranarray(expected))
    rle['counts'] = rle['counts'].decode('ascii')
    annotations = tmp_path / 'annotations.json'
    annotations.write_text(json.dumps(dict(
        images=[dict(id=1, file_name='image.png', height=16, width=24)],
        annotations=[dict(image_id=1, segmentation=rle)],
    )))
    path = cache.default_cache_path(tmp_path, annotations, tile_size=8)
    assert cache.build_cache(annotations, tmp_path, path, tile_size=8)['built_samples'] == 6
    resumed = cache.build_cache(annotations, tmp_path, path, tile_size=8)
    assert resumed['skipped_sources'] == 1 and resumed['built_samples'] == 0
    with sqlite3.connect(path) as db:
        rows = db.execute('SELECT sample_id,y,x,image_blob,mask_blob FROM samples ORDER BY y,x').fetchall()
        config = json.loads(db.execute("SELECT value FROM metadata WHERE key='config'").fetchone()[0])
    assert config['codec'] == cache.CODEC
    dataset = cache.CachedFilamentTileDataset(path, [row[0] for row in rows], return_metadata=True)
    try:
        for i, (_, y, x, image_blob, mask_blob) in enumerate(rows):
            tile = expected[y:y+8, x:x+8]
            # Check direct RLE bytes, with no zlib wrapper or JSON overhead.
            assert mask_blob == mu.encode(np.asfortranarray(tile))['counts']
            assert image_blob == image[y:y+8, x:x+8].tobytes()
            actual_image, actual_mask, metadata = dataset[i]
            np.testing.assert_array_equal(actual_mask[0].numpy(), tile)
            np.testing.assert_allclose(actual_image[0].numpy(), image[y:y+8, x:x+8] / 255, atol=1e-7)
            assert metadata['positive_pixels'] == int(tile.sum())
    finally:
        dataset.close()

    # An explicit legacy path must neither be reused for builds nor misdecoded.
    config['codec'] = legacy_codec
    legacy_signature = cache.config_hash(config)
    with sqlite3.connect(path) as db:
        db.execute("UPDATE metadata SET value=? WHERE key='config'", (json.dumps(config),))
        db.execute("UPDATE metadata SET value=? WHERE key='config_hash'", (legacy_signature,))
    assert path.name != f'filament_tiles_{legacy_signature[:16]}.sqlite3'
    with pytest.raises(ValueError, match='preprocessing metadata does not match'):
        cache.build_cache(annotations, tmp_path, path, tile_size=8)
    legacy = cache.CachedFilamentTileDataset(path, [rows[0][0]])
    try:
        with pytest.raises(ValueError, match='Rebuild'):
            legacy[0]
        assert legacy._connection is None
    finally:
        legacy.close()
