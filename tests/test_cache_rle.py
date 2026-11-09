"""Exercise real cache writing and dataset loading across the RLE codec change."""
import json
import sqlite3

import numpy as np
import pytest
from PIL import Image
from pycocotools import mask as mu

from pipeline import cache
from pipeline import components, train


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


def test_negative_sampling_requires_disk_and_all_original_drawings(tmp_path, monkeypatch):
    image = np.zeros((20, 40), dtype=np.uint8)
    Image.fromarray(image).save(tmp_path / 'image.png')
    disk = np.zeros_like(image, dtype=bool)
    disk[:10, :30] = True
    disk[:8, 30:] = True  # exactly 80%
    disk[10:18, :10] = True
    disk[10, 0] = False  # 79%

    def detect_disk(gray, *, fallback_full_image):
        assert not fallback_full_image
        np.testing.assert_array_equal(gray, image)
        return disk

    monkeypatch.setattr(components, 'largest_solar_disk', detect_disk)
    drawings = [dict(id=i, file_name='image.png', height=20, width=40) for i in (1, 2)]
    removed = dict(image_id=1, segmentation=[[1, 1, 4, 1, 4, 4, 1, 4]])
    other_drawing = dict(image_id=2, segmentation=[[11, 1, 14, 1, 14, 4, 11, 4]])
    positive = dict(image_id=1, segmentation=[[21, 1, 24, 1, 24, 4, 21, 4]])
    original = dict(images=drawings, annotations=[removed, other_drawing, positive])
    prepared = tmp_path / 'prepared.json'
    prepared.write_text(json.dumps(dict(images=drawings, annotations=[positive, other_drawing])))
    path = cache.default_cache_path(tmp_path, prepared, tile_size=10)
    cache.build_cache(prepared, tmp_path, path, tile_size=10, source_image_ids=[1])
    with sqlite3.connect(path) as db:
        ids = {(y, x): sample_id for sample_id, y, x in db.execute('SELECT sample_id,y,x FROM samples')}

    assert cache.eligible_negative_tile_ids(path, [1], original, tmp_path) == [ids[0, 30]]
    chosen = train.tile_sample_ids(path, [1], 1, np.random.default_rng(42), coco=original, images_dir=tmp_path)
    assert set(chosen) == {ids[0, 20], ids[0, 30]}
    assert train.tile_sample_ids(path, [1], 0, np.random.default_rng(42)) == [ids[0, 20]]


@pytest.mark.parametrize('intensity', [0, 100])
def test_strict_disk_detection_skips_uniform_frames(intensity):
    frame = np.full((32, 32), intensity, dtype=np.uint8)
    assert not components.largest_solar_disk(frame, fallback_full_image=False).any()
