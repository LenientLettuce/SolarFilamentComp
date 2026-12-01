"""Separate cache for shared segmentation targets on multi-drawing fitting images."""
from contextlib import closing
from pathlib import Path
import sqlite3
import zlib

import cv2
import numpy as np
import torch

from pipeline.cache import CachedFilamentTileDataset, _rasterize_mask, _sample_rows
from pipeline.data import annotations_by_drawing, drawings_by_file, load_coco


LEGACY_DISPUTED_BCE_TARGETS = "disputed_bce_v1"
DISPUTED_BCE_TARGETS = "shared_segmentation_v2"


def shared_bce_target(first, second):
    """Return a native-resolution target in integer hundredths."""
    if first.shape != second.shape:
        raise ValueError("Drawings of a source image must have the same shape.")
    target = np.zeros(first.shape, dtype=np.uint8)
    target[(first != 0) & (second != 0)] = 100
    for own, other in ((first, second), (second, first)):
        disputed = (own != 0) & (other == 0)
        target[disputed] = 26
        if disputed.any() and other.any():
            distance = cv2.distanceTransform(1 - other, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
            target[disputed & (distance <= 3)] = 47
    return target


def shared_segmentation_target(masks):
    """Use the same confidence map for every drawing of a source frame."""
    if len(masks) == 2:
        return shared_bce_target(*masks)
    votes = np.count_nonzero(masks, axis=0)
    return np.rint(100 * votes / len(masks)).astype(np.uint8)


def bce_cache_path(hard_cache_path, mode=DISPUTED_BCE_TARGETS):
    # The hard-cache identity covers prepared annotations, fitting drawing IDs,
    # rasterization, tile size and dense crop geometry.
    path = Path(hard_cache_path)
    return path.with_name(f"{path.stem}.{mode}.sqlite3")


def build_bce_cache(hard_cache_path, prepared_annotations, fitting_files, mode=DISPUTED_BCE_TARGETS,
                    *, output_path=None):
    """Build targets once per hard-cache identity, committing the sidecar atomically."""
    path = Path(output_path) if output_path is not None else bce_cache_path(hard_cache_path, mode)
    with closing(sqlite3.connect(path, timeout=600)) as connection, connection:
        connection.execute("BEGIN IMMEDIATE")
        if connection.execute("PRAGMA user_version").fetchone()[0] == 1:
            return path

        coco = load_coco(prepared_annotations)
        by_file = drawings_by_file(coco)
        annotations = annotations_by_drawing(coco)
        records = {str(record["id"]): record for record in coco["images"]}
        connection.execute("CREATE TABLE targets (sample_id TEXT PRIMARY KEY, target BLOB NOT NULL)")
        for filename in fitting_files:
            drawing_ids = by_file[filename]
            if len(drawing_ids) < 2 or (mode == LEGACY_DISPUTED_BCE_TARGETS and len(drawing_ids) != 2):
                continue
            selection = "AND has_filament = 1" if mode == LEGACY_DISPUTED_BCE_TARGETS else ""
            rows = list(_sample_rows(
                hard_cache_path, drawing_ids, "sample_id, y, x, height, width", selection
            ))
            if not rows:
                continue
            masks = [_rasterize_mask(records[d]["width"], records[d]["height"], annotations.get(d, ()))
                     for d in drawing_ids]
            target = shared_segmentation_target(masks)
            connection.executemany("INSERT INTO targets VALUES (?, ?)", (
                (tile_id, zlib.compress(target[y:y + h, x:x + w].tobytes(), level=1))
                for tile_id, y, x, h, w in rows if target[y:y + h, x:x + w].any()
            ))
        connection.execute("PRAGMA user_version = 1")
    return path


def load_bce_targets(path):
    """Load compact target blobs for reuse across epochs and DataLoader workers."""
    uri = f"{Path(path).resolve().as_uri()}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        return dict(connection.execute("SELECT sample_id, target FROM targets"))


class DisputedBCETileDataset(CachedFilamentTileDataset):
    def __init__(self, cache_path, sample_ids, bce_targets, transform=None):
        super().__init__(cache_path, sample_ids)
        self.bce_targets = bce_targets
        self.paired_transform = transform

    def __getitem__(self, index):
        image, hard = super().__getitem__(index)
        blob = self.bce_targets.get(self.sample_ids[index])
        bce = hard
        if blob is not None:
            hundredths = np.frombuffer(zlib.decompress(blob), dtype=np.uint8).reshape(hard.shape)
            bce = torch.from_numpy(hundredths.copy()).float().div_(100)
        if self.paired_transform is not None:
            return self.paired_transform(image, hard, bce)
        return image, hard, bce
