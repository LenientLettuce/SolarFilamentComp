"""Persistent, lazy tile cache for the MAGFiLO training data.

The SQLite database is both the manifest (sample_id -> row) and the payload store.
Only one source image/drawing is decoded while building (including its instance
masks for dense crop planning). Images store raw uint8 bytes; masks store COCO RLE counts
directly, without an additional compression layer, and decode per Dataset read.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
import torch
from PIL import Image
from pycocotools import mask as mask_utils
from torch.utils.data import Dataset
from pipeline.crops import CROP_POLICY, DenseCropPlanner
from pipeline.data import annotations_by_drawing, drawings_by_file, load_gray

try:
    import cv2

    cv2.setNumThreads(0)
except ImportError:
    cv2 = None


CACHE_SCHEMA_VERSION = 1
DEFAULT_TILE_SIZE = 256
CODEC = "raw-uint8-image-coco-rle-mask-v1"
RASTERIZER = "pycocotools-coco-v1"
NEGATIVE_TILE_POLICY = {"min_disk_fraction": 0.8, "annotations": "all_original_drawings"}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def preprocessing_config(annotation_path: str | Path, tile_size: int = DEFAULT_TILE_SIZE,
                         *, dense_image_ids: Iterable[str] = ()) -> dict:
    """Return all metadata that changes the bytes stored in the cache."""
    annotation_path = Path(annotation_path)
    config = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "annotation_sha256": _sha256_file(annotation_path),
        "tile_size": int(tile_size),
        "image_mode": "L",
        "image_dtype": "uint8",
        "mask_dtype": "uint8",
        "edge_policy": "drop_incomplete",
        "rasterizer": RASTERIZER,
        "codec": CODEC,
    }
    dense_ids = sorted(set(map(str, dense_image_ids)))
    if dense_ids:
        config['training_crops'] = {**CROP_POLICY, 'source_image_ids': dense_ids}
    return config


def config_hash(config: dict) -> str:
    encoded = json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def default_cache_path(
    cache_dir: str | Path, annotation_path: str | Path, tile_size: int = DEFAULT_TILE_SIZE,
    *, dense_image_ids: Iterable[str] = (),
) -> Path:
    """Choose a deterministic cache filename for this annotation/configuration."""
    signature = config_hash(preprocessing_config(annotation_path, tile_size, dense_image_ids=dense_image_ids))[:16]
    return Path(cache_dir) / f"filament_tiles_{signature}.sqlite3"


def _sample_id(source_image_id: str, source_file: str, row: int, col: int, tile_size: int) -> str:
    identity = json.dumps(
        [str(source_image_id), source_file, int(row), int(col), int(tile_size)],
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(identity).hexdigest()[:32]


def _source_key(source_image_id: str, source_file: str) -> str:
    identity = f"{source_image_id}\0{source_file}".encode("utf-8")
    return hashlib.sha256(identity).hexdigest()[:32]


def _connect_for_build(cache_path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(cache_path, timeout=60)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=NORMAL")
    connection.execute("PRAGMA foreign_keys=ON")
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS sources (
            source_key TEXT PRIMARY KEY,
            source_image_id TEXT NOT NULL,
            source_file TEXT NOT NULL,
            width INTEGER NOT NULL,
            height INTEGER NOT NULL,
            source_size INTEGER NOT NULL,
            source_mtime_ns INTEGER NOT NULL,
            expected_tiles INTEGER NOT NULL,
            complete INTEGER NOT NULL CHECK (complete IN (0, 1))
        );
        CREATE TABLE IF NOT EXISTS samples (
            sample_id TEXT PRIMARY KEY,
            source_key TEXT NOT NULL REFERENCES sources(source_key) ON DELETE CASCADE,
            source_image_id TEXT NOT NULL,
            source_file TEXT NOT NULL,
            tile_row INTEGER NOT NULL,
            tile_col INTEGER NOT NULL,
            y INTEGER NOT NULL,
            x INTEGER NOT NULL,
            height INTEGER NOT NULL,
            width INTEGER NOT NULL,
            has_filament INTEGER NOT NULL,
            positive_pixels INTEGER NOT NULL,
            image_blob BLOB NOT NULL,
            mask_blob BLOB NOT NULL
        );
        CREATE INDEX IF NOT EXISTS samples_source_image_idx
            ON samples(source_image_id, tile_row, tile_col);
        CREATE INDEX IF NOT EXISTS samples_positive_idx
            ON samples(has_filament);
        """
    )
    return connection


def rasterize_segmentation(segmentation, height: int, width: int) -> np.ndarray:
    """Canonical COCO polygon/RLE mask; preserve fractional coordinates and holes."""
    if isinstance(segmentation, list):
        if not segmentation:
            return np.zeros((height, width), dtype=np.uint8)
        rle = mask_utils.merge(mask_utils.frPyObjects(segmentation, height, width))
    elif isinstance(segmentation["counts"], list):
        rle = mask_utils.frPyObjects(segmentation, height, width)
    else:
        rle = dict(segmentation)
        if isinstance(rle["counts"], str):
            rle["counts"] = rle["counts"].encode("ascii")
    mask = mask_utils.decode(rle)
    if mask.shape != (height, width):
        raise ValueError("COCO segmentation dimensions disagree with the image")
    return mask.astype(np.uint8)


def _rasterize_mask(width: int, height: int, annotations: Sequence[dict]) -> np.ndarray:
    """Union instances within one drawing, using the same rasterizer as scoring."""
    mask = np.zeros((height, width), dtype=np.uint8)
    for annotation in annotations:
        mask |= rasterize_segmentation(annotation.get("segmentation", []), height, width)
    return mask


def _is_complete_source(
    connection: sqlite3.Connection,
    source_key: str,
    source_size: int,
    source_mtime_ns: int,
    expected_tiles: int,
) -> bool:
    row = connection.execute(
        """
        SELECT s.source_size, s.source_mtime_ns, s.expected_tiles, s.complete,
               COUNT(t.sample_id)
        FROM sources AS s
        LEFT JOIN samples AS t ON t.source_key = s.source_key
        WHERE s.source_key = ?
        GROUP BY s.source_key
        """,
        (source_key,),
    ).fetchone()
    return bool(
        row
        and row[0] == source_size
        and row[1] == source_mtime_ns
        and row[2] == expected_tiles
        and row[3] == 1
        and row[4] == expected_tiles
    )


def build_cache(
    annotation_path: str | Path,
    images_dir: str | Path,
    cache_path: str | Path,
    tile_size: int = DEFAULT_TILE_SIZE,
    source_image_ids: Iterable[str] | None = None,
    *,
    dense_image_ids: Iterable[str] = (),
) -> dict:
    """Sequentially build or resume a persistent tile cache.

    Each source record is committed atomically. Existing complete records whose
    source file size and modification time still match are skipped.
    ``source_image_ids`` restricts decoding/building to the selected drawings.
    Subsets share the same cache; later larger runs can fill in missing sources.
    ``dense_image_ids`` adds annotation-guided crops only to those drawings.
    Pass policy-adjusted annotations so crop planning uses the final targets.
    """
    annotation_path = Path(annotation_path).resolve()
    images_dir = Path(images_dir).resolve()
    cache_path = Path(cache_path).resolve()
    if tile_size <= 0:
        raise ValueError("tile_size must be positive")

    dense_image_ids = set(map(str, dense_image_ids))
    config = preprocessing_config(annotation_path, tile_size, dense_image_ids=dense_image_ids)
    signature = config_hash(config)
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    with annotation_path.open("r", encoding="utf-8") as handle:
        coco = json.load(handle)
    annotations_by_image: dict[str, list[dict]] = defaultdict(list)
    for annotation in coco.get("annotations", []):
        annotations_by_image[str(annotation["image_id"])].append(annotation)

    connection = _connect_for_build(cache_path)
    existing_signature = connection.execute(
        "SELECT value FROM metadata WHERE key = 'config_hash'"
    ).fetchone()
    if existing_signature and existing_signature[0] != signature:
        connection.close()
        raise ValueError(
            "Cache preprocessing metadata does not match. Use default_cache_path() "
            "or choose a different cache_path for the new configuration."
        )
    connection.executemany(
        "INSERT OR REPLACE INTO metadata(key, value) VALUES (?, ?)",
        [
            ("config_hash", signature),
            ("config", json.dumps(config, sort_keys=True)),
            ("annotation_path", str(annotation_path)),
            ("images_dir", str(images_dir)),
        ],
    )
    connection.commit()

    built_sources = 0
    skipped_sources = 0
    built_samples = 0
    current_file: Path | None = None
    current_image: np.ndarray | None = None

    try:
        image_records = sorted(coco.get("images", []), key=lambda item: (item["file_name"], str(item["id"])))
        if source_image_ids is not None:
            requested = {str(image_id) for image_id in source_image_ids}
            image_records = [item for item in image_records if str(item["id"]) in requested]
        for image_info in image_records:
            source_image_id = str(image_info["id"])
            source_file = str(image_info["file_name"])
            image_path = images_dir / source_file
            stat = image_path.stat()
            width = int(image_info["width"])
            height = int(image_info["height"])
            rows, cols = height // tile_size, width // tile_size
            expected_tiles = rows * cols
            source_key = _source_key(source_image_id, source_file)

            # Dense counts vary by drawing. The content-addressed configuration
            # fixes annotation geometry, policy and training scope for this cache.
            if source_image_id in dense_image_ids:
                previous = connection.execute('SELECT expected_tiles FROM sources WHERE source_key = ?',
                                              (source_key,)).fetchone()
                if previous:
                    expected_tiles = previous[0]

            if _is_complete_source(
                connection, source_key, stat.st_size, stat.st_mtime_ns, expected_tiles
            ):
                skipped_sources += 1
                continue

            if current_file != image_path:
                with Image.open(image_path) as image:
                    current_image = np.asarray(image.convert("L"), dtype=np.uint8)
                current_file = image_path
            assert current_image is not None
            if current_image.shape != (height, width):
                raise ValueError(
                    f"Image dimensions differ from annotations for {image_path}: "
                    f"actual={current_image.shape[::-1]}, annotated={(width, height)}"
                )
            mask = _rasterize_mask(width, height, annotations_by_image[source_image_id])
            coords = [(y, x) for y in range(0, rows * tile_size, tile_size)
                      for x in range(0, cols * tile_size, tile_size)]
            if source_image_id in dense_image_ids:
                instances = []
                for annotation in annotations_by_image[source_image_id]:
                    instance = rasterize_segmentation(annotation.get('segmentation', []), height, width)
                    ys, xs = np.nonzero(instance)
                    if len(ys):
                        instances.append(dict(mask=instance, area=int(instance.sum()),
                            box=(int(ys.min()), int(xs.min()), int(ys.max()+1), int(xs.max()+1))))
                selected, _ = DenseCropPlanner(tile=tile_size).training_coords(instances, mask)
                # Keep empty grid tiles available for the existing neg_ratio opt-in.
                coords = sorted(set(coords) | set(selected))
                del instances
            expected_tiles = len(coords)

            with connection:
                connection.execute("DELETE FROM sources WHERE source_key = ?", (source_key,))
                connection.execute(
                    """
                    INSERT INTO sources(
                        source_key, source_image_id, source_file, width, height,
                        source_size, source_mtime_ns, expected_tiles, complete
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0)
                    """,
                    (
                        source_key,
                        source_image_id,
                        source_file,
                        width,
                        height,
                        stat.st_size,
                        stat.st_mtime_ns,
                        expected_tiles,
                    ),
                )
                rows_to_insert = []
                for y, x in coords:
                    row, col = y // tile_size, x // tile_size
                    image_tile = np.ascontiguousarray(
                        current_image[y : y + tile_size, x : x + tile_size]
                    )
                    mask_tile = np.ascontiguousarray(mask[y : y + tile_size, x : x + tile_size])
                    positive_pixels = int(mask_tile.sum())
                    rows_to_insert.append(
                        (
                            _sample_id(source_image_id, source_file, y, x, tile_size)
                            if source_image_id in dense_image_ids else
                            _sample_id(source_image_id, source_file, row, col, tile_size),
                            source_key,
                            source_image_id,
                            source_file,
                            row,
                            col,
                            y,
                            x,
                            tile_size,
                            tile_size,
                            int(positive_pixels > 0),
                            positive_pixels,
                            sqlite3.Binary(image_tile.tobytes()),
                            sqlite3.Binary(mask_utils.encode(np.asfortranarray(mask_tile))["counts"]),
                        )
                    )
                connection.executemany(
                    """
                    INSERT INTO samples(
                        sample_id, source_key, source_image_id, source_file,
                        tile_row, tile_col, y, x, height, width, has_filament,
                        positive_pixels, image_blob, mask_blob
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows_to_insert,
                )
                connection.execute(
                    "UPDATE sources SET complete = 1 WHERE source_key = ?", (source_key,)
                )
            built_sources += 1
            built_samples += expected_tiles
    finally:
        connection.close()

    return {
        "cache_path": str(cache_path),
        "config_hash": signature,
        "built_sources": built_sources,
        "skipped_sources": skipped_sources,
        "built_samples": built_samples,
    }


def sample_ids_for_source_images(
    cache_path: str | Path,
    source_image_ids: Iterable[str],
    only_positive: bool = False,
) -> list[str]:
    """Select tile IDs for an external train/validation list of image IDs."""
    filter_clause = 'AND has_filament = 1' if only_positive else ''
    return [row[0] for row in _sample_rows(cache_path, source_image_ids, 'sample_id', filter_clause)]


def eligible_negative_tile_ids(cache_path, source_image_ids, coco, images_dir) -> list[str]:
    """Find empty cached crops with enough disk and no original annotation in any drawing."""
    from pipeline.components import largest_solar_disk

    candidates = defaultdict(list)
    for sample_id, name, y, x, height, width in _sample_rows(
        cache_path, source_image_ids, 'sample_id, source_file, y, x, height, width', 'AND has_filament = 0'
    ):
        candidates[name].append((sample_id, np.s_[y:y+height, x:x+width]))
    by_file = drawings_by_file(coco)
    by_drawing = annotations_by_drawing(coco)
    result = []
    for name, tiles in candidates.items():
        image = load_gray(Path(images_dir) / name)
        disk = largest_solar_disk(image, fallback_full_image=False)
        if not disk.any():
            continue
        height, width = image.shape
        originals = [annotation for drawing_id in by_file[name] for annotation in by_drawing[drawing_id]]
        annotated = _rasterize_mask(width, height, originals)
        for sample_id, crop in tiles:
            disk_crop = disk[crop]
            if (np.count_nonzero(disk_crop) >= NEGATIVE_TILE_POLICY['min_disk_fraction'] * disk_crop.size
                    and not annotated[crop].any()):
                result.append(sample_id)
    return result


def _sample_rows(cache_path, source_image_ids, columns, filter_clause):
    requested = [str(item) for item in source_image_ids]
    if not requested:
        return
    connection = sqlite3.connect(f"file:{Path(cache_path).resolve().as_posix()}?mode=ro", uri=True)
    try:
        # Stay below SQLite's commonly configured 999-variable limit.
        for start in range(0, len(requested), 900):
            group = requested[start : start + 900]
            placeholders = ",".join("?" for _ in group)
            rows = connection.execute(
                f"""
                SELECT {columns} FROM samples
                WHERE source_image_id IN ({placeholders}) {filter_clause}
                ORDER BY source_image_id, tile_row, tile_col
                """,
                group,
            )
            yield from rows
    finally:
        connection.close()


class CachedFilamentTileDataset(Dataset):
    """PyTorch Dataset that lazily reads one cached image/mask tile per item."""

    def __init__(
        self,
        cache_path: str | Path,
        sample_ids: Sequence[str],
        transform: Callable | None = None,
        return_metadata: bool = False,
    ) -> None:
        self.cache_path = str(Path(cache_path).resolve())
        self.sample_ids = list(sample_ids)
        self.transform = transform
        self.return_metadata = return_metadata
        self._connection: sqlite3.Connection | None = None
        self._connection_pid: int | None = None

    def __len__(self) -> int:
        return len(self.sample_ids)

    def _get_connection(self) -> sqlite3.Connection:
        pid = os.getpid()
        if self._connection is None or self._connection_pid != pid:
            if self._connection is not None:
                self._connection.close()
            uri = f"file:{Path(self.cache_path).as_posix()}?mode=ro"
            self._connection = sqlite3.connect(uri, uri=True, timeout=60)
            self._connection.execute("PRAGMA query_only=ON")
            config_row = self._connection.execute(
                "SELECT value FROM metadata WHERE key = 'config'"
            ).fetchone()
            if not config_row or json.loads(config_row[0]).get("codec") != CODEC:
                self.close()
                raise ValueError(
                    "Unsupported cache codec. Rebuild with default_cache_path() "
                    "to create a cache with raw uint8 images and COCO RLE masks."
                )
            self._connection_pid = pid
        return self._connection

    def __getitem__(self, index: int):
        sample_id = self.sample_ids[index]
        row = self._get_connection().execute(
            """
            SELECT image_blob, mask_blob, height, width, source_image_id,
                   source_file, tile_row, tile_col, positive_pixels
            FROM samples WHERE sample_id = ?
            """,
            (sample_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"Sample is absent from cache: {sample_id}")
        image_blob, mask_blob, height, width = row[:4]
        image = np.frombuffer(image_blob, dtype=np.uint8).reshape(height, width).copy()
        mask = mask_utils.decode({"size": [height, width], "counts": mask_blob})
        image_tensor = torch.from_numpy(image).float().unsqueeze(0).div_(255.0)
        mask_tensor = torch.from_numpy(mask).float().unsqueeze(0)
        if self.transform is not None:
            image_tensor, mask_tensor = self.transform(image_tensor, mask_tensor)
        if not self.return_metadata:
            return image_tensor, mask_tensor
        metadata = {
            "sample_id": sample_id,
            "source_image_id": row[4],
            "source_file": row[5],
            "row": row[6],
            "col": row[7],
            "positive_pixels": row[8],
        }
        return image_tensor, mask_tensor, metadata

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_connection"] = None
        state["_connection_pid"] = None
        return state

    def close(self) -> None:
        if self._connection is not None:
            self._connection.close()
            self._connection = None
            self._connection_pid = None

    def __del__(self) -> None:
        self.close()
