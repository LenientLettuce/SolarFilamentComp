"""Dataset paths, annotation loading and the file-disjoint train/validation split.

The annotation file has one ``images`` record per annotator drawing, so the same
JPEG can appear under two or three ``image_id`` values. Splitting must therefore
happen by ``file_name``; splitting by ``image_id`` (as ``train_val_split.json``
does) puts the same pixels in both sets.
"""

from __future__ import annotations

import json
import math
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Set FILAMENT_DATA_ROOT to point elsewhere, e.g. /kaggle/input/<dataset> on Kaggle.
DATASET_ROOT = Path(os.environ.get("FILAMENT_DATA_ROOT", PROJECT_ROOT / "MAGFiLO_1.0_Kaggle_2026"))
ANNOTATION_PATH = DATASET_ROOT / "train" / "MAGFiLO_1.0_Annotations_kaggle2026_train.json"
TRAIN_IMAGES = DATASET_ROOT / "train" / "train_images"
TEST_IMAGES = DATASET_ROOT / "test" / "test_images"
OUTPUT_ROOT = Path(os.environ.get("FILAMENT_OUTPUT_ROOT", PROJECT_ROOT))
CACHE_DIR = Path(os.environ.get("FILAMENT_CACHE_DIR", OUTPUT_ROOT / "cache"))
SPLIT_PATH = Path(os.environ.get("FILAMENT_SPLIT_PATH", OUTPUT_ROOT / "splits" / "split_by_file.json"))
IMAGE_SIZE = 2048  # every GONG frame and every submission mask is 2048x2048
TILE_SIZE = 256


def data_fraction(value) -> float:
    """Validate a run's fraction, including argparse input and notebook values."""
    fraction = float(value)
    if not 0 <= fraction <= 1:
        raise ValueError("data fraction must be between 0 and 1 (inclusive)")
    return fraction


def fraction_subset(items, fraction=1.0, seed=42) -> list:
    """Reproducible subset by file; round positive fractions up to whole files.

    A fixed seed gives nested subsets as the fraction increases. Sorting before
    sampling makes selection independent of input order. No split is modified.
    """
    fraction = data_fraction(fraction)
    items = sorted(items)
    count = math.ceil(len(items) * fraction)
    if count == 0:
        return []
    if count == len(items):
        return items
    indices = np.random.default_rng(seed).permutation(len(items))[:count]
    return [items[i] for i in sorted(indices)]


def load_coco(path: str | Path = ANNOTATION_PATH) -> dict:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def drawings_by_file(coco: dict) -> dict[str, list[str]]:
    """file_name -> image_ids of every annotator drawing of that file."""
    result: dict[str, list[str]] = defaultdict(list)
    for item in coco["images"]:
        result[item["file_name"]].append(str(item["id"]))
    return dict(result)


def annotations_by_drawing(coco: dict) -> dict[str, list[dict]]:
    result: dict[str, list[dict]] = defaultdict(list)
    for annotation in coco["annotations"]:
        result[str(annotation["image_id"])].append(annotation)
    return dict(result)


def make_split(coco: dict, val_ratio: float = 0.15, seed: int = 42) -> dict:
    files = sorted(drawings_by_file(coco))
    rng = np.random.default_rng(seed)
    rng.shuffle(files)
    n_val = int(round(len(files) * val_ratio))
    return {
        "train": sorted(files[n_val:]),
        "val": sorted(files[:n_val]),
        "seed": seed,
        "val_ratio": val_ratio,
        "unit": "file_name",
    }


def load_or_make_split(coco: dict, path: str | Path = SPLIT_PATH) -> dict:
    """Load the saved split, creating it on first use so every run shares it."""
    path = Path(path)
    if path.exists():
        split = json.loads(path.read_text())
    else:
        split = make_split(coco)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(split, indent=2))
    assert set(split["train"]).isdisjoint(split["val"]), "split leaks files"
    return split


def image_ids_for_files(coco: dict, files) -> list[str]:
    """All drawing ids (the cache's ``source_image_id``) for the given files."""
    by_file = drawings_by_file(coco)
    return [image_id for name in files for image_id in by_file[name]]


def load_gray(path: str | Path) -> np.ndarray:
    """uint8 grayscale image, decoded exactly as ``filament_cache`` does for training."""
    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.uint8)


def list_images(directory: str | Path) -> list[Path]:
    return sorted(Path(directory).glob("*.jp*g"))


if __name__ == "__main__":
    coco = load_coco()
    split = load_or_make_split(coco)
    print(f"train files: {len(split['train'])}  val files: {len(split['val'])}  -> {SPLIT_PATH}")
