"""Command-line entry point for building the persistent filament tile cache."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from filament_cache import DEFAULT_TILE_SIZE, build_cache, default_cache_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("MAGFiLO_1.0_Kaggle_2026"))
    parser.add_argument("--cache-dir", type=Path, default=Path("cache"))
    parser.add_argument("--cache-path", type=Path)
    parser.add_argument("--tile-size", type=int, default=DEFAULT_TILE_SIZE)
    parser.add_argument("--compression-level", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_dir = args.dataset_root / "train"
    annotation_path = train_dir / "MAGFiLO_1.0_Annotations_kaggle2026_train.json"
    images_dir = train_dir / "train_images"
    cache_path = args.cache_path or default_cache_path(
        args.cache_dir, annotation_path, args.tile_size
    )
    summary = build_cache(
        annotation_path,
        images_dir,
        cache_path,
        tile_size=args.tile_size,
        compression_level=args.compression_level,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
