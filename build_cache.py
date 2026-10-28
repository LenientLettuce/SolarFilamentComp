"""Command-line entry point for building the persistent filament tile cache."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from filament_cache import DEFAULT_TILE_SIZE, build_cache, default_cache_path
from pipeline.annotation_policy import prepare_training_annotations
from pipeline.data import load_coco, load_or_make_split, image_ids_for_files


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("MAGFiLO_1.0_Kaggle_2026"))
    parser.add_argument("--cache-dir", type=Path, default=Path("cache"))
    parser.add_argument("--cache-path", type=Path)
    parser.add_argument("--tile-size", type=int, default=DEFAULT_TILE_SIZE)
    parser.add_argument("--compression-level", type=int, default=3,
                        help="zlib compression level for images only; masks store COCO RLE directly")
    parser.add_argument("--annotation-policy", choices=("ratio2", "none"), default="ratio2")
    parser.add_argument("--split-path", type=Path, default=Path("splits/split_by_file.json"),
                        help="training filenames to which the annotation policy applies")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_dir = args.dataset_root / "train"
    annotation_path = train_dir / "MAGFiLO_1.0_Annotations_kaggle2026_train.json"
    images_dir = train_dir / "train_images"
    coco = load_coco(annotation_path)
    split = load_or_make_split(coco, args.split_path)
    training_files = split['train']
    dense_image_ids = image_ids_for_files(coco, training_files)
    annotation_path, policy_summary = prepare_training_annotations(
        annotation_path, training_files, args.cache_dir, args.annotation_policy)
    cache_path = args.cache_path or default_cache_path(
        args.cache_dir, annotation_path, args.tile_size, dense_image_ids=dense_image_ids
    )
    summary = build_cache(
        annotation_path,
        images_dir,
        cache_path,
        tile_size=args.tile_size,
        compression_level=args.compression_level,
        dense_image_ids=dense_image_ids,
    )
    summary['annotation_policy'] = policy_summary
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
