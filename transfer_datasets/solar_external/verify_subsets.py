"""Select and verify date-separated external H-alpha image/mask pairs."""

import argparse
import csv
import hashlib
import io
import json
import re
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import numpy as np
import cv2
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BUFFER_DAYS = 90
AHAS_MD5 = "498e00c9837cd01d9b3763b86e98d9d0"


@dataclass(frozen=True)
class Pair:
    day: date
    image: str
    mask: str


def day_from_digits(digits):
    return datetime.strptime(digits, "%Y%m%d").date()


def nearest(day, dates):
    return min((abs((day - candidate).days) for candidate in dates), default=None)


def read_references():
    kaggle = ROOT / "MAGFiLO_1.0_Kaggle_2026"
    originals = {
        f"kaggle_{split}": sorted((kaggle / split / f"{split}_images").glob("*.jpeg"))
        for split in ("train", "test")
    }
    swefil = HERE.parent / "swefil"
    with (swefil / "swefil_train_gap90_allowlist.csv").open(newline="", encoding="utf-8") as handle:
        allowlist = list(csv.DictReader(handle))
    originals["swefil"] = [swefil / "download/images" / f"{row['swefil_observation']}.jpg"
                           for row in allowlist]
    assert {key: len(paths) for key, paths in originals.items()} == {
        "kaggle_train": 707, "kaggle_test": 180, "swefil": 36}
    dataverse = json.loads((ROOT / "cache/magfilo_2024_v1.0.json").read_bytes())
    test_names = {path.name for path in originals["kaggle_test"]}
    test_ids = {row["id"] for row in dataverse["images"] if row["file_name"] in test_names}
    assert {row["file_name"] for row in dataverse["images"] if row["id"] in test_ids} == test_names
    test_masks = sum(row["image_id"] in test_ids for row in dataverse["annotations"])
    assert test_masks == 2045
    assert all(path.is_file() for paths in originals.values() for path in paths)
    dates = {name: {day_from_digits(path.stem[:8]) for path in paths}
             for name, paths in originals.items()}
    return originals, dates, test_masks, sum(int(row["filament_masks"]) for row in allowlist)


def ahas_pairs(archive):
    names = set(archive.namelist())
    result = []
    for name in sorted(names):
        match = re.fullmatch(r"AHAS/train/images/(RSM(\d{8})T[^/]+\.png)", name)
        if match:
            mask = f"AHAS/train/masks/{match[1]}"
            if mask not in names:
                raise ValueError(f"Missing AHAS mask for {name}")
            result.append(Pair(day_from_digits(match[2]), name, mask))
    dated_masks = {n for n in names if n.startswith("AHAS/train/masks/RSM") and n.endswith(".png")}
    assert {pair.mask for pair in result} == dated_masks
    assert len(result) == len({pair.day for pair in result}) == 695
    return result


def eligible(pairs, dates):
    return [pair for pair in pairs if all(nearest(pair.day, days) > BUFFER_DAYS for days in dates.values())]


def pixels(raw):
    with Image.open(io.BytesIO(raw)) as image:
        return np.asarray(image.convert("L"))


def mask_pixels(raw, name):
    if name.endswith(".npy"):
        mask = np.load(io.BytesIO(raw), allow_pickle=False)
        if mask.ndim != 2 or not np.all((mask == 0) | (mask == 1) | (mask == 255)):
            raise ValueError(f"Expected a 2D binary filament mask: {name}")
    else:
        mask = pixels(raw)
        if not np.all((mask == 0) | (mask == 255)):
            raise ValueError(f"Expected a binary filament mask: {name}")
    return mask


def pixel_hash(array):
    digest = hashlib.sha256(str(array.shape).encode("ascii"))
    digest.update(array.tobytes())
    return digest.hexdigest()


def ref_hash(item):
    name, path = item
    return name, pixel_hash(pixels(path.read_bytes()))


def read_solar_index(path):
    if path is None:
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return [Pair(date.fromisoformat(row["date"]), row["image"], row["mask"])
                for row in csv.DictReader(handle)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ahas", type=Path, default=ROOT / "cache/solar_external/ahas_zenodo_21582245.zip")
    parser.add_argument("--solar-index", type=Path)
    parser.add_argument("--solar-root", type=Path)
    args = parser.parse_args()
    originals, reference_dates, test_masks, swefil_masks = read_references()
    solar_pairs = eligible(read_solar_index(args.solar_index), reference_dates)
    if args.solar_index and not args.solar_root:
        parser.error("--solar-index requires --solar-root")
    all_kaggle_dates = reference_dates["kaggle_train"] | reference_dates["kaggle_test"]
    assert all(not min(all_kaggle_dates) <= row.day <= max(all_kaggle_dates) for row in solar_pairs)
    assert len({row.day for row in solar_pairs}) == len(solar_pairs)
    with args.ahas.open("rb") as handle:
        archive_md5 = hashlib.file_digest(handle, "md5").hexdigest()
    if archive_md5 != AHAS_MD5:
        raise ValueError(f"AHAS archive checksum mismatch: {archive_md5}")

    with zipfile.ZipFile(args.ahas) as archive:
        ahas_eligible = eligible(ahas_pairs(archive), reference_dates)
        # Keep manual Solar Situation masks first, then retain all AHAS dates that clear their buffer.
        solar_days = {pair.day for pair in solar_pairs}
        ahas = [pair for pair in ahas_eligible if not solar_days or nearest(pair.day, solar_days) > BUFFER_DAYS]
        chosen = {"ahas": ahas, "solar_situation": solar_pairs}
        external_dates = {source: {pair.day for pair in pairs} for source, pairs in chosen.items()}
        rows = []
        summary = {
            "strict_minimum_gap_days": BUFFER_DAYS,
            "date_resolution": "UTC calendar day",
            "reference_observations": {name: len(paths) for name, paths in originals.items()},
            "kaggle_test_dataverse_masks": test_masks,
            "kaggle_train_plus_filtered_swefil_instance_masks": 8199 + swefil_masks,
            "ahas_archive_md5": archive_md5,
            "solar_situation_fetched": args.solar_index is not None,
            "ahas_pairs_before_solar_situation_buffer": len(ahas_eligible),
            "subsets": {},
        }
        with ThreadPoolExecutor(max_workers=8) as pool:
            references = defaultdict(set)
            for name, digest in pool.map(ref_hash, ((name, path) for name, paths in originals.items()
                                                     for path in paths)):
                references[name].add(digest)
        image_hashes = defaultdict(set)
        for source, pairs in chosen.items():
            other = "solar_situation" if source == "ahas" else "ahas"
            comparison_dates = reference_dates | {other: external_dates[other]}
            loader = archive.read if source == "ahas" else lambda name: (args.solar_root / name).read_bytes()
            for pair in pairs:
                raw_image, raw_mask = loader(pair.image), loader(pair.mask)
                image, mask = pixels(raw_image), mask_pixels(raw_mask, pair.mask)
                original_shape = image.shape
                original_digest = pixel_hash(image)
                if source == "ahas" and image.shape == (2313, 2304) and mask.shape == (2048, 2048):
                    # The authors' inference code resizes the full observation to its output grid.
                    image = cv2.resize(image, (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_LINEAR)
                    success, encoded = cv2.imencode(".png", image)
                    if not success:
                        raise ValueError(f"Could not encode resized AHAS image: {pair.image}")
                    raw_image = encoded.tobytes()
                elif image.shape != mask.shape:
                    raise ValueError(f"Unaligned dimensions for {pair.image}: {image.shape} vs {mask.shape}")
                digest = pixel_hash(image)
                candidates = {digest, original_digest}
                if any(candidates & hashes for hashes in references.values()) or candidates & image_hashes[other]:
                    raise ValueError(f"Cross-dataset pixel-identical image: {pair.image}")
                image_hashes[source].update(candidates)
                image_path = HERE / "data" / source / "images" / Path(pair.image).name
                mask_path = HERE / "data" / source / "masks" / Path(pair.mask).name
                for path, raw in ((image_path, raw_image), (mask_path, raw_mask)):
                    path.parent.mkdir(parents=True, exist_ok=True)
                    if not path.exists() or path.read_bytes() != raw:
                        path.write_bytes(raw)
                rows.append({
                    "source": source, "date": pair.day.isoformat(),
                    "image": image_path.relative_to(HERE).as_posix(),
                    "mask": mask_path.relative_to(HERE).as_posix(),
                    "height": image.shape[0], "width": image.shape[1],
                    "original_height": original_shape[0], "original_width": original_shape[1],
                    "foreground_pixels": int(np.count_nonzero(mask)),
                    "image_pixel_sha256": digest, "original_image_pixel_sha256": original_digest,
                    "mask_file_sha256": hashlib.sha256(raw_mask).hexdigest(),
                    **{f"nearest_{name}_days": nearest(pair.day, days)
                       for name, days in comparison_dates.items() if name in reference_dates},
                    "nearest_other_external_days": nearest(pair.day, external_dates[other]),
                })
            source_rows = [row for row in rows if row["source"] == source]
            summary["subsets"][source] = {
                "pairs": len(pairs),
                "positive_masks": sum(row["foreground_pixels"] > 0 for row in source_rows),
                "resized_images": sum((row["height"], row["width"])
                                      != (row["original_height"], row["original_width"]) for row in source_rows),
                "first_date": min((row["date"] for row in source_rows), default=None),
                "last_date": max((row["date"] for row in source_rows), default=None),
                "minimum_days_to": {name: min((nearest(pair.day, days) for pair in pairs), default=None)
                                    if days else None for name, days in comparison_dates.items()},
            }
    for subset in summary["subsets"].values():
        assert all(gap is None or gap > BUFFER_DAYS for gap in subset["minimum_days_to"].values())
    summary["total_external_image_level_masks"] = len(rows)
    summary["total_external_positive_masks"] = sum(row["foreground_pixels"] > 0 for row in rows)
    if rows:
        with (HERE / "pairs.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    (HERE / "verification.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
