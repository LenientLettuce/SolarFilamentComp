"""Competition RLE encoding, CSV writing and a pre-upload validator.

Format (Kaggle "Submission File"): header ``filament_id,segmentation_rle``, one row
per predicted filament, id ``<image stem>_<n>``, value = pycocotools RLE *counts*
only (size is always 2048x2048), no quotation marks.

pycocotools reads arrays column-major; a C-ordered mask encodes without error but
decodes transposed, so ``mask_to_counts`` always passes ``np.asfortranarray``.

    python -m pipeline.submission submission.csv   # validate a file
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Iterable

import numpy as np
from pycocotools import mask as mask_utils

from pipeline.data import IMAGE_SIZE, TEST_IMAGES, list_images

HEADER = "filament_id,segmentation_rle"
_FORBIDDEN = set(",\"'\r\n")


def mask_to_counts(mask: np.ndarray) -> str:
    rle = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    return rle["counts"].decode("ascii")


def counts_to_rle(counts: str, size: int = IMAGE_SIZE) -> dict:
    return {"size": [size, size], "counts": counts.encode("ascii")}


def counts_to_mask(counts: str, size: int = IMAGE_SIZE) -> np.ndarray:
    return mask_utils.decode(counts_to_rle(counts, size)).astype(bool)


def disjoint_rles(rles: list[dict], priority: Iterable[int]) -> list[dict]:
    """Assign shared pixels in priority order, returning nonempty RLEs in input order."""
    if not rles:
        return []
    claimed = np.zeros(rles[0]["size"], dtype=bool, order="F")
    kept = {}
    for index in priority:
        rle = rles[index]
        mask = mask_utils.decode(rle).astype(bool)
        overlaps = (mask & claimed).any()
        mask &= ~claimed
        if not mask.any():
            continue
        if overlaps:
            rle = mask_utils.encode(np.asfortranarray(mask, dtype=np.uint8))
        claimed |= mask
        kept[index] = rle
    return [kept[index] for index in sorted(kept)]


def write_submission(predictions: dict[str, Iterable[str]], path: str | Path) -> int:
    """Write ``{image_stem: [counts, ...]}``; images without filaments add no rows. Returns row count."""
    rows = 0
    with Path(path).open("w", encoding="ascii", newline="\n") as handle:
        handle.write(HEADER + "\n")
        for stem in sorted(predictions):
            for n, counts in enumerate(predictions[stem], start=1):
                assert not _FORBIDDEN & set(counts), f"CSV-hostile character in RLE for {stem}"
                handle.write(f"{stem}_{n},{counts}\n")
                rows += 1
    return rows


def validate_submission(path: str | Path, expected_stems: Iterable[str] | None = None) -> dict:
    """Raise ``ValueError`` on any format problem; return a short summary otherwise."""
    lines = Path(path).read_text(encoding="ascii").splitlines()
    if not lines or lines[0] != HEADER:
        raise ValueError(f"header must be exactly {HEADER!r}")
    expected = set(expected_stems) if expected_stems is not None else None
    seen_ids, per_image = set(), {}
    unions = {}
    for line_no, line in enumerate(lines[1:], start=2):
        parts = line.split(",")
        if len(parts) != 2:
            raise ValueError(f"line {line_no}: expected 2 columns")
        filament_id, counts = parts
        stem, _, suffix = filament_id.rpartition("_")
        if not stem or not suffix:
            raise ValueError(f"line {line_no}: id {filament_id!r} is not <image>_<n>")
        if expected is not None and stem not in expected:
            raise ValueError(f"line {line_no}: unknown image {stem!r}")
        if filament_id in seen_ids:
            raise ValueError(f"line {line_no}: duplicate id {filament_id!r}")
        if _FORBIDDEN & set(counts):
            raise ValueError(f"line {line_no}: quotes or separators inside RLE")
        mask = counts_to_mask(counts)
        if not mask.any():
            raise ValueError(f"line {line_no}: empty mask")
        if mask_to_counts(mask) != counts:
            raise ValueError(f"line {line_no}: RLE does not round-trip")
        rle = counts_to_rle(counts)
        if stem in unions:
            same_image = [unions[stem], rle]
            if mask_utils.area(mask_utils.merge(same_image, intersect=True)):
                raise ValueError(f"line {line_no}: overlapping masks for image {stem!r} at {filament_id!r}")
            rle = mask_utils.merge(same_image)
        unions[stem] = rle
        seen_ids.add(filament_id)
        per_image[stem] = per_image.get(stem, 0) + 1
    counts_per_image = list(per_image.values()) or [0]
    return {
        "rows": len(seen_ids),
        "images_with_predictions": len(per_image),
        "median_filaments_per_image": float(np.median(counts_per_image)),
    }


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "submission.csv"
    print(validate_submission(target, [p.stem for p in list_images(TEST_IMAGES)]))
