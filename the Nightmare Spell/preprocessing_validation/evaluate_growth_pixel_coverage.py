"""Measure annotated filament pixel coverage at two spine proposal growth radii."""

import argparse
import json
import sys
import time

import cv2
import numpy as np
from pycocotools import mask as rle
import torch

from evaluate import HERE, data, ground_truth, sha256
from preview_edge_guided import LIMB_STRENGTH, fit_solar_limb, limb_corrected_frame

sys.path.insert(0, str(HERE.parent))
from spine_proposal import checkpoint_model, grow_spine_regions, predict_heatmap, preprocess


RADII = (64, 128)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--radius", type=int, action="append")
    args = parser.parse_args()
    radii = sorted(set(args.radius or RADII))
    if min(radii) < 1:
        parser.error("--radius must be positive")
    start = time.monotonic()
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = HERE.parent / "spine_proposal_run_005/spine_proposal.pth"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state["history"][-1]["epoch"] != 42:
        raise ValueError("Expected the epoch-42 checkpoint used in the grayscale previews")
    settings = state["spine_region_settings"]
    model = checkpoint_model(state, device)
    files = sorted(state["validation_files"])
    split = json.loads(data.SPLIT_PATH.read_text(encoding="utf-8"))
    if len(files) != 106 or files != sorted(split["val"]):
        raise ValueError("Expected all 106 validation frames")
    truth = ground_truth(data.load_coco(), files)
    rows = []
    for index, name in enumerate(files, 1):
        raw = data.load_gray(data.TRAIN_IMAGES / name)
        heatmap = predict_heatmap(model, preprocess(raw), device)
        _, disk, _ = limb_corrected_frame(raw, LIMB_STRENGTH, fit_solar_limb)
        # Use the same inward limb exclusion as the grayscale contrast preview.
        interior = cv2.distanceTransform(disk.astype(np.uint8), cv2.DIST_L2, 5) >= 19.88
        masks = [rle.decode(rle.merge(drawing)).astype(bool) for drawing in truth[name] if drawing]
        row = dict(filename=name, annotated_pixels=sum(int(mask.sum()) for mask in masks),
                   disk_pixels=int(disk.sum()), results={})
        for radius in radii:
            union = np.zeros(raw.shape, dtype=bool)
            for top, left, region in grow_spine_regions(
                heatmap, raw.shape, **dict(settings, max_growth_px=radius)
            ):
                height, width = region.shape
                union[top:top + height, left:left + width] |= region
            contrast = union & interior
            row["results"][str(radius)] = dict(
                covered_annotation_pixels=sum(int(np.count_nonzero(mask & union)) for mask in masks),
                contrast_annotation_pixels=sum(int(np.count_nonzero(mask & contrast)) for mask in masks),
                contrast_disk_pixels=int(contrast.sum()),
            )
        coverage_counts = [row["results"][str(radius)]["covered_annotation_pixels"] for radius in radii]
        if coverage_counts != sorted(coverage_counts):
            raise ValueError(f"Proposal coverage decreased with radius for {name}")
        rows.append(row)
        if index == 1 or index % 25 == 0 or index == len(files):
            print(f"{index}/{len(files)} frames, {time.monotonic() - start:.1f}s", flush=True)
    annotated_pixels = sum(row["annotated_pixels"] for row in rows)
    disk_pixels = sum(row["disk_pixels"] for row in rows)
    results = {}
    for radius in map(str, radii):
        values = {key: sum(row["results"][radius][key] for row in rows)
                  for key in rows[0]["results"][radius]}
        results[radius] = dict(**values, proposal_coverage=values["covered_annotation_pixels"] / annotated_pixels,
                               contrast_coverage=values["contrast_annotation_pixels"] / annotated_pixels,
                               contrast_disk_fraction=values["contrast_disk_pixels"] / disk_pixels)
    report = dict(epoch=42, validation_images=len(files), annotated_pixels=annotated_pixels,
                  checkpoint_sha256=sha256(checkpoint), pinned_settings=settings, results=results,
                  per_image=rows, seconds=time.monotonic() - start)
    suffix = "_" + "_".join(map(str, radii)) if args.radius else ""
    (HERE / f"epoch42_growth_pixel_coverage{suffix}.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(dict(annotated_pixels=annotated_pixels, results=results), indent=2), flush=True)


if __name__ == "__main__":
    main()
