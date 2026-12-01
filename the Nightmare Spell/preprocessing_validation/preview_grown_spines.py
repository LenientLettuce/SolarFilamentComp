"""Show the epoch-42 spine seeds and overlapping growth on the same five frames."""

import argparse
import json
import sys

import cv2
import numpy as np
import torch
from PIL import ImageFont

from evaluate import HERE, data, ground_truth, sha256
from preview_edge_guided import render
from spine_contrast import contrast_inputs, enhance_component_mask, limb_corrected_frame, proposal_contrast_mask

sys.path.insert(0, str(HERE.parent))
from spine_proposal import checkpoint_model, grow_spine_regions, predict_heatmap, preprocess


def tint(frame, mask, color, opacity):
    frame[mask] = np.rint((1 - opacity) * frame[mask] + opacity * np.array(color)).astype(np.uint8)


def proposal_occupancy(heatmap, shape, settings):
    occupancy = np.zeros(shape, dtype=np.uint16)
    proposals = 0
    for top, left, region in grow_spine_regions(heatmap, shape, **settings):
        height, width = region.shape
        occupancy[top:top + height, left:left + width] += region
        proposals += 1
    return occupancy, proposals


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--contrast", action="store_true")
    modes.add_argument("--compare-growth", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    source = HERE.parent / "spine_proposal_run_005/spine_proposal.pth"
    state = torch.load(source, map_location="cpu", weights_only=True)
    settings = state["spine_region_settings"]
    if state["history"][-1]["epoch"] != 42:
        raise ValueError("Expected the completed epoch-42 model")
    model = checkpoint_model(state, device)
    examples = sorted((HERE / "spine_component_previews").glob("*.png"))
    names = [path.stem.split("_", 1)[1] + ".jpeg" for path in examples]
    if len(names) != 5 or set(names) - set(state["validation_files"]):
        raise ValueError("Expected five previously previewed validation frames")
    truth = ground_truth(data.load_coco(), names)
    if args.compare_growth:
        output = HERE / "epoch42_contrast_32_vs_64"
    elif args.contrast:
        output = HERE / "epoch42_contrast_previews"
    else:
        output = HERE / "epoch42_growth_previews"
    output.mkdir(exist_ok=True)
    fonts = (ImageFont.truetype("segoeuib.ttf", 30), ImageFont.truetype("segoeuib.ttf", 22),
             ImageFont.truetype("segoeui.ttf", 17))
    rows = []
    for name, example in zip(names, examples, strict=True):
        raw = data.load_gray(data.TRAIN_IMAGES / name)
        heatmap = predict_heatmap(model, preprocess(raw), device)
        masks = [mask for drawing in truth[name] for mask in drawing]
        if args.compare_growth:
            corrected, disk, _ = limb_corrected_frame(raw)
            denoised, dark_response, taper = contrast_inputs(corrected, disk)
            variants = []
            pixels = {}
            for radius in (32, 64):
                contrast_mask = proposal_contrast_mask(heatmap, taper >= 0.99, dict(settings, max_growth_px=radius))
                variants.append(enhance_component_mask(denoised, dark_response, contrast_mask))
                pixels[str(radius)] = int(np.count_nonzero(contrast_mask))
            render(name, (raw, *variants), masks, output / example.name, fonts,
                   ("Raw Hα", "Contrast · 32 px growth", "Contrast · 64 px growth"),
                   "Epoch 42  ·  Same seeds, growth threshold, and grayscale enhancement")
            rows.append(dict(filename=name, contrast_pixels=pixels))
            print(rows[-1], flush=True)
            continue
        full = cv2.resize(heatmap, raw.shape[::-1], interpolation=cv2.INTER_LINEAR)
        seed_mask = full >= settings["seed_threshold"]
        occupancy, proposals = proposal_occupancy(heatmap, raw.shape, settings)
        if args.contrast:
            corrected, disk, _ = limb_corrected_frame(raw)
            denoised, dark_response, taper = contrast_inputs(corrected, disk)
            contrast_mask = ((occupancy > 0) & (taper >= 0.99)).astype(np.uint8)
            enhanced = enhance_component_mask(denoised, dark_response, contrast_mask)
            assert np.array_equal(denoised[contrast_mask == 0], enhanced[contrast_mask == 0])
            titles = ("Raw Hα", "Limb correction + denoise", "Grown-proposal contrast")
            views = (raw, denoised, enhanced)
            subtitle = "Epoch 42  ·  Contrast applied within the union of grown proposals"
        else:
            seed_view = np.repeat(raw[..., None], 3, axis=2)
            grown_view = seed_view.copy()
            tint(seed_view, seed_mask, (255, 116, 94), 0.80)
            tint(grown_view, occupancy == 1, (62, 214, 203), 0.38)
            tint(grown_view, occupancy >= 2, (183, 133, 242), 0.51)
            tint(grown_view, seed_mask, (255, 116, 94), 0.80)
            titles = ("Raw Hα", "Spine seeds", "Grown proposals")
            views = (raw, seed_view, grown_view)
            subtitle = "Epoch 42  ·  Coral = seed   Teal = one proposal   Purple = overlapping proposals"
        render(name, views, masks, output / example.name, fonts, titles, subtitle)
        rows.append(dict(filename=name, proposals=proposals, seed_pixels=int(seed_mask.sum()),
                         grown_pixels=int(np.count_nonzero(occupancy)),
                         overlapping_pixels=int(np.count_nonzero(occupancy >= 2))))
        print(rows[-1], flush=True)
    report = dict(epoch=42, checkpoint_sha256=sha256(source), settings=settings, frames=rows)
    if args.compare_growth:
        report["compared_growth_px"] = [32, 64]
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
