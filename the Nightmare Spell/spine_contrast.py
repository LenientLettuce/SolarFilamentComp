"""Prepare a native GONG H-alpha frame using spine-guided grayscale contrast."""

import argparse
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from pipeline.data import IMAGE_SIZE, load_gray
from spine_proposal import SPINE_REGION_SETTINGS, checkpoint_model, grow_spine_regions, predict_heatmap, preprocess


DEFAULT_CHECKPOINT = HERE / "spine_proposal_run_005/spine_proposal.pth"
LIMB_STRENGTH = 1.45


def gaussian(image, sigma):
    return cv2.GaussianBlur(image, (0, 0), sigma)


def fit_solar_limb(thumb):
    """Find the GONG disk edge inside the broader off-disk glow."""
    angles = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    radii = np.arange(207, 246, dtype=np.float32)
    xs = (255.5 + np.cos(angles[:, None]) * radii).astype(np.float32)
    ys = (255.5 + np.sin(angles[:, None]) * radii).astype(np.float32)
    samples = cv2.remap(gaussian(thumb.astype(np.float32), 0.8), xs, ys, cv2.INTER_LINEAR)
    gradients = np.abs(np.gradient(samples, axis=1))
    peak = int(np.median(gradients, axis=0).argmax())
    start, stop = max(0, peak - 4), min(len(radii), peak + 5)
    chosen = gradients[:, start:stop].argmax(axis=1) + start
    x = xs[np.arange(len(angles)), chosen] - 255.5
    y = ys[np.arange(len(angles)), chosen] - 255.5
    dx, dy, intercept = np.linalg.lstsq(
        np.column_stack((2 * x, 2 * y, np.ones_like(x))), x*x + y*y, rcond=None
    )[0]
    return 255.5 + dx, 255.5 + dy, np.sqrt(intercept + dx*dx + dy*dy) - 1


def limb_corrected_frame(image, strength=LIMB_STRENGTH, disk_fit=fit_solar_limb):
    thumb = cv2.resize(image, (512, 512), interpolation=cv2.INTER_AREA)
    center_x, center_y, radius = disk_fit(thumb)
    ys, xs = np.ogrid[:512, :512]
    rho_small = np.hypot(ys - center_y, xs - center_x) / radius
    rho_bin = np.minimum((rho_small * 64).astype(np.int32), 64)
    # Leave the outermost bin out of the profile fit to avoid the JPEG limb.
    radial_profile = np.array([np.median(thumb[rho_bin == i]) for i in range(63)])
    smooth = cv2.GaussianBlur(radial_profile.reshape(1, -1), (9, 1), 2,
                              borderType=cv2.BORDER_REPLICATE).ravel()
    ys, xs = np.ogrid[:IMAGE_SIZE, :IMAGE_SIZE]
    rho = (np.hypot(ys.astype(np.float32) - (4 * center_y + 1.5),
                    xs.astype(np.float32) - (4 * center_x + 1.5)) / (4 * radius))
    disk = rho < 1
    background = np.interp(rho[disk] * 64 - 0.5, np.arange(len(smooth)), smooth)
    anchor = np.median(thumb[rho_small < 0.97])
    gain = np.clip((anchor / np.maximum(background, 1)) ** strength, 0.67, 1.5)
    edge_weight = np.clip((1 - rho[disk]) / 0.015, 0, 1)
    corrected = image.astype(np.float32)
    corrected[disk] *= 1 + edge_weight * (gain - 1)
    np.clip(corrected, 0, 255, out=corrected)
    return corrected, disk, edge_weight


def contrast_inputs(corrected, disk):
    distance = cv2.distanceTransform(disk.astype(np.uint8), cv2.DIST_L2, 5)
    taper = np.clip((distance - 8) / 12, 0, 1)
    denoised = corrected + taper * (gaussian(corrected, 1.8) - corrected)
    dark_response = np.maximum(gaussian(denoised, 11) - denoised, 0)
    return denoised, dark_response, taper


def enhance_component_mask(denoised, dark_response, mask):
    """Darken the mask interior and feather the first 2.5 pixels at its edge."""
    interior = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    weight = np.clip(interior / 2.5, 0, 1)
    return np.clip(denoised - weight * (3 + 1.35 * dark_response), 0, 255)


def proposal_contrast_mask(heatmap, eligible, settings=SPINE_REGION_SETTINGS):
    mask = np.zeros(eligible.shape, dtype=bool)
    for top, left, region in grow_spine_regions(heatmap, eligible.shape, **settings):
        height, width = region.shape
        mask[top:top + height, left:left + width] |= region
    return (mask & eligible).astype(np.uint8)


def enhance_spine_contrast(image, model, device):
    """Return a 2048 × 2048 uint8 grayscale image with 32 px proposal growth."""
    if image.shape != (IMAGE_SIZE, IMAGE_SIZE) or image.dtype != np.uint8:
        raise ValueError(f"Expected a {IMAGE_SIZE} × {IMAGE_SIZE} uint8 grayscale GONG image")
    heatmap = predict_heatmap(model, preprocess(image), device)
    corrected, disk, _ = limb_corrected_frame(image)
    denoised, dark_response, taper = contrast_inputs(corrected, disk)
    mask = proposal_contrast_mask(heatmap, taper >= 0.99)
    return np.rint(enhance_component_mask(denoised, dark_response, mask)).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT, type=Path)
    args = parser.parse_args()
    if args.image.resolve() == args.output.resolve():
        parser.error("--output must be a different file from --image")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = checkpoint_model(state, device)
    enhanced = enhance_spine_contrast(load_gray(args.image), model, device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(enhanced).save(args.output)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
