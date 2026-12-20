"""Image-only normalization for the SPINE-enhanced expert inputs."""

import cv2
import numpy as np


def appearance(image, disk):
    """Estimate illumination and residual contrast within the fitted solar disk."""
    image = image.astype(np.float32)
    weights = cv2.resize(disk.astype(np.float32), (256, 256), interpolation=cv2.INTER_AREA)
    summed = cv2.resize(image * disk, (256, 256), interpolation=cv2.INTER_AREA)
    smooth = cv2.GaussianBlur(summed, (0, 0), 4) / cv2.GaussianBlur(weights, (0, 0), 4).clip(.01)
    field = cv2.resize(smooth, image.shape[::-1], interpolation=cv2.INTER_LINEAR)
    residual = image - field
    inside = cv2.erode(disk.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    sampled = inside[::4, ::4].astype(bool)
    values = residual[::4, ::4][sampled]
    spread = float(np.subtract(*np.quantile(values, [.90, .10])))
    center = float(np.median(field[::4, ::4][sampled]))
    return field, residual, center, spread


def normalize(image, disk, target):
    """Apply the frozen grayscale correction and taper it near the limb."""
    field, residual, center, spread = appearance(image, disk)
    target_center, target_spread = target
    gain = float(np.clip(target_spread / max(spread, .01), .80, 1.25))
    offset = float(np.clip(target_center - center, -12, 12))
    taper = np.clip((cv2.distanceTransform(disk.astype(np.uint8), cv2.DIST_L2, 5) - 8) / 20, 0, 1)
    transformed = field + .70 * (center - field) + offset + gain * residual
    adjusted = np.clip(np.rint(image + taper * (transformed - image)), 0, 255).astype(np.uint8)
    return adjusted, dict(gain=gain, offset=offset, spread=spread, center=center)
