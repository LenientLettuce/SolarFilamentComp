"""Noise-normalized, multiscale dark-feature proposals; never segmentation masks."""
import cv2
import numpy as np


PRESETS = {
    'sensitive': dict(high=2.5, low=1.0, min_area=24, elongation=1.15),
    'balanced': dict(high=3.5, low=1.5, min_area=40, elongation=1.35),
    'strict': dict(high=4.5, low=2.0, min_area=64, elongation=1.6),
}


def response_map(image):
    """Require absolute local signal above estimated raw-image texture/noise.

    No percentile quota: featureless/noisy frames need not produce proposals.
    Two background scales support narrow and broader dark structures. A light
    Gaussian suppresses single-pixel noise before component construction.
    """
    if image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError('Expected native-resolution uint8 grayscale')
    raw = image.astype(np.float32)
    smooth = cv2.GaussianBlur(raw, (0, 0), 1.2)
    noise = cv2.GaussianBlur(np.abs(raw - cv2.GaussianBlur(raw, (0, 0), 1)), (0, 0), 12)
    denominator = np.maximum(1.5, 1.253 * noise)
    response = np.maximum(cv2.GaussianBlur(smooth, (0, 0), 12) - smooth,
                          cv2.GaussianBlur(smooth, (0, 0), 24) - smooth) / denominator
    # Use raw brightness for the solar disk, without eroding away limb filaments.
    _, disk = cv2.threshold(cv2.GaussianBlur(image, (0, 0), 5), 0, 1,
                            cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(disk, 8)
    if n <= 1 or image.max() == image.min():
        return np.zeros_like(raw)
    disk = (labels == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    disk = cv2.morphologyEx(disk, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    # A small guard removes the brightness discontinuity at the disk edge.
    disk = cv2.erode(disk, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    return np.maximum(response, 0) * disk


def proposal_mask(response, config):
    """Hysteresis: retain weak bodies only when supported by strong seeds.

    Shape is a permissive covariance elongation test, with a large-body escape
    hatch for broad/curved filaments. There is no maximum-length rejection.
    """
    weak = (response >= config['low']).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(weak, 8)
    strong_counts = np.bincount(labels[response >= config['high']], minlength=n)
    eligible = (stats[:, cv2.CC_STAT_AREA] >= config['min_area']) & (strong_counts >= 4)
    eligible[0] = False
    for ident in np.flatnonzero(eligible):
        x, y, w, h, area = stats[ident]
        if area >= 300:
            continue
        yy, xx = np.nonzero(labels[y:y+h, x:x+w] == ident)
        eigen = np.linalg.eigvalsh(np.cov(np.stack((yy, xx))))
        elongation = np.sqrt((eigen[-1] + .5) / (eigen[0] + .5))
        eligible[ident] = elongation >= config['elongation']
    return eligible[labels]


def tile_candidates(mask, coords, tile=256, min_support=12):
    """Require actual component support, rather than a single noisy pixel."""
    integral = cv2.integral(mask.astype(np.uint8))
    return np.array([integral[y+tile, x+tile] - integral[y, x+tile]
                     - integral[y+tile, x] + integral[y, x] >= min_support
                     for y, x in coords], dtype=bool)
