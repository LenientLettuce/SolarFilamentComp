"""Image-only crop proposals for the frozen 256px segmenter."""
import cv2
import numpy as np

from pipeline.components import largest_solar_disk
from pipeline.predict import tile_starts


def ridge_response(image):
    """Locally normalized positive transverse curvature of dark ridges."""
    gray = image.astype(np.float32)
    disk = largest_solar_disk(image)
    score = np.zeros_like(gray)
    for sigma in (1.5, 3., 6.):
        smooth = cv2.GaussianBlur(gray, (0, 0), sigma)
        xx = cv2.Sobel(smooth, -1, 2, 0, scale=sigma**2 / 4)
        yy = cv2.Sobel(smooth, -1, 0, 2, scale=sigma**2 / 4)
        xy = cv2.Sobel(smooth, -1, 1, 1, scale=sigma**2 / 4)
        trace = (xx + yy) * .5
        gap = cv2.magnitude((xx - yy) * .5, xy)
        across = np.maximum(trace + gap, 0)
        along = trace - gap
        ridge = np.maximum(across - 1.25 * np.abs(along), 0)
        rms = cv2.boxFilter(ridge**2, -1, (81, 81))
        np.maximum(score, ridge / np.sqrt(rms + 1.), out=score)
    score *= disk
    return cv2.GaussianBlur(np.maximum(score - 1.25, 0)**2, (0, 0), 5) * disk


def ridge_crops(image, known=(), budget=32, tile=256, margin=64):
    """Rank local ridge peaks and spend the budget on distinct central views."""
    if budget < 0 or not 0 <= margin < tile / 2:
        raise ValueError("Invalid ridge crop budget or margin")
    if budget == 0:
        return []
    height, width = image.shape
    if min(height, width) < tile:
        raise ValueError("Image sides must fit the tile")
    score = ridge_response(image)
    block = tile // 4
    peaks = []
    for y in range(0, height, block):
        for x in range(0, width, block):
            _, value, _, (px, py) = cv2.minMaxLoc(score[y:y+block, x:x+block])
            if value > 0:
                peaks.append((value, y + py, x + px))
    used = set(known)
    crops = []
    for _, y, x in sorted(peaks, reverse=True):
        if any(yy+margin <= y < yy+tile-margin and xx+margin <= x < xx+tile-margin for yy, xx in used):
            continue
        coord = (min(max(y-tile//2, 0), height-tile), min(max(x-tile//2, 0), width-tile))
        if coord not in used:
            crops.append(coord)
            used.add(coord)
            if len(crops) == budget:
                break
    return crops


def disk_crops(image, tile=256, stride=128):
    """Overlapping coverage of the disk, including limb-adjacent pixels."""
    smooth = cv2.GaussianBlur(image, (0, 0), 5)
    _, disk = cv2.threshold(smooth, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(disk, connectivity=8)
    if count > 1:
        disk = labels == (1 + stats[1:, cv2.CC_STAT_AREA].argmax())
    return [(y, x) for y in tile_starts(image.shape[0], tile, stride)
            for x in tile_starts(image.shape[1], tile, stride)
            if disk[y:y+tile, x:x+tile].any()]
