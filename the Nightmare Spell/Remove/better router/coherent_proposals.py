"""Second proposal experiment: scale-space dark ridges suppress granular texture."""
import cv2
import numpy as np

PRESETS = {
    'ridge_sensitive': dict(high=2., low=.8, min_area=10, elongation=1.15),
    'ridge_balanced': dict(high=3., low=1.2, min_area=16, elongation=1.35),
    'ridge_strict': dict(high=4., low=1.6, min_area=24, elongation=1.5),
    'ridge_selective': dict(high=5.5, low=2.2, min_area=32, elongation=1.7),
}


def ridge_response(image):
    # 2x reduction is only for cheap proposals; the learned router still sees
    # untouched native 256px crops. Scales below are in half-resolution pixels.
    raw = cv2.resize(image, (1024, 1024), interpolation=cv2.INTER_AREA).astype(np.float32)
    noise = cv2.GaussianBlur(np.abs(raw - cv2.GaussianBlur(raw, (0, 0), .8)), (0, 0), 6)
    denominator = np.maximum(1.25, 1.253 * noise)
    background = cv2.GaussianBlur(raw, (0, 0), 12)
    result = np.zeros_like(raw)
    for sigma in (1.5, 3., 5.):
        smooth = cv2.GaussianBlur(raw, (0, 0), sigma)
        xx = cv2.Sobel(smooth, cv2.CV_32F, 2, 0, ksize=3)
        yy = cv2.Sobel(smooth, cv2.CV_32F, 0, 2, ksize=3)
        xy = cv2.Sobel(smooth, cv2.CV_32F, 1, 1, ksize=3)
        discriminant = np.sqrt((xx-yy)**2 + 4*xy**2)
        along, across = (xx+yy-discriminant)/2, (xx+yy+discriminant)/2
        ratio = np.abs(along) / np.maximum(across, 1e-5)
        coherent = np.exp(-ratio**2 / (2*.35**2)) * (across > 0)
        dark = np.maximum(background - smooth, 0) / denominator
        result = np.maximum(result, coherent * dark)
    _, disk = cv2.threshold(cv2.GaussianBlur(raw.astype(np.uint8), (0, 0), 2.5),
                            0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(disk, connectivity=8)
    if n <= 1 or image.max() == image.min():
        return np.zeros_like(raw)
    disk = (labels == 1 + np.argmax(stats[1:, 4])).astype(np.uint8)
    disk = cv2.morphologyEx(disk, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    # Dark filaments/sunspots can be holes in the bright-disk threshold. Fill
    # the disk's external outline so the disk mask cannot erase those targets.
    contours, _ = cv2.findContours(disk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    disk.fill(0)
    cv2.drawContours(disk, contours, -1, 1, thickness=cv2.FILLED)
    disk = cv2.erode(disk, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    return result * disk


def ridge_mask(response, config):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        (response >= config['low']).astype(np.uint8), connectivity=8)
    strong = np.bincount(labels[response >= config['high']], minlength=n)
    keep = ((stats[:, 4] >= config['min_area']) & (strong >= 3)
            & (strong >= .01 * stats[:, 4]))
    keep[0] = False
    for ident in np.flatnonzero(keep):
        x, y, w, h, area = stats[ident]
        yy, xx = np.nonzero(labels[y:y+h, x:x+w] == ident)
        eigen = np.linalg.eigvalsh(np.cov(np.stack((yy, xx))))
        elongation = np.sqrt((eigen[-1] + .5) / (eigen[0] + .5))
        keep[ident] = elongation >= config['elongation']
    return cv2.resize(keep[labels].astype(np.uint8), (2048, 2048),
                      interpolation=cv2.INTER_NEAREST).astype(bool)
