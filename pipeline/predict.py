"""Full-image inference: 512 tiles -> model -> stitched 2048x2048 probability -> one mask per filament.

Stitching: with ``stride == tile`` (default) the 16 tiles of a 2048 image are placed
back on a 4x4 grid. With ``stride < tile`` tiles overlap and are blended with a
window that fades toward tile edges, which removes seams where filaments cross
tile borders (31% of filaments cross a 512 grid line).

Instances: threshold, optional morphological closing, 8-connected components,
drop components smaller than ``min_area``. Under Panoptic Quality a wrong
prediction costs twice as much as a missed one, so ``min_area`` and ``threshold``
should be tuned with ``pipeline.evaluate``.

    python -m pipeline.predict --checkpoint runs/unet32/best_model.pth --out submission.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm.auto import tqdm

from pipeline.data import PROJECT_ROOT, TEST_IMAGES, list_images, load_gray
from pipeline.models import load_checkpoint
from pipeline.submission import mask_to_counts, validate_submission, write_submission

TILE_SIZE = 512
DEFAULT_POSTPROCESS = {"threshold": 0.5, "min_area": 0, "close_px": 0}


def tile_starts(size: int, tile: int, stride: int) -> list[int]:
    if size < tile:
        raise ValueError(f"image side {size} is smaller than tile {tile}")
    starts = list(range(0, size - tile + 1, stride))
    if starts[-1] != size - tile:
        starts.append(size - tile)  # last tile flush with the border
    return starts


def blend_window(tile: int, stride: int) -> np.ndarray:
    if stride >= tile:
        return np.ones((tile, tile), dtype=np.float32)
    ramp = np.maximum(np.hanning(tile), 1e-3).astype(np.float32)  # >0 so border pixels keep a weight
    return np.outer(ramp, ramp)


@torch.inference_mode()
def predict_probability(model, image: np.ndarray, device="cpu", tile=TILE_SIZE, stride=TILE_SIZE,
                        batch_size=8, tta=False) -> np.ndarray:
    """Stitched sigmoid probability map with the input's shape (float32)."""
    device = torch.device(device)
    height, width = image.shape
    pixels = torch.tensor(image, dtype=torch.float32).div_(255.0)  # same scaling as CachedFilamentTileDataset
    window = blend_window(tile, stride)
    total = np.zeros((height, width), dtype=np.float32)
    weight = np.zeros((height, width), dtype=np.float32)
    coords = [(y, x) for y in tile_starts(height, tile, stride) for x in tile_starts(width, tile, stride)]
    for i in range(0, len(coords), batch_size):
        chunk = coords[i:i + batch_size]
        batch = torch.stack([pixels[y:y + tile, x:x + tile] for y, x in chunk]).unsqueeze(1).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            probs = torch.sigmoid(model(batch).float())
            if tta:  # horizontal-flip test-time augmentation
                probs = (probs + torch.sigmoid(model(batch.flip(-1)).float()).flip(-1)) / 2
        for (y, x), prob in zip(chunk, probs[:, 0].float().cpu().numpy()):
            total[y:y + tile, x:x + tile] += prob * window
            weight[y:y + tile, x:x + tile] += window
    return total / weight


def probability_to_instances(prob: np.ndarray, threshold=0.5, min_area=0, close_px=0) -> list[np.ndarray]:
    """Binary masks, one per connected component that survives the area filter."""
    binary = (prob >= threshold).astype(np.uint8)
    if close_px:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * close_px + 1, 2 * close_px + 1))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    return [labels == i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= max(min_area, 1)]


def predict_counts(model, paths, device, postprocess=DEFAULT_POSTPROCESS, stride=TILE_SIZE, tta=False):
    """``{image_stem: [RLE counts, ...]}`` for every image path."""
    result = {}
    for path in tqdm(paths, desc="predict"):
        prob = predict_probability(model, load_gray(path), device, stride=stride, tta=tta)
        result[Path(path).stem] = [mask_to_counts(m) for m in probability_to_instances(prob, **postprocess)]
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--images", type=Path, default=TEST_IMAGES)
    p.add_argument("--out", type=Path, default=PROJECT_ROOT / "submission.csv")
    p.add_argument("--postprocess", type=Path,
                   help="JSON from pipeline.evaluate (threshold, min_area, close_px)")
    p.add_argument("--stride", type=int, default=TILE_SIZE)
    p.add_argument("--tta", action="store_true")
    args = p.parse_args(argv)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = load_checkpoint(args.checkpoint, device)
    postprocess = dict(DEFAULT_POSTPROCESS)
    if args.postprocess:
        postprocess.update({k: v for k, v in json.loads(args.postprocess.read_text()).items()
                            if k in DEFAULT_POSTPROCESS})
    paths = list_images(args.images)
    predictions = predict_counts(model, paths, device, postprocess, args.stride, args.tta)
    rows = write_submission(predictions, args.out)
    summary = validate_submission(args.out, [path.stem for path in paths])
    print(f"wrote {rows} rows to {args.out} with {postprocess}; {summary}")


if __name__ == "__main__":
    main()
