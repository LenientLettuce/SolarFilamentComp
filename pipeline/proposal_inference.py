"""Run segmentation views around image features and detector proposals."""

import cv2
import numpy as np
import torch

from pipeline.components import largest_solar_disk
from pipeline.predict import blend_window, predict_probability
from pipeline.proposal_candidates import blend_supported, build_mid_bank
from pipeline.proposal_detector import detect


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


TILE = 256


def centered_crops(image, baseline, base_coords):
    """Revisit weak and small responses, plus image ridges without centered coverage."""
    _, _, stats, centers = cv2.connectedComponentsWithStats((baseline >= .38).astype("uint8"))
    h, w = image.shape
    coords = []
    for idx in np.flatnonzero((stats[1:, 4] >= 110) & (stats[1:, 4] <= 3200)) + 1:
        x, y = centers[idx]
        left = min(max(round(x) - TILE//2, 0), w - TILE)
        top = min(max(round(y) - TILE//2, 0), h - TILE)
        coords.append((top, left))
    coords = list(dict.fromkeys(coords))
    coords += ridge_crops(image, [tuple(coord) for coord in base_coords] + coords, budget=16)
    return list(dict.fromkeys(coords))


@torch.inference_mode()
def centered_view(model, image, device, coords):
    """Average a centered native crop and its two quarter-turn views."""
    device = torch.device(device)
    total = np.zeros(image.shape, np.float32)
    weights = np.zeros_like(total)
    window = blend_window(TILE, TILE//2)
    window[:24] = window[-24:] = 0
    window[:, :24] = window[:, -24:] = 0
    for i in range(0, len(coords), 4):
        chunk = coords[i:i+4]
        patches = np.stack([image[y:y+TILE, x:x+TILE] for y, x in chunk])
        batch = torch.from_numpy(patches).to(device=device, dtype=torch.float32).div_(255).unsqueeze(1)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            probs = torch.sigmoid(model(batch).float())
            for turns in (1, 3):
                logits = model(batch.rot90(turns, (-2, -1)))
                probs += torch.sigmoid(logits.float()).rot90(-turns, (-2, -1))
        for (y, x), p in zip(chunk, (probs[:, 0] / 3).cpu().numpy()):
            crop = np.s_[y:y+TILE, x:x+TILE]
            total[crop] += p * window
            weights[crop] += window
    np.divide(total, weights, out=total, where=weights > 0)
    return total, weights


def quantize_view(centered, weight):
    return tuple(array.astype(np.float16).astype(np.float32) for array in (centered, weight))


def proposals(baseline, centered, weight):
    probability = np.maximum(baseline, np.where(weight > .20, centered, 0))
    seeds = []
    for cutoff in (.40, .72):
        _, _, stats, centers = cv2.connectedComponentsWithStats((probability >= cutoff).astype(np.uint8))
        for box, center in zip(stats[1:], centers[1:]):
            x, y, w, h, area = box
            if 220 <= area <= 9500:
                seeds.append((int(area), *center[::-1]))
    chosen = []
    for area, y, x in sorted(seeds, reverse=True):
        if any(abs(y-cy) < 58 and abs(x-cx) < 58 for cy, cx in chosen):
            continue
        chosen.append((round(y), round(x)))
        if len(chosen) == 42:
            break
    return chosen


@torch.inference_mode()
def context_view(model, image, device, centers, size, enhance):
    """Change the crop context or contrast and align three frozen-model passes."""
    device = torch.device(device)
    window = blend_window(size, size//2)
    h, w = image.shape
    coords = [(min(max(y-size//2, 0), h-size), min(max(x-size//2, 0), w-size)) for y, x in centers]
    coords = list(dict.fromkeys(coords))
    probs = np.zeros(image.shape, np.float32)
    weights = np.zeros_like(probs)
    if enhance:
        clahe = cv2.createCLAHE(clipLimit=2., tileGridSize=(16, 16)).apply(image)
        image = cv2.addWeighted(image, .60, clahe, .40, 0)
    for start in range(0, len(coords), 4):
        chunk = coords[start:start+4]
        patches = [image[y:y+size, x:x+size] for y, x in chunk]
        if size != 256:
            interpolation = cv2.INTER_AREA if size > 256 else cv2.INTER_LINEAR
            patches = [cv2.resize(patch, (256, 256), interpolation=interpolation) for patch in patches]
        batch = torch.from_numpy(np.stack(patches)).to(device, dtype=torch.float32).div_(255).unsqueeze(1)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            output = torch.sigmoid(model(batch).float())
            output += torch.sigmoid(model(batch.flip(-1)).float()).flip(-1)
            output += torch.sigmoid(model(batch.flip(-2)).float()).flip(-2)
            output /= 3
        for (y, x), prediction in zip(chunk, output[:, 0].cpu().numpy()):
            if size != 256:
                prediction = cv2.resize(prediction, (size, size), interpolation=cv2.INTER_LINEAR)
            probs[y:y+size, x:x+size] += window * prediction
            weights[y:y+size, x:x+size] += window
    np.divide(probs, weights, out=probs, where=weights > 0)
    probs[weights < .12] = 0
    return probs


def compute_views(model, image, device, baseline, centered, weight):
    coords = proposals(baseline, centered, weight)
    wide = context_view(model, image, device, coords, 352, False)
    contrast = context_view(model, image, device, coords, 256, True)
    return wide, contrast


def detector_view(detector, model, image, device, native):
    proposals, embedding = detect(detector, image, device, return_features=True)
    primary = np.arange(24)
    y, x = proposals[:, :2].astype(int).T
    neighborhood = cv2.dilate(native, np.ones((35, 35), np.uint8))[y, x]
    novelty = proposals[:, 2] * (1.25 - neighborhood)
    extra = np.argsort(-novelty[24:], kind="stable")[:16] + 24
    extra = extra[proposals[extra, 2] >= .040]
    picked = np.r_[primary, extra]
    proposals = proposals[np.r_[picked, np.setdiff1d(np.arange(len(proposals)), picked)]]
    centers = [(int(y), int(x)) for y, x in proposals[:len(picked), :2]]
    groups = {192: [], 256: [], 384: []}
    for center, (_, _, _, width, height) in zip(centers, proposals, strict=False):
        length = np.hypot(width, height)
        groups[192 if length < 92 else 384 if length > 160 else 256].append(center)
    probability = blend_supported(*(context_view(model, image, device, group, size, False)
                                    for size, group in groups.items() if group))
    if len(picked) > 24:
        enhanced = context_view(model, image, device, centers[24:], 256, True)
        probability = blend_supported(probability, enhanced)
    return proposals, probability.astype(np.float16).astype(np.float32), embedding.astype(np.float16).astype(np.float32)


def proposal_inputs(model, image, device, detector):
    native, coords = predict_probability(model, image, device, adaptive={}, return_coords=True)
    centered,weight = quantize_view(*centered_view(model,image,device,centered_crops(image,native,coords)))
    wide,contrast = (p.astype(np.float16).astype(np.float32)
                     for p in compute_views(model,image,device,native,centered,weight))
    detected = detector_view(detector, model, image, device, native)
    bank = build_mid_bank(image,native,centered,weight,wide,contrast,detection=detected)
    peaks, _, embedding = detected
    return bank, peaks, embedding
