"""Compare SWEFil polygons with Kaggle MAGFiLO polygons on the rotating Sun."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from sunpy.coordinates import sun


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SIZE = 1024
MIN_MU = 0.22
MAX_DAYS = 62
TOLERANCE = 8  # 16 pixels in the original 2048-pixel images
MODELS = {
    "howard": (2.894, -0.428, -0.370),
    "snodgrass": (2.851, -0.343, -0.474),
    "rigid": (2.86533, 0.0, 0.0),
}


def read_json(path):
    return json.loads(path.read_bytes())


def observation_name(filename):
    return Path(filename).stem.removesuffix("_raw")


def timestamp(name):
    return datetime.strptime(name[:14], "%Y%m%d%H%M%S")


def read_image(path, scaled=True):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None or image.shape != (2048, 2048):
        raise ValueError(f"Unexpected image at {path}")
    if scaled:
        return cv2.resize(image, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    return image


@dataclass
class Disk:
    x: float
    y: float
    r: float
    fit_error: float
    b0: float
    l0: float
    day: float


def fit_disk(native):
    image = cv2.resize(native, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    angles = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    cosine, sine = np.cos(angles), np.sin(angles)
    center = (SIZE - 1) / 2
    radii = np.arange(428, 471, dtype=np.float32)
    profiles = cv2.remap(
        image.astype(np.float32),
        (center + radii * cosine[:, None]).astype(np.float32),
        (center + radii * sine[:, None]).astype(np.float32),
        cv2.INTER_LINEAR,
    )
    derivative = profiles[:, :-4] - profiles[:, 4:]
    peak = derivative.argmax(axis=1)
    rr = radii[peak] + 2
    x, y = center + rr * cosine, center + rr * sine
    design = np.column_stack((2 * x, 2 * y, np.ones(len(x))))
    keep = (rr > radii[0] + 2) & (rr < radii[-1] - 2)
    for tolerance in (6, 3, 2):
        cx, cy, c = np.linalg.lstsq(design[keep], (x*x + y*y)[keep], rcond=None)[0]
        radius = np.sqrt(c + cx*cx + cy*cy)
        residual = np.abs(np.hypot(x - cx, y - cy) - radius)
        keep = residual <= tolerance
    return float(cx), float(cy), float(radius), float(np.median(residual)), int(keep.sum())


def measure_disk(path):
    native = read_image(path, scaled=False)
    digest = hashlib.sha256(native).hexdigest()
    cx, cy, radius, residual, inliers = fit_disk(native)
    raw = path.with_name(f"{path.stem}_raw.jpg")
    if inliers < 360 and raw.is_file():
        cx, cy, radius, residual, inliers = fit_disk(read_image(raw, scaled=False))
    if inliers < 360 or not 435 < radius < 464:
        raise ValueError(f"Unreliable limb fit for {path}: {radius:.2f}, {inliers} inliers")
    return cx, cy, radius, residual, digest


def image_metadata(paths):
    names = list(paths)
    times = [timestamp(name) for name in names]
    b0 = sun.B0(times).rad
    l0 = sun.L0(times).rad
    with ThreadPoolExecutor(max_workers=8) as pool:
        geometries = list(pool.map(measure_disk, paths.values()))
    disks, digests = {}, defaultdict(list)
    epoch = datetime(2000, 1, 1)
    for name, time, lat, lon, geometry in zip(names, times, b0, l0, geometries):
        cx, cy, radius, fit_error, digest = geometry
        disks[name] = Disk(cx, cy, radius, fit_error, lat, lon,
                           (time - epoch).total_seconds() / 86400)
        digests[digest].append(name)
    return disks, digests


@dataclass
class Mask:
    id: str
    x: int
    y: int
    pixels: np.ndarray


def make_mask(annotation):
    polygons = [np.asarray(p, dtype=np.float64).reshape(-1, 2) / 2
                for p in annotation["segmentation"] if len(p) >= 6]
    if not polygons:
        return None
    points = np.concatenate(polygons)
    x, y = np.maximum(0, np.floor(points.min(axis=0)).astype(int))
    right, bottom = np.minimum(SIZE, np.ceil(points.max(axis=0)).astype(int) + 1)
    pixels = np.zeros((bottom - y, right - x), np.uint8)
    for polygon in polygons:
        vertices = np.rint((polygon - [x, y]) * 16).astype(np.int32)
        cv2.fillPoly(pixels, [vertices], 1, shift=4)
    return Mask(str(annotation["id"]), int(x), int(y), pixels)


def mask_groups(coco, choose_image, choose_annotation=lambda _: True):
    names = {image["id"]: observation_name(image["file_name"])
             for image in coco["images"] if choose_image(image)}
    groups = {name: [] for name in names.values()}
    skipped = []
    for annotation in coco["annotations"]:
        if annotation["image_id"] in names and choose_annotation(annotation):
            name = names[annotation["image_id"]]
            mask = make_mask(annotation)
            if mask is None or not mask.pixels.any():
                skipped.append((name, annotation["id"]))
            else:
                groups[name].append(mask)
    return groups, skipped


def to_surface(x, y, disk):
    west = (x - disk.x) / disk.r
    north = (disk.y - y) / disk.r
    mu = np.sqrt(np.maximum(0, 1 - west**2 - north**2))
    s, c = np.sin(disk.b0), np.cos(disk.b0)
    lat = np.arcsin(np.clip(north*c + mu*s, -1, 1))
    lon = np.arctan2(west, mu*c - north*s) + disk.l0
    return lat, lon, mu


def from_surface(lat, lon, disk):
    relative_lon = lon - disk.l0
    sin_lat, cos_lat = np.sin(lat), np.cos(lat)
    s, c = np.sin(disk.b0), np.cos(disk.b0)
    west = cos_lat * np.sin(relative_lon)
    north = sin_lat*c - cos_lat*np.cos(relative_lon)*s
    mu = sin_lat*s + cos_lat*np.cos(relative_lon)*c
    return disk.x + disk.r*west, disk.y - disk.r*north, mu


def drift(lat, days, model):
    a, b, c = MODELS[model]
    latitude_factor = np.sin(lat)**2
    sidereal = (a + b*latitude_factor + c*latitude_factor**2) * 0.0864
    return (sidereal - np.deg2rad(14.1844)) * days


def mask_surface(mask, disk):
    yy, xx = np.nonzero(mask.pixels)
    lat, lon, mu = to_surface(xx + mask.x, yy + mask.y, disk)
    visible = mu >= MIN_MU
    return lat[visible], lon[visible], len(xx)


def warp_mask(mask, surface, source, target, model):
    lat, lon, size = surface
    days = target.day - source.day
    xx, yy, mu = from_surface(lat, lon + drift(lat, days, model), target)
    valid = mu >= MIN_MU
    if valid.sum() < 8:
        return None
    x = max(0, int(np.floor(xx[valid].min())) - 3)
    y = max(0, int(np.floor(yy[valid].min())) - 3)
    right = min(SIZE, int(np.ceil(xx[valid].max())) + 4)
    bottom = min(SIZE, int(np.ceil(yy[valid].max())) + 4)
    ygrid, xgrid = np.mgrid[y:bottom, x:right]
    lat, lon, target_mu = to_surface(xgrid, ygrid, target)
    xs, ys, source_mu = from_surface(lat, lon - drift(lat, days, model), source)
    pixels = cv2.remap(
        mask.pixels, (xs - mask.x).astype(np.float32), (ys - mask.y).astype(np.float32),
        cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
    )
    pixels[(target_mu < MIN_MU) | (source_mu < MIN_MU)] = 0
    if not pixels.any():
        return None
    return Mask(mask.id, x, y, pixels), valid.sum() / size


def bounds(mask):
    height, width = mask.pixels.shape
    return mask.x, mask.y, mask.x + width, mask.y + height


def mask_scores(source, target, disk):
    x1, y1, x2, y2 = bounds(source)
    tx1, ty1, tx2, ty2 = bounds(target)
    if x2 + TOLERANCE <= tx1 or tx2 + TOLERANCE <= x1:
        return None
    if y2 + TOLERANCE <= ty1 or ty2 + TOLERANCE <= y1:
        return None
    x, y = min(x1, tx1), min(y1, ty1)
    shape = (max(y2, ty2) - y, max(x2, tx2) - x)
    a = np.zeros(shape, np.uint8)
    b = np.zeros(shape, np.uint8)
    a[y1-y:y2-y, x1-x:x2-x] = source.pixels
    b[ty1-y:ty2-y, tx1-x:tx2-x] = target.pixels
    yy, xx = np.ogrid[y:y+shape[0], x:x+shape[1]]
    b[(xx-disk.x)**2 + (yy-disk.y)**2 > disk.r**2 * (1-MIN_MU**2)] = 0
    na, nb = np.count_nonzero(a), np.count_nonzero(b)
    if min(na, nb) < 8:
        return None
    intersection = np.count_nonzero(a & b)
    da = cv2.distanceTransform(1 - a, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    db = cv2.distanceTransform(1 - b, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    cov_a = np.count_nonzero((a != 0) & (db <= TOLERANCE)) / na
    cov_b = np.count_nonzero((b != 0) & (da <= TOLERANCE)) / nb
    return intersection / (na + nb - intersection), cov_a, cov_b, na, nb


def compare(sources, targets, disks, source_splits, target_splits):
    rows, totals = [], Counter()
    for index, (source_name, masks) in enumerate(sources.items(), 1):
        source = disks[source_name]
        prepared = [(mask, mask_surface(mask, source)) for mask in masks]
        for target_name, target_masks in targets.items():
            target = disks[target_name]
            days = target.day - source.day
            if abs(days) > MAX_DAYS:
                continue
            totals[f"{target_splits[target_name]}_observation_pairs_in_window"] += 1
            if not target_masks:
                continue
            for mask, surface in prepared:
                best = {}
                for model in MODELS:
                    result = warp_mask(mask, surface, source, target, model)
                    if result is None:
                        continue
                    warped, visible = result
                    for target_mask in target_masks:
                        scores = mask_scores(warped, target_mask, target)
                        if scores is None:
                            continue
                        iou, cov_a, cov_b, area_a, area_b = scores
                        rank = (min(cov_a, cov_b), iou)
                        if max(cov_a, cov_b) < 0.25 or (target_mask.id in best and
                                best[target_mask.id][0] >= rank):
                            continue
                        best[target_mask.id] = (rank, {
                            "swefil_split": source_splits[source_name], "swefil_observation": source_name,
                            "swefil_mask_id": mask.id, "kaggle_split": target_splits[target_name],
                            "kaggle_observation": target_name, "kaggle_mask_id": target_mask.id,
                            "days": round(days, 5), "rotation": model,
                            "iou": round(iou, 4), "swefil_within_tolerance": round(cov_a, 4),
                            "kaggle_within_tolerance": round(cov_b, 4),
                            "swefil_visible_fraction": round(visible, 4),
                            "warped_swefil_area": area_a, "kaggle_visible_area": area_b,
                        })
                rows.extend(row for _, row in best.values())
        if index % 35 == 0:
            print(f"Compared {index} / {len(sources)} SWEFil observations", flush=True)
    return rows, totals


def export_csv(path, rows):
    if rows:
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataverse", type=Path, default=REPO / "cache/magfilo_2024_v1.0.json")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    release = HERE / "download"
    kaggle = REPO / "MAGFiLO_1.0_Kaggle_2026"
    kaggle_paths = {split: {p.stem: p for p in (kaggle / split / f"{split}_images").glob("*.jpeg")}
                    for split in ("train", "test")}
    swefil_splits = {}
    sources = {}
    skipped = {}
    for split in ("train", "test"):
        groups, skipped[f"swefil_{split}"] = mask_groups(
            read_json(release / f"{split}.json"),
            lambda i: not i["file_name"].endswith("_raw.jpg"),
            lambda a: a["category_id"] in (0, 1, 2),
        )
        assert sources.keys().isdisjoint(groups)
        sources.update(groups)
        swefil_splits.update(dict.fromkeys(groups, split))
    train_masks, skipped["kaggle_train"] = mask_groups(
        read_json(kaggle / "train/MAGFiLO_1.0_Annotations_kaggle2026_train.json"),
        lambda i: observation_name(i["file_name"]) in kaggle_paths["train"],
    )
    test_masks, skipped["kaggle_test"] = mask_groups(
        read_json(args.dataverse),
        lambda i: observation_name(i["file_name"]) in kaggle_paths["test"],
    )
    targets = train_masks | test_masks
    target_splits = {name: split for split, paths in kaggle_paths.items() for name in paths}
    assert train_masks.keys() == kaggle_paths["train"].keys()
    missing_test = sorted(kaggle_paths["test"].keys() - test_masks.keys())
    print(f"Dataverse joined {len(test_masks)} of {len(kaggle_paths['test'])} test observations",
          flush=True)
    print(f"Missing test annotations: {missing_test}", flush=True)

    source_paths = {name: release / "images" / f"{name}.jpg" for name in sources}
    disks, hashes = image_metadata(kaggle_paths["train"] | kaggle_paths["test"] | source_paths)
    image_duplicates = [names for names in hashes.values() if set(names) & sources.keys()
                        and set(names) & target_splits.keys()]
    raw_duplicates = []
    for name in sources:
        pixels = read_image(release / "images" / f"{name}_raw.jpg", scaled=False)
        matches = set(hashes.get(hashlib.sha256(pixels).hexdigest(), ())) & target_splits.keys()
        if matches:
            raw_duplicates.append([name, *sorted(matches)])
    print("Fitted solar limbs and checked image hashes", flush=True)
    rows, totals = compare(sources, targets, disks, swefil_splits, target_splits)
    rows.sort(key=lambda r: (r["kaggle_split"], -min(r["swefil_within_tolerance"],
                                                      r["kaggle_within_tolerance"]), -r["iou"]))
    export_csv(HERE / "mask_candidates.csv", rows)
    observation_rows = []
    for source_name, masks in sources.items():
        neighbors = {split: min(abs(disks[source_name].day - disks[name].day) for name in paths)
                     for split, paths in kaggle_paths.items()}
        observation_rows.append({"swefil_split": swefil_splits[source_name],
                                 "swefil_observation": source_name, "filament_masks": len(masks),
                                 "nearest_kaggle_train_days": round(neighbors["train"], 6),
                                 "nearest_kaggle_test_days": round(neighbors["test"], 6)})
    export_csv(HERE / "observations.csv", observation_rows)
    allowlist = [row for row in observation_rows if row["swefil_split"] == "train"
                 and min(row["nearest_kaggle_train_days"], row["nearest_kaggle_test_days"]) > 90]
    export_csv(HERE / "swefil_train_gap90_allowlist.csv", allowlist)
    summary = {
        "swefil_revision": read_json(release / "download_manifest.json")["revision"],
        "dataverse_sha256": hashlib.sha256(args.dataverse.read_bytes()).hexdigest(),
        "mask_counts": {split: sum(len(masks) for masks in groups.values()) for split, groups in
                        (("swefil_train", {n: sources[n] for n in sources if swefil_splits[n] == "train"}),
                         ("swefil_test", {n: sources[n] for n in sources if swefil_splits[n] == "test"}),
                         ("kaggle_train", train_masks), ("kaggle_test", test_masks))},
        "kaggle_observations": {split: len(paths) for split, paths in kaggle_paths.items()},
        "kaggle_test_with_dataverse_records": len(test_masks),
        "kaggle_test_without_dataverse_records": missing_test,
        "skipped_masks": skipped,
        "identical_observation_ids": sorted(sources.keys() & target_splits.keys()),
        "identical_decoded_processed_jpegs": image_duplicates,
        "identical_decoded_raw_jpegs": raw_duplicates,
        "max_disk_fit_median_residual_pixels_at_1024": max(disk.fit_error for disk in disks.values()),
        "comparison_window_days": MAX_DAYS,
        "minimum_mu": MIN_MU,
        "tolerance_pixels_at_1024": TOLERANCE,
        "models": MODELS,
        "comparisons": totals,
        "exported_mask_pairs": len(rows),
        "swefil_train_gap90_observations": len(allowlist),
        "swefil_train_gap90_masks": sum(row["filament_masks"] for row in allowlist),
    }
    (HERE / "audit_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
