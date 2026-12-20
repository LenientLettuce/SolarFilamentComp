"""Evaluate Nightmare instance consensus on the MAGFiLO pilot or full test set."""

import argparse
import csv
import time

import numpy as np
from pycocotools import mask as rle
import torch

from evaluate import (
    HERE, IMAGE_SIZE, METRIC, NIGHTMARE, ROOT, TEST_IMAGES, NightmarePredictor,
    cached_prediction, list_images, load_gray, score, sha256, write_json,
)
from MOAB.storage import read_json
from nightmare_view_voting import ANNOTATIONS, VIEWS, ZOOM_TILE, flip, probability_pair, selected_masks
from pipeline.evaluate import encode, ground_truth
from spine_contrast import DEFAULT_CHECKPOINT

OUTPUT = HERE / "runtime/nightmare_consensus_pilot"
FULL_OUTPUT = HERE / "runtime/nightmare_consensus_full"
IMAGE_COUNT = 10
CLUSTER_IOU = 0.4
MIN_AREA = 30
MIN_RETAINED_FRACTION = 0.5
VARIANTS = ("baseline", "four_view_best_mask", "four_view_pixel_vote",
            "eight_view_best_mask", "eight_view_pixel_vote")


def deserialize(counts):
    return {"size": [IMAGE_SIZE, IMAGE_SIZE], "counts": counts.encode("ascii")}


def collect_views(model, gray, include_zoom=True):
    native_views, zoom_views = [], []
    for view in VIEWS:
        image = np.ascontiguousarray(flip(gray, view))
        if include_zoom:
            native, zoom = probability_pair(model, image)
            scales = ((native, native_views), (zoom, zoom_views))
        else:
            scales = ((model.probability_maps(image), native_views),)
        for maps, destination in scales:
            records = []
            for utility, mask in selected_masks(model, image, maps):
                aligned = encode(flip(rle.decode(mask), view)) if any(view) else mask
                records.append((utility, aligned["counts"].decode("ascii")))
            destination.append(records)
    return native_views + zoom_views


def clusters(views):
    """Match up to one mask per view against the strongest unassigned mask."""
    detections = [(view, score, deserialize(counts))
                  for view, records in enumerate(views) for score, counts in records]
    if not detections:
        return []
    sources, confidence, masks = zip(*detections, strict=True)
    sources = np.asarray(sources)
    weights = np.maximum(confidence, 0)
    iou = rle.iou(list(masks), list(masks), [0] * len(masks))
    used = np.zeros(len(masks), dtype=bool)
    groups = []
    for anchor in np.argsort(-np.asarray(confidence), kind="stable"):
        if used[anchor]:
            continue
        used[anchor] = True
        members = [anchor]
        for source in range(len(views)):
            if source == sources[anchor]:
                continue
            eligible = np.flatnonzero(~used & (sources == source) & (iou[anchor] > CLUSTER_IOU))
            if len(eligible):
                best = eligible[iou[anchor, eligible].argmax()]
                used[best] = True
                members.append(best)

        member_weights = weights[members]
        stability = 1.0
        if len(members) > 1:
            pairs = np.triu_indices(len(members), k=1)
            overlaps = iou[np.ix_(members, members)][pairs]
            pair_weights = np.outer(member_weights, member_weights)[pairs]
            stability = np.average(overlaps, weights=pair_weights) if pair_weights.any() else overlaps.mean()
        ranking = float(member_weights.sum() / len(views) * stability)
        groups.append((ranking, [masks[index] for index in members], member_weights))
    return sorted(groups, key=lambda group: -group[0])


def voted_mask(masks, weights):
    if len(masks) == 1:
        return rle.decode(masks[0]).astype(bool)
    x, y, w, h = np.asarray(rle.toBbox(masks), dtype=int).T
    region = np.s_[y.min():(y + h).max(), x.min():(x + w).max()]
    votes = np.zeros((region[0].stop - region[0].start, region[1].stop - region[1].start))
    if not weights.any():
        weights = np.ones(len(masks))
    for mask, weight in zip(masks, weights, strict=True):
        votes += weight * rle.decode(mask)[region]
    result = np.zeros(masks[0]["size"], dtype=bool)
    result[region] = votes >= 0.5 * weights.sum()
    return result


def paint(groups, vote):
    """Keep nonoverlapping instances in descending consensus-score order."""
    taken = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=bool)
    rows = []
    for rank, masks, weights in groups:
        original = voted_mask(masks, weights) if vote else rle.decode(masks[0]).astype(bool)
        clipped = original & ~taken
        area = np.count_nonzero(clipped)
        if area < MIN_AREA or area < MIN_RETAINED_FRACTION * np.count_nonzero(original):
            continue
        taken |= clipped
        rows.append((rank, encode(clipped)["counts"].decode("ascii")))
    return rows


def matched_budget(records, budget):
    items = [(rank, name, counts) for name, rows in records.items() for rank, counts in rows]
    if len(items) < budget:
        raise ValueError(f"Only {len(items)} candidates for a budget of {budget}")
    result = {name: [] for name in records}
    for _, name, counts in sorted(items, key=lambda row: -row[0])[:budget]:
        result[name].append(deserialize(counts))
    return result


def pooled_results(records, truth, elapsed, output, variants):
    baseline = {name: [deserialize(counts) for _, counts in views[0]]
                for name, views in records.items()}
    budget = sum(map(len, baseline.values()))
    predictions = {"baseline": baseline}
    for n_views, prefix in ((4, "four"), (8, "eight")):
        methods = [(f"{prefix}_view_{name}", vote) for name, vote in
                   (("best_mask", False), ("pixel_vote", True)) if f"{prefix}_view_{name}" in variants]
        if methods:
            groups = {name: clusters(views[:n_views]) for name, views in records.items()}
            for variant, vote in methods:
                predictions[variant] = matched_budget(
                    {name: paint(frame_groups, vote) for name, frame_groups in groups.items()}, budget)

    summary = {}
    for variant in variants:
        masks = predictions[variant]
        pooled = score(masks, truth)
        summary[variant] = dict(
            pooled=pooled,
            per_image={name: score(masks, {name: truth[name]}) for name in masks},
            counts_by_image={name: len(rows) for name, rows in masks.items()},
        )
    write_json(output / "results.json", dict(metric=METRIC, prediction_budget=budget, elapsed_seconds=elapsed,
                                            variants=summary))
    columns = ("pq", "sq", "rq", "tp", "fp", "fn")
    baseline_pq = summary["baseline"]["pooled"]["pq"]
    with (output / "comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("variant", *columns, "delta_pq", "predictions"))
        for name, result in summary.items():
            pooled = result["pooled"]
            writer.writerow((name, *(pooled[key] for key in columns), pooled["pq"] - baseline_pq, budget))
            print(f"{name}: PQ {pooled['pq']:.6f} ({pooled['pq'] - baseline_pq:+.6f})", flush=True)


def run(full=False):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Nightmare inference")
    paths = list_images(TEST_IMAGES)
    if len(paths) != 180:
        raise ValueError(f"Expected 180 MAGFiLO test images, found {len(paths)}")
    if not full:
        paths = [paths[(2 * i + 1) * len(paths) // (2 * IMAGE_COUNT)] for i in range(IMAGE_COUNT)]
    output = FULL_OUTPUT if full else OUTPUT
    variants = ("baseline", "four_view_pixel_vote") if full else VARIANTS
    view_count = 4 if full else 8
    print(f"{len(paths)} MAGFiLO images, variants: {', '.join(variants)}", flush=True)
    start = time.monotonic()
    truth = ground_truth(read_json(ANNOTATIONS), [path.name for path in paths])
    model = NightmarePredictor(device="cuda").standalone
    active = read_json(NIGHTMARE / "active_inference.json")
    weights = [*model.checkpoint_paths.values(), DEFAULT_CHECKPOINT,
               NIGHTMARE / active["spine_ranker"] / "ranker.pth",
               NIGHTMARE / active["run_dir"] / "router.pth"]
    sources = [NIGHTMARE / name for name in ("inference.py", "spine_nightmare.py", "spine_contrast.py",
                                            "spine_appearance.py")]
    sources.append(HERE / "nightmare_view_voting.py")
    manifest = dict(images={path.name: sha256(path) for path in paths},
                    active=active, annotations=sha256(ANNOTATIONS), zoom_tile=ZOOM_TILE,
                    weights={p.relative_to(ROOT).as_posix(): sha256(p) for p in weights},
                    code={p.name: sha256(p) for p in sources})
    manifest_path = output / "manifest.json"
    pilot_manifest_path = OUTPUT / "manifest.json"
    pilot_images = {}
    if full and pilot_manifest_path.exists():
        pilot_manifest = read_json(pilot_manifest_path)
        pilot_hashes = pilot_manifest.pop("images")
        if pilot_manifest == {key: value for key, value in manifest.items() if key != "images"}:
            pilot_images = pilot_hashes
    if full:
        manifest["view_count"] = view_count
        manifest["variants"] = list(variants)
        manifest["runner"] = sha256(HERE / "nightmare_consensus_pilot.py")
    if manifest_path.exists() and read_json(manifest_path) != manifest:
        raise ValueError("The cached views use different models, code, or inputs")
    write_json(manifest_path, manifest)

    records = {}
    for index, path in enumerate(paths, 1):
        cache = output / "views" / f"{path.stem}.json"
        pilot_cache = OUTPUT / "views" / cache.name
        if (not cache.exists() and pilot_images.get(path.name) == manifest["images"][path.name]
                and pilot_cache.is_file()):
            pilot_views = read_json(pilot_cache)
            if len(pilot_views) == 8:
                write_json(cache, pilot_views[:view_count])
        views = cached_prediction(cache, lambda: collect_views(model, load_gray(path), include_zoom=not full))
        if len(views) != view_count:
            raise ValueError(f"Expected {view_count} cached views for {path.name}, got {len(views)}")
        records[path.name] = views
        print(f"{index}/{len(paths)} {path.name}: {[len(view) for view in views]} masks "
              f"({time.monotonic() - start:.1f}s)", flush=True)
    pooled_results(records, truth, time.monotonic() - start, output, variants)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Run the four-view winner on all 180 test images")
    run(full=parser.parse_args().full)
