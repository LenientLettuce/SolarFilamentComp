"""Isolate where input histogram matching affects the active Nightmare pipeline."""

import argparse
import csv
from itertools import permutations, product
import json
import time
from unittest.mock import patch

import numpy as np

from evaluate import (HERE, NIGHTMARE, ROOT, IMAGE_SIZE, NightmarePredictor, histogram_map,
                      load_gray, score, sha256, swefil_frames, write_json)
from MOAB.ensemble import selected_indices
from spine_nightmare import RoutedTiles

STAGES = ("routing", "spine_and_segmentation", "candidate_ranking")
VARIANTS = tuple(product((0, 1), repeat=len(STAGES)))
RUNTIME = HERE / "runtime"


def key(variant):
    return "".join(map(str, variant))


def summarize(records, frames):
    truth = {name: [frames[name][2]] for name in records}
    metrics = {}
    for variant in VARIANTS:
        label = key(variant)
        predicted = {
            name: [dict(size=[IMAGE_SIZE, IMAGE_SIZE], counts=rle.encode("ascii"))
                   for rle in result["predictions"][label]]
            for name, result in records.items()
        }
        metrics[label] = score(predicted, truth)
    pq = {label: row["pq"] for label, row in metrics.items()}
    contributions = {stage: [] for stage in STAGES}
    for order in permutations(range(len(STAGES))):
        variant = [0] * len(STAGES)
        for stage in order:
            before = pq[key(variant)]
            variant[stage] = 1
            contributions[STAGES[stage]].append(pq[key(variant)] - before)
    stages = {}
    for index, stage in enumerate(STAGES):
        alone, removed = [0, 0, 0], [1, 1, 1]
        alone[index], removed[index] = 1, 0
        stages[stage] = dict(
            mapped_alone=pq[key(alone)],
            mapped_alone_delta=pq[key(alone)] - pq["000"],
            reverted_alone=pq[key(removed)],
            reverted_alone_delta=pq[key(removed)] - pq["111"],
            average_contribution=float(np.mean(contributions[stage])),
        )
    return dict(frames=len(records), stages=stages, variants=metrics,
                routing={name: result["routing"] for name, result in records.items()})


def evaluate_frame(model, images, baseline, name):
    indices = [selected_indices(model.router, model.cutoff, image, model.device) for image in images]
    raw_tiles, mapped_tiles = map(set, indices)
    routing = dict(raw_tiles=len(raw_tiles), mapped_tiles=len(mapped_tiles),
                   shared_tiles=len(raw_tiles & mapped_tiles))
    predictions = {}
    for route, segment in product((0, 1), repeat=2):
        with patch.object(model, "router", RoutedTiles(indices[route])):
            maps = model.probability_maps(images[segment])
        for rank in (0, 1):
            ranked = model.ranked_frame(images[rank], maps)
            label = key((route, segment, rank))
            predictions[label] = [mask["counts"].decode("ascii")
                                  for mask, _ in ranked.select(**model.selector)]
            if label in baseline:
                expected = json.loads((baseline[label] / f"{name}.json").read_text(encoding="utf-8"))
                if sorted(predictions[label]) != sorted(expected):
                    raise ValueError(f"Endpoint {label} differs from the original run for {name}")
    return dict(predictions=predictions, routing=routing)


def run(smoke):
    full = RUNTIME / "full"
    output = RUNTIME / ("stage_smoke" if smoke else "stage_full")
    original = json.loads((full / "manifest.json").read_text(encoding="utf-8"))
    active = json.loads((NIGHTMARE / "active_inference.json").read_text(encoding="utf-8"))
    if active != original["active_inference"]:
        raise ValueError("Active inference settings differ from the original comparison")
    weights = json.loads((full / "nightmare_weights.json").read_text(encoding="utf-8"))
    if any(sha256(ROOT / path) != digest for path, digest in weights.items()):
        raise ValueError("Active checkpoints differ from the original comparison")
    frames = swefil_frames()
    if set(frames) != original["frames"].keys():
        raise ValueError("SWEFil observations differ from the original comparison")
    baseline = {label: full / "predictions/nightmare" / mode
                for label, mode in (("000", "raw"), ("111", "mapped"))}
    reference = np.asarray(json.loads((RUNTIME / "magfilo_test_disk_cdf.json").read_text(encoding="utf-8")))
    names = list(frames)[::6]
    if not smoke:
        names += [name for name in frames if name not in set(names)]
    else:
        names = names[:1]
    model = NightmarePredictor(device="cuda").standalone
    records = {}
    start = time.monotonic()
    for index, name in enumerate(names, 1):
        record = output / "frames" / f"{name}.json"
        if record.exists():
            result = json.loads(record.read_text(encoding="utf-8"))
        else:
            raw = load_gray(frames[name][0])
            result = evaluate_frame(model, (raw, histogram_map(raw, reference)), baseline, name)
            write_json(record, result)
        records[name] = result
        print(f"{index}/{len(names)} {name}  {time.monotonic() - start:.1f}s elapsed", flush=True)
        if index == 1 or index % 8 == 0 or index == len(names):
            report = summarize(records, frames)
            write_json(output / "stage_effects.json", report)
            print({stage: round(row["average_contribution"], 6) for stage, row in report["stages"].items()},
                  flush=True)
    with (output / "comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([*STAGES, "pq", "tp", "fp", "fn"])
        for variant, result in report["variants"].items():
            writer.writerow([*("mapped" if value == "1" else "raw" for value in variant),
                             *(result[field] for field in ("pq", "tp", "fp", "fn"))])
    print("Stage ablation complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args().smoke)
