"""Score the active Nightmare pipeline on MAGFiLO's public test-image annotations."""

import argparse
from pathlib import Path
import shutil
import time

import torch

from inference import HERE, NightmarePredictor
from MOAB.routing_backend import sha256
from MOAB.storage import read_json, write_json
from MOAB.validation_report import compact
from pipeline import data
from pipeline.evaluate import METRIC, ground_truth, score

DOI = "10.7910/DVN/J6JNVK"
PUBLIC_FILE = "magfilo_2024_v1.0.json"
ANNOTATIONS = data.TEST_IMAGES.parent / "annotations_dataverse"
OUTPUT = HERE / "SPINE Nightmare" / "test_dataverse"


def store_annotations(paths):
    ANNOTATIONS.mkdir(exist_ok=True)
    source = HERE.parent / "cache" / PUBLIC_FILE
    saved = ANNOTATIONS / PUBLIC_FILE
    if not saved.exists():
        temporary = saved.with_suffix(".tmp")
        shutil.copy2(source, temporary)
        temporary.replace(saved)
    digest = sha256(saved)
    if source.exists() and sha256(source) != digest:
        raise ValueError("The stored Dataverse file differs from the previously downloaded release.")
    release = data.load_coco(saved)
    names = {path.name for path in paths}
    images = [image for image in release["images"] if image["file_name"] in names]
    ids = {image["id"] for image in images}
    matched = {image["file_name"] for image in images}
    masks = [mask for mask in release["annotations"] if mask["image_id"] in ids]
    drawn_ids = {mask["image_id"] for mask in masks}
    drawn = {image["file_name"] for image in images if image["id"] in drawn_ids}
    if len(ids) != len(images) or names != matched or names != drawn:
        raise ValueError(f"Missing valid labeled test observations: {sorted(names-drawn)}")
    if any((i["width"], i["height"]) != (data.IMAGE_SIZE, data.IMAGE_SIZE) for i in images):
        raise ValueError("Dataverse test annotation dimensions disagree with the pipeline.")
    training_names = set(data.drawings_by_file(data.load_coco()))
    if training_names & names:
        raise ValueError("Test filenames overlap MAGFiLO train or validation filenames.")
    subset = dict(release, images=images, annotations=masks)
    write_json(ANNOTATIONS / "test_annotations.json", subset)
    identity = dict(doi=DOI, release_sha256=digest, frames=len(names), annotation_records=len(images),
                    masks=len(masks), matched_by="Exact observation filename and native image dimensions",
                    release_file=PUBLIC_FILE, evaluated_files=sorted(names))
    write_json(ANNOTATIONS / "provenance.json", identity)
    print(f"Dataverse labels ready: {len(names)} test frames, {len(images)} drawings, {len(masks)} masks.", flush=True)
    return subset, identity


def evaluate(limit, output_dir=None):
    paths = data.list_images(data.TEST_IMAGES)
    if len(paths) != 180:
        raise ValueError(f"Expected the 180 MAGFiLO test images, got {len(paths)}.")
    subset, labels = store_annotations(paths)
    config = read_json(HERE / "active_inference.json")
    ranker_dir = HERE / config.get("spine_ranker", config["ranker_run"])
    router_dir = HERE / config["run_dir"]
    predictor = NightmarePredictor()
    checkpoint_paths = [*predictor.standalone.checkpoint_paths.values(),
                        ranker_dir / "ranker.pth", router_dir / "router.pth",
                        HERE / "spine_proposal_run_005/spine_proposal.pth"]
    output = (HERE.parent / "runs/nightmare-experts-40-40-spine-8-48/test_dataverse"
              if config.get("spine_expert_overrides") else OUTPUT)
    if config.get("spine_appearance_normalization"):
        output /= "appearance_normalized"
    destination = output_dir if output_dir is not None else (output if limit is None else output / "smoke")
    paths = paths if limit is None else paths[:limit]
    truth = ground_truth(subset, [path.name for path in paths])
    inputs = dict(annotation_sha256=labels["release_sha256"], active_configuration=config,
                  files={path.name: sha256(path) for path in paths},
                  weights={path.relative_to(HERE).as_posix(): sha256(path) for path in checkpoint_paths})
    if config.get("spine_appearance_normalization"):
        inputs["appearance_recipe_sha256"] = sha256(HERE / "spine_appearance.py")
    manifest = destination / "provenance.json"
    if manifest.exists() and read_json(manifest) != inputs:
        raise ValueError("Cached predictions belong to a different evaluation.")
    write_json(manifest, inputs)
    if not torch.cuda.is_available():
        raise RuntimeError("The local CUDA GPU is required for the scheduled test evaluation.")
    predicted = {}
    start = time.monotonic()
    for index, path in enumerate(paths, 1):
        raw = data.load_gray(path)
        if raw.shape != (data.IMAGE_SIZE, data.IMAGE_SIZE):
            raise ValueError(f"Unexpected test frame shape for {path.name}: {raw.shape}")
        record = destination / "predictions" / f"{path.stem}.json"
        if not record.exists():
            masks = predictor.predict(raw)
            write_json(record, [dict(size=mask["size"], counts=mask["counts"].decode("ascii")) for mask in masks])
        predicted[path.name] = [
            dict(size=mask["size"], counts=mask["counts"].encode("ascii")) for mask in read_json(record)
        ]
        if index == 1 or index % 10 == 0 or index == len(paths):
            print(f"Test full-frame inference {index}/{len(paths)}, {time.monotonic()-start:.0f} s", flush=True)
    result = compact(score(predicted, truth))
    per_frame = {name: compact(score({name: predicted[name]}, {name: drawings}))
                 for name, drawings in truth.items()}
    write_json(destination / "metrics.json",
               dict(metric=METRIC, label_source=DOI, frames=len(truth), full_frame=result, per_frame=per_frame))
    print(f"DATAVERSE TEST PQ {result['pq']:.6f} on {len(truth)} frames", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output-dir", type=Path, help="Directory for this run's predictions and scores")
    args = parser.parse_args()
    evaluate(args.limit, args.output_dir)
