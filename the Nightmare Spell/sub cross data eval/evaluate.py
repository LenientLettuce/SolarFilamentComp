"""Compare frozen solar pipelines on date-separated SWEFil observations."""

import argparse
import csv
import gc
import io
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
NIGHTMARE = HERE.parent
ROOT = NIGHTMARE.parent
YOLO = ROOT / "competition submission/models/abder111-solar-filament-tta"
SWEFIL = ROOT / "transfer_datasets/swefil"
sys.path[:0] = [str(NIGHTMARE), str(ROOT), str(YOLO), str(HERE / "vendor")]
os.environ.setdefault("YOLO_CONFIG_DIR", str(HERE / "runtime/ultralytics"))

import cv2
import numpy as np
from pycocotools import mask as coco_mask
import torch

from MOAB.routing_backend import sha256
from MOAB.storage import write_json
from inference import NightmarePredictor
from pipeline.data import IMAGE_SIZE, TEST_IMAGES, list_images, load_gray
from pipeline.evaluate import METRIC, score
from spine_contrast import DEFAULT_CHECKPOINT, fit_solar_limb

SCALES = (2048, 2560)
MODES = ("raw", "mapped")
DENSITY = 1317 / 180


def swefil_frames():
    with (SWEFIL / "observations.csv").open(newline="", encoding="utf-8") as handle:
        selected = {
            row["swefil_observation"]: row
            for row in csv.DictReader(handle)
            if min(float(row[field]) for field in ("nearest_kaggle_train_days",
                                                    "nearest_kaggle_test_days")) > 90
        }
    frames = {}
    for split in ("train", "test"):
        release = SWEFIL / "download"
        coco = json.loads((release / f"{split}.json").read_text(encoding="utf-8"))
        selected_images = {}
        for image in coco["images"]:
            path = release / image["file_name"]
            if path.stem in selected:
                if (image["height"], image["width"]) != (IMAGE_SIZE, IMAGE_SIZE):
                    raise ValueError(f"Unexpected SWEFil annotation dimensions: {path}")
                if path.stem in frames or selected[path.stem]["swefil_split"] != split:
                    raise ValueError(f"Duplicate or mismatched observation: {path}")
                selected_images[image["id"]] = path.stem
                frames[path.stem] = (path, split, [])
        for ann in coco["annotations"]:
            if ann["image_id"] in selected_images and ann["category_id"] in (0, 1, 2):
                masks = coco_mask.frPyObjects(ann["segmentation"], IMAGE_SIZE, IMAGE_SIZE)
                mask = coco_mask.merge(masks)
                if not int(coco_mask.area(mask)):
                    raise ValueError(f"Empty SWEFil filament annotation {ann['id']}")
                frames[selected_images[ann["image_id"]]][2].append(mask)
    if set(frames) != set(selected):
        raise ValueError(f"Missing SWEFil observations: {sorted(set(selected) - frames.keys())}")
    for name, (path, _, masks) in frames.items():
        if not path.is_file() or len(masks) != int(selected[name]["filament_masks"]):
            raise ValueError(f"SWEFil file or audited annotation count differs: {path}")
    return dict(sorted(frames.items()))


def radial_distance(gray):
    thumb = cv2.resize(gray, (512, 512), interpolation=cv2.INTER_AREA)
    x, y, radius = fit_solar_limb(thumb)
    ys, xs = np.ogrid[:IMAGE_SIZE, :IMAGE_SIZE]
    return np.hypot(ys.astype(np.float32) - (4 * y + 1.5),
                    xs.astype(np.float32) - (4 * x + 1.5)) / (4 * radius)


def disk_cdf(gray, rho):
    hist = np.bincount(gray[rho < 0.97], minlength=256)
    return hist, np.cumsum(hist) / hist.sum()


def histogram_reference(paths):
    total = np.zeros(256, dtype=np.int64)
    for path in paths:
        gray = load_gray(path)
        hist, _ = disk_cdf(gray, radial_distance(gray))
        total += hist
    return np.cumsum(total) / total.sum()


def histogram_map(gray, reference):
    rho = radial_distance(gray)
    _, source = disk_cdf(gray, rho)
    lut = np.searchsorted(reference, source).astype(np.uint8)
    # Preserve the disk boundary and off-disk background.
    weight = np.clip((1 - rho) / 0.03, 0, 1)
    return np.rint(gray + weight * (lut[gray].astype(np.float32) - gray)).astype(np.uint8)


def load_yolo():
    from ultralytics import YOLO as Model
    import filament_tta as tta

    class Settings:
        IOU = 0.0
        MAX_DET = 100

    model = Model(YOLO / "models/yolo26x-seg-solar-filament-2048-1109.pt")

    def predict(image):
        # Use the author's voting and ranking with all eight views of the single model.
        # Fail visibly if a scale cannot run so paired variants have identical settings.
        views = [tta.predict_masks(model, Settings, image, size, k, mirror)
                 for size in SCALES for k, mirror in tta.VIEWS]
        return tta.paint(tta.clusters_of(views), True, *image.shape[:2])

    return predict


def cached_prediction(path, predict):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    result = predict()
    write_json(path, result)
    return result


def score_variants(output, model, frames, cutoff=None):
    summary = {}
    for mode in MODES:
        predictions = {}
        for name in frames:
            path = output / "predictions" / model / mode / f"{name}.json"
            rows = json.loads(path.read_text(encoding="utf-8"))
            if model == "yolo26x":
                rows = [rle for value, rle in rows if value >= cutoff]
            predictions[name] = [dict(size=[IMAGE_SIZE, IMAGE_SIZE], counts=rle.encode("ascii")) for rle in rows]

        truth = {name: [masks] for name, (_, _, masks) in frames.items()}
        per_frame = {name: score({name: predictions[name]}, {name: truth[name]}) for name in frames}
        splits = {split: {name: truth[name] for name, (_, part, _) in frames.items() if part == split}
                  for split in ("train", "test")}
        summary[mode] = dict(pooled=score(predictions, truth),
                             by_split={split: score(predictions, subset) for split, subset in splits.items() if subset},
                             per_frame=per_frame)
        print(f"{model} {mode} PQ {summary[mode]['pooled']['pq']:.6f}", flush=True)
    return summary


def write_comparison(path, summary):
    table = io.StringIO()
    columns = ["pipeline", "input", "pq", "sq", "rq", "tp", "fp", "fn", "frames"]
    writer = csv.DictWriter(table, fieldnames=columns)
    writer.writeheader()
    for model, variants in summary.items():
        for mode in MODES:
            result = variants[mode]
            row = {field: result["pooled"][field] for field in columns[2:-1]}
            writer.writerow(dict(row, pipeline=model, input=mode, frames=len(result["per_frame"])))
    temporary = path.with_suffix(".tmp")
    temporary.write_text(table.getvalue(), encoding="utf-8", newline="")
    temporary.replace(path)


def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this evaluation")
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    output = HERE / "runtime" / args.run
    frames = swefil_frames()
    if args.smoke:
        smoke_names = [next(name for name, (_, part, _) in frames.items() if part == split)
                       for split in ("train", "test")]
        frames = {name: frames[name] for name in smoke_names}
    references = list_images(TEST_IMAGES)
    if len(references) != 180:
        raise ValueError(f"Expected all 180 MAGFiLO test images, got {len(references)}")
    calibration = references[5::10] if not args.smoke else [references[5]]
    manifest = dict(metric=METRIC, yolo_scales=SCALES, yolo_calibration_density=DENSITY,
                    yolo_calibration_images=[path.name for path in calibration],
                    histogram_reference=[path.name for path in references],
                    active_inference=json.loads((NIGHTMARE / "active_inference.json").read_text(encoding="utf-8")),
                    frames={name: dict(path=path.relative_to(ROOT).as_posix(), split=split, instances=len(masks))
                            for name, (path, split, masks) in frames.items()})
    # Compare the JSON form since tuple-valued settings serialize as arrays.
    manifest = json.loads(json.dumps(manifest))
    manifest_path = output / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
        raise ValueError(f"Run settings have changed. Choose a fresh --run name: {output}")
    write_json(manifest_path, manifest)
    hist_path = HERE / "runtime" / "magfilo_test_disk_cdf.json"
    reference = np.asarray(cached_prediction(hist_path, lambda: histogram_reference(references).tolist()))
    print(f"{len(frames)} SWEFil images, {sum(len(item[2]) for item in frames.values())} labels", flush=True)
    summary = {}
    models = ("nightmare", "yolo26x") if args.model == "both" else (args.model,)
    for model in models:
        if model == "nightmare":
            predictor = NightmarePredictor(device="cuda")
            active = manifest["active_inference"]
            checkpoints = [*predictor.standalone.checkpoint_paths.values(), DEFAULT_CHECKPOINT,
                           NIGHTMARE / active["spine_ranker"] / "ranker.pth",
                           NIGHTMARE / active["run_dir"] / "router.pth"]
            cutoff = None
        else:
            predictor = load_yolo()
            checkpoints = [YOLO / "models/yolo26x-seg-solar-filament-2048-1109.pt"]
            values = []
            for index, path in enumerate(calibration, 1):
                record = output / "calibration" / f"{path.stem}.json"
                rows = cached_prediction(record, lambda: predictor(cv2.imread(str(path))))
                values.extend(value for value, _ in rows)
                print(f"YOLO calibration {index}/{len(calibration)} {path.name}", flush=True)
            target = round(DENSITY * len(calibration))
            if len(values) < target:
                raise RuntimeError(f"YOLO yielded {len(values)} candidates for calibration target {target}")
            cutoff = sorted(values, reverse=True)[target - 1]
            print(f"Frozen YOLO ranking cutoff {cutoff:.6f}", flush=True)
        write_json(output / f"{model}_weights.json",
                   {path.relative_to(ROOT).as_posix(): sha256(path) for path in checkpoints})
        start = time.monotonic()
        for index, (name, (path, _, _)) in enumerate(frames.items(), 1):
            gray = load_gray(path)
            if gray.shape != (IMAGE_SIZE, IMAGE_SIZE):
                raise ValueError(f"Unexpected SWEFil image dimensions: {path}")
            for mode in MODES:
                image = histogram_map(gray, reference) if mode == "mapped" else gray
                record = output / "predictions" / model / mode / f"{name}.json"
                if model == "nightmare":
                    rows = cached_prediction(record, lambda: [
                        mask["counts"].decode("ascii") for mask in predictor.predict(image)])
                else:
                    bgr = cv2.imread(str(path)) if mode == "raw" else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
                    rows = cached_prediction(record, lambda: predictor(bgr))
                print(f"{model} {mode} {index}/{len(frames)} {name}  {len(rows)} masks  "
                      f"{time.monotonic() - start:.1f}s elapsed", flush=True)
        summary[model] = score_variants(output, model, frames, cutoff)
        if cutoff is not None:
            summary[model]["cutoff"] = cutoff
        del predictor
        gc.collect()
        torch.cuda.empty_cache()
        write_json(output / "metrics.json", summary)
    write_comparison(output / "comparison.csv", summary)
    print("Evaluation complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--model", choices=("both", "nightmare", "yolo26x"), default="both")
    run(parser.parse_args())
