"""Fit the mixture on held-out predictions and generate a verified local submission."""

from itertools import product

import numpy as np
from pycocotools import mask as mask_utils
import torch
from torch import nn
from torch.nn import functional as F

from pipeline import data
from pipeline.annotation_policy import rle
from pipeline.evaluate import METRIC, score
from pipeline.inference_settings import DEFAULT_BRIDGE
from pipeline.metrics import metrics_from_counts
from pipeline.models import BCESoftIoULoss
from pipeline.predict import probability_to_labels
from pipeline.submission import validate_submission, write_submission

from MOAB.routing import COORDS, DrawingTargets, crop, fit_router, tile_scores
from MOAB.segmenters import load_models
from MOAB.storage import read_json, save_torch, write_json


class MaskGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(7, 12, 3, padding=1), nn.SiLU(),
                                    nn.Conv2d(12, 12, 3, dilation=2, padding=2), nn.SiLU(),
                                    nn.Conv2d(12, 3, 1))
        nn.init.zeros_(self.layers[-1].weight)
        with torch.no_grad():
            self.layers[-1].bias.copy_(torch.tensor([1.0, 0.0, 0.0]))

    def forward(self, images, logits):
        probability = logits.sigmoid()
        context = F.interpolate(F.avg_pool2d(probability, 32), size=images.shape[-2:],
                                mode="bilinear", align_corners=False)
        weights = self.layers(torch.cat((images, logits.clamp(-12, 12) / 6, context), dim=1)).softmax(dim=1)
        return (weights * probability).sum(dim=1, keepdim=True)


@torch.inference_mode()
def member_logits(models, patches, device):
    pixels = torch.from_numpy(patches).to(device, dtype=torch.float32).unsqueeze(1).div_(255)
    pixels = pixels.contiguous(memory_format=torch.channels_last)
    with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        outputs = [model(pixels) for model in models]
    primary = [output[0] if isinstance(output, (tuple, list)) else output for output in outputs]
    return pixels, torch.cat(primary, dim=1).float()


@torch.inference_mode()
def three_view_probabilities(models, patches, device, original):
    """Average original, horizontal-flip and vertical-flip probabilities."""
    average = original.clone()
    for flipped, dimension in ((patches[..., ::-1], -1), (patches[:, ::-1, :], -2)):
        _, logits = member_logits(models, np.ascontiguousarray(flipped), device)
        average += logits.sigmoid().flip(dimension)
    return average.div_(3)


def selected_indices(router, threshold, image, device):
    if hasattr(router, 'select_indices'):
        return router.select_indices(image, threshold, device)
    return np.flatnonzero(tile_scores(router, image, device) >= threshold)


def cache_gate_frame(path, name, targets, router, threshold, models, device, settings):
    if path.exists():
        return
    image = data.load_gray(data.TRAIN_IMAGES / name)
    selected = selected_indices(router, threshold, image, device)
    if not len(selected):
        return
    expected = targets.shared_target(name)
    patches = np.stack([crop(image, COORDS[index]) for index in selected])
    masks = np.stack([crop(expected, COORDS[index]) for index in selected])
    logits = np.empty((len(selected), 3, data.TILE_SIZE, data.TILE_SIZE), dtype=np.float16)
    batch_size = settings["batch_size"]
    for offset in range(0, len(patches), batch_size):
        batch = patches[offset:offset + batch_size]
        _, predictions = member_logits(models, batch, device)
        logits[offset:offset + len(batch)] = predictions.clamp(-20, 20).half().cpu().numpy()
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as handle:
        np.savez(handle, images=patches, targets=masks, logits=logits)
    temporary.replace(path)


def fit_gate(run_dir, targets, cohorts, router, threshold, models, device, settings, emit):
    path = run_dir / "gate.pth"
    torch.manual_seed(settings["seed"] + 20)
    gate = MaskGate().to(device, memory_format=torch.channels_last)
    if path.exists():
        gate.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        return gate.eval()
    emit(run_dir, "gate", "started", "Fitting pixelwise weights on held-out segmenter predictions")
    directory = run_dir / "cache" / "gate"
    directory.mkdir(parents=True, exist_ok=True)
    files = []
    for index, name in enumerate(cohorts["gate"]):
        frame_path = directory / f"{index:04d}.npz"
        cache_gate_frame(frame_path, name, targets, router, threshold, models, device, settings)
        if frame_path.exists():
            files.append(frame_path)
    if not files:
        raise ValueError("No routed crops are available to train the gate.")
    optimizer = torch.optim.AdamW(gate.parameters(), lr=.0015)
    objective = BCESoftIoULoss(shared_targets=True)
    rng = np.random.default_rng(settings["seed"] + 20)
    batch_size = settings["batch_size"]
    for epoch in range(1 if settings["smoke"] else 6):
        losses = []
        for index in rng.permutation(len(files)):
            with np.load(files[index]) as cached:
                images, masks, logits = cached["images"], cached["targets"], cached["logits"]
            order = rng.permutation(len(images))
            if settings["smoke"]:
                order = order[:batch_size]
            for offset in range(0, len(order), batch_size):
                selection = order[offset:offset + batch_size]
                pixels = torch.from_numpy(images[selection]).to(device, dtype=torch.float32).unsqueeze(1).div_(255)
                target = torch.from_numpy(masks[selection]).to(device, dtype=torch.float32).unsqueeze(1).div_(100)
                candidates = torch.from_numpy(logits[selection]).to(device, dtype=torch.float32)
                optimizer.zero_grad(set_to_none=True)
                mixed = gate(pixels, candidates)
                loss = objective(torch.logit(mixed, eps=1e-6), target)
                loss.backward()
                optimizer.step()
                losses.append(loss.detach())
        mean = torch.stack(losses).mean().item()
        if not np.isfinite(mean):
            raise RuntimeError("The gate loss became non-finite.")
        print(f"Gate epoch {epoch + 1}: loss {mean:.5f}", flush=True)
    save_torch(path, gate.state_dict())
    emit(run_dir, "gate", "completed", f"Fitted on {len(files)} held-out frames")
    return gate.eval()


@torch.inference_mode()
def predict(image, router, cutoff, models, gate, device, batch_size):
    indices = selected_indices(router, cutoff, image, device)
    total = np.zeros(image.shape, dtype=np.float32)
    votes = np.zeros(image.shape, dtype=np.uint8)
    for offset in range(0, len(indices), batch_size):
        coords = [COORDS[index] for index in indices[offset:offset + batch_size]]
        patches = np.stack([crop(image, coord) for coord in coords])
        pixels, logits = member_logits(models, patches, device)
        probabilities = gate(pixels, logits.clamp(-20, 20))[:, 0].cpu().numpy()
        for coord, probability in zip(coords, probabilities, strict=True):
            crop(total, coord)[:] += probability
            crop(votes, coord)[:] += 1
    np.divide(total, np.maximum(votes, 1), out=total)
    return total, indices


def as_instances(probability, threshold, min_area):
    labels, areas = probability_to_labels(probability, threshold, min_area, bridge=DEFAULT_BRIDGE)
    return [mask_utils.encode(np.asfortranarray(labels == index, dtype=np.uint8))
            for index in range(1, len(areas) + 1)]


def truth_for(targets, files):
    return {
        name: [[rle(annotation, data.IMAGE_SIZE, data.IMAGE_SIZE)
                for annotation in targets.annotations.get(drawing, ())]
               for drawing in targets.drawings[name]]
        for name in files
    }


def evaluate_pixels(predictions, truth):
    shape = [data.IMAGE_SIZE, data.IMAGE_SIZE]
    empty = mask_utils.encode(np.zeros(shape, dtype=np.uint8, order="F"))
    tp = fp = fn = tn = 0
    for name, drawings in truth.items():
        prediction = mask_utils.merge(predictions[name]) if predictions[name] else empty
        prediction_area = int(mask_utils.area(prediction))
        for drawing in drawings:
            actual = mask_utils.merge(drawing) if drawing else empty
            actual_area = int(mask_utils.area(actual))
            intersection = int(mask_utils.area(mask_utils.merge([prediction, actual], intersect=True)))
            tp += intersection
            fp += prediction_area - intersection
            fn += actual_area - intersection
            tn += data.IMAGE_SIZE ** 2 - prediction_area - actual_area + intersection
    return metrics_from_counts(tp, fp, fn, tn)


def run_ensemble(coco, run_dir, cohorts, device, settings, emit):
    result_path = run_dir / "ensemble.json"
    if result_path.exists():
        result = read_json(result_path)
        if not (run_dir / "submission.csv").is_file():
            raise FileNotFoundError(run_dir / "submission.csv")
        return result
    targets = DrawingTargets(coco)
    router, cutoff = fit_router(run_dir, targets, cohorts, settings, device, emit)
    models = load_models(run_dir, device)
    for model in models:
        model.to(memory_format=torch.channels_last)
    gate = fit_gate(run_dir, targets, cohorts, router, cutoff, models, device, settings, emit)
    batch_size = settings["batch_size"]

    def infer(path):
        return predict(data.load_gray(path), router, cutoff, models, gate, device, batch_size)

    emit(run_dir, "calibration", "started", "Tuning mask threshold and minimum area on held-out training files")
    options = list(product((.35, .5, .65), (100, 250, 475)))
    calibration = {option: {} for option in options}
    for name in cohorts["calibration"]:
        probability, _ = infer(data.TRAIN_IMAGES / name)
        for option, predictions in calibration.items():
            predictions[name] = as_instances(probability, *option)
    calibration_truth = truth_for(targets, cohorts["calibration"])
    table = [dict(threshold=threshold, min_area=area, **score(calibration[(threshold, area)], calibration_truth))
             for threshold, area in options]
    winner = max(table, key=lambda row: row["pq"])
    postprocess = dict(threshold=winner["threshold"], min_area=winner["min_area"])
    write_json(run_dir / "postprocess.json", dict(winner=postprocess, sweep=table, metric=METRIC))

    emit(run_dir, "validation", "started", f"Scoring {len(cohorts['val'])} full validation frames")
    val_predictions = {}
    routed = positive = hits = 0
    for name in cohorts["val"]:
        probability, selected = infer(data.TRAIN_IMAGES / name)
        val_predictions[name] = as_instances(probability, **postprocess)
        occupied = targets.occupancy(name)
        positive += int(occupied.sum())
        hits += int(occupied[selected].sum())
        routed += len(selected)
    val_truth = truth_for(targets, cohorts["val"])
    val_instances = score(val_predictions, val_truth)
    validation = dict(instances=val_instances, pixels=evaluate_pixels(val_predictions, val_truth), metric=METRIC,
                      router_recall=hits / positive if positive else None,
                      routed_fraction=routed / (len(COORDS) * len(cohorts["val"])))
    write_json(run_dir / "validation.json", validation)
    emit(run_dir, "validation", "completed",
         f"PQ {val_instances['pq']:.6f}, pixel IoU {validation['pixels']['iou']:.6f}")

    test_paths = data.list_images(data.TEST_IMAGES)
    if settings["smoke"]:
        test_paths = test_paths[:2]
    if not test_paths:
        raise ValueError(f"No test images in {data.TEST_IMAGES}")
    emit(run_dir, "inference", "started", f"Predicting {len(test_paths)} test frames")
    submission = {}
    for path in test_paths:
        probability, _ = infer(path)
        submission[path.stem] = [mask["counts"].decode("ascii") for mask in as_instances(probability, **postprocess)]
    final_path = run_dir / "submission.csv"
    temporary = final_path.with_suffix(".csv.tmp")
    write_submission(submission, temporary)
    verification = validate_submission(temporary, [path.stem for path in test_paths])
    if not verification["rows"] and not settings["smoke"]:
        raise RuntimeError("The ensemble did not predict any test instances.")
    temporary.replace(final_path)
    result = dict(validation=validation, postprocess=postprocess, router_cutoff=cutoff, submission=verification,
                  submission_path=str(final_path))
    write_json(result_path, result)
    emit(run_dir, "inference", "completed", f"Verified {verification['rows']} rows in {final_path}")
    return result
