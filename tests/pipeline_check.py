"""Small synthetic checks: training, component selection, averaging, stitching, RLE/PQ/CSV.

    python tests/pipeline_check.py
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from PIL import Image

from pipeline.bce_targets import DisputedBCETileDataset
from pipeline.cache import CachedFilamentTileDataset, default_cache_path, sample_ids_for_source_images
from pipeline import data, evaluate, predict, train
from pipeline.components import intensity_connected_labels, largest_component_ids, select_component_mask
from pipeline.evaluate import encode, score
from pipeline.models import BCEDiceLoss, UNet, UNet3PlusLoss, load_checkpoint
from pipeline.predict import predict_probability, probability_to_instances, selected_tile_coords
from pipeline.submission import counts_to_mask, mask_to_counts, validate_submission, write_submission


class Echo(nn.Module):
    """Fake model whose sigmoid output equals its input, so stitching must return the image."""

    def forward(self, x):
        return torch.logit(x.clamp(1e-6, 1 - 1e-6))


def check_rle_orientation():
    mask = np.zeros((2048, 2048), dtype=bool)
    mask[10:20, 100:400] = True  # wide, not tall: a transposed decode would differ
    assert np.array_equal(counts_to_mask(mask_to_counts(mask)), mask)


def check_stitching():
    rng = np.random.default_rng(0)
    # Non-multiple dimensions exercise the flush-to-border tiles as well.
    image = rng.integers(0, 256, (531, 601), dtype=np.uint8)
    for stride in (256, 192, 128):
        prob = predict_probability(Echo(), image, stride=stride, candidate_mask=np.ones_like(image, dtype=bool))
        assert np.abs(prob - image / 255.0).max() < 1e-4, f"stitching broken at stride {stride}"


def check_components():
    candidate = np.zeros((380, 800), dtype=bool)
    candidate[10, 10:312] = True       # x span 301: reject
    candidate[20:322, 400] = True      # y span 301: reject
    candidate[340, 10:311] = True      # x span exactly 300: keep
    candidate[np.arange(20, 271), np.arange(500, 751)] = True  # diagonal: max span 250, not Euclidean
    labels, areas, spans = intensity_connected_labels(candidate, np.full(candidate.shape, 100, np.uint8), 8)
    keep = largest_component_ids(areas, spans, top_percent=100)
    assert labels[10, 10] not in keep and labels[20, 400] not in keep
    assert labels[340, 10] in keep and labels[20, 500] in keep
    assert spans[labels[20, 500] - 1] == 250
    # Top percentage is by eligible count after rejection, not by pixel area.
    areas = np.arange(10, 110)
    assert largest_component_ids(areas, np.zeros(100, dtype=int)).tolist() == [100, 99]
    spans = np.r_[np.zeros(33, dtype=int), np.full(67, 301)]
    assert largest_component_ids(areas, spans).tolist() == [33]
    assert largest_component_ids([], []).size == 0
    labels, _, _ = intensity_connected_labels(np.ones((1, 3), bool), np.array([[100, 108, 117]], np.uint8), 8)
    assert labels[0, 0] == labels[0, 1] != labels[0, 2]


def check_selected_tiles_and_three_predictions():
    class SpatialModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.seen = []

        def forward(self, x):
            assert not self.training
            assert x.shape == (1, 1, 256, 256)
            self.seen.append(x.clone())
            ry = torch.linspace(0, 1, 256).view(1, 1, 256, 1)
            rx = torch.linspace(0, 1, 256).view(1, 1, 1, 256)
            return torch.logit(0.2 + 0.3 * x + 0.2 * rx + 0.1 * ry)

    image = np.random.default_rng(1).integers(0, 256, (512, 512), dtype=np.uint8)
    candidate = np.zeros_like(image, dtype=bool)
    candidate[20:30, 270:280] = True
    candidate[40:50, 300:310] = True  # same tile: no duplicate model inputs
    assert selected_tile_coords(candidate) == [(0, 256)]
    model = SpatialModel()
    prob = predict_probability(model, image, candidate_mask=candidate, inference_mode="grid")
    assert len(model.seen) == 3
    pixels = torch.tensor(image[:256, 256:], dtype=torch.float32)[None, None] / 255
    assert torch.equal(model.seen[0], pixels)
    assert torch.equal(model.seen[1], pixels.flip(-1))
    assert torch.equal(model.seen[2], pixels.flip(-2))
    reference = SpatialModel().eval()
    expected = (reference(pixels).sigmoid()
                + reference(pixels.flip(-1)).sigmoid().flip(-1)
                + reference(pixels.flip(-2)).sigmoid().flip(-2)) / 3
    assert np.allclose(prob[:256, 256:], expected[0, 0].numpy(), atol=1e-6)
    assert not prob[256:, :].any() and not prob[:, :256].any()
    assert np.isfinite(prob).all()
    # A component straddling both grid lines selects all four tiles.
    candidate[:] = False
    candidate[255:257, 255:257] = True
    assert len(selected_tile_coords(candidate)) == 4


def check_empty_selection():
    class NeverCalled(nn.Module):
        def forward(self, x):
            raise AssertionError("empty selection must skip the model")

    for value in (0, 128):
        prob = predict_probability(NeverCalled(), np.full((512, 512), value, np.uint8))
        assert not prob.any() and np.isfinite(prob).all()


def check_clahe_selection_and_submission():
    # One synthetic native-size image; the fake model sees only selected 256 tiles.
    image = np.zeros((2048, 2048), dtype=np.uint8)
    cv2.circle(image, (1024, 1024), 900, 180, -1)
    cv2.line(image, (900, 900), (980, 920), 30, 5)
    candidate = select_component_mask(image)
    coords = selected_tile_coords(candidate)
    assert 0 < len(coords) < 64
    prob = predict_probability(Echo(), image, candidate_mask=candidate, inference_mode="grid")
    expected = np.zeros_like(prob)
    for y, x in coords:
        expected[y:y + 256, x:x + 256] = image[y:y + 256, x:x + 256] / 255
    assert np.allclose(prob, expected, atol=1e-5)
    masks = probability_to_instances(prob, 0.5, min_area=8)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "submission.csv"
        rows = write_submission({"dummy": [mask_to_counts(mask) for mask in masks]}, path)
        assert rows > 0 and validate_submission(path, ["dummy"])["rows"] == rows


def check_small_training():
    """One optimizer step and one validation batch on two generated 512px images."""
    opened = []

    def make_dataset(*args, **kwargs):
        dataset = CachedFilamentTileDataset(*args, **kwargs)
        opened.append(dataset)  # keep readers alive to verify explicit cleanup
        return dataset

    def make_disputed_dataset(*args, **kwargs):
        dataset = DisputedBCETileDataset(*args, **kwargs)
        opened.append(dataset)
        return dataset

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        images = root / "images"
        images.mkdir()
        coco = {"images": [], "annotations": []}
        for i, name in enumerate(("train.png", "val.png"), start=1):
            Image.fromarray(np.full((512, 512), 120, np.uint8)).save(images / name)
            coco["images"].append({"id": i, "file_name": name, "height": 512, "width": 512})
            coco["annotations"].append({"id": i, "image_id": i, "segmentation": [[250, 20, 270, 20, 270, 35, 250, 35]]})
        annotations = root / "annotations.json"
        annotations.write_text(json.dumps(coco))
        split = {"train": ["train.png"], "val": ["val.png"]}
        with patch("torch.cuda.is_available", return_value=False), \
             patch("torch.cuda.device_count", return_value=0), \
             patch.object(train, "CachedFilamentTileDataset", side_effect=make_dataset), \
             patch.object(train, "DisputedBCETileDataset", side_effect=make_disputed_dataset), \
             patch.multiple(train, ANNOTATION_PATH=annotations, TRAIN_IMAGES=images,
                            load_coco=lambda: coco, load_or_make_split=lambda _: split):
            best = train.main(["--out-dir", str(root / "run"), "--cache-dir", str(root / "cache"),
                               "--epochs", "1", "--batch-size", "2", "--base-ch", "2", "--cat-ch", "2", "--levels", "4", "--max-batches", "1"])
        checkpoint = torch.load(best, map_location="cpu", weights_only=False)
        assert checkpoint["tile_size"] == 256 and checkpoint["neg_ratio"] == 0
        assert checkpoint["tile_augmentation"] == "half"
        assert checkpoint["fusion_order"] == "project_first"
        restored, _ = load_checkpoint(best)
        assert restored.fusion_order == "project_first"
        assert np.isfinite(checkpoint["val_iou"]) and "val_dice" not in checkpoint
        assert checkpoint['checkpoint_selection_metric'] == train.CHECKPOINT_SELECTION_METRIC
        assert len(opened) == 2 and all(dataset._connection is None for dataset in opened)
        cache = Path(checkpoint['cache_path'])
        assert cache != default_cache_path(root / "cache", annotations, tile_size=512)
        assert len(sample_ids_for_source_images(cache, [1])) == 5  # grid plus one containing crop
        ids = train.tile_sample_ids(cache, [1], 0, np.random.default_rng(0))
        assert len(ids) == 3
        dataset = CachedFilamentTileDataset(cache, ids)
        try:
            for tile, mask in dataset:
                assert tile.shape == mask.shape == (1, 256, 256) and mask.any()
        finally:
            dataset.close()


def check_data_fraction():
    items = [f"image_{i:03d}.jpeg" for i in range(100)]
    assert data.fraction_subset(items, 0) == []
    assert data.fraction_subset(items, 1) == items
    assert len(data.fraction_subset(items, 0.25)) == 25
    assert len(data.fraction_subset(items, 0.0001)) == 1
    assert data.fraction_subset([], 0.5) == []
    assert data.fraction_subset(items, 0.25) == data.fraction_subset(items[::-1], 0.25)
    assert set(data.fraction_subset(items, 0.25)) <= set(data.fraction_subset(items, 0.5))
    assert data.fraction_subset(items, 0.25, 1) != data.fraction_subset(items, 0.25, 2)
    for value in (-0.1, 1.1, float("nan"), float("inf")):
        try:
            data.data_fraction(value)
        except ValueError:
            pass
        else:
            raise AssertionError(f"invalid fraction accepted: {value}")
    assert train.parse_args([]).max_val_tiles is None


def check_compiled_checkpoint():
    """Compiled training updates real weights; wrapped saves load in eager inference."""
    torch.manual_seed(42)
    raw = UNet(base_ch=2).to(memory_format=torch.channels_last)
    before = raw.final_conv.weight.detach().clone()
    # The eager backend exercises graph capture and the actual compilation
    # wrapper on CPU without requiring a GPU compiler in the synthetic checks.
    compiled = torch.compile(raw, backend="eager")
    images = torch.rand(2, 1, 32, 32)
    masks = (images > 0.5).float()
    optimizer = torch.optim.Adam(raw.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    loss, _ = train.run_epoch(compiled, [(images, masks)], BCEDiceLoss(),
                              torch.device("cpu"), optimizer, scaler)
    assert np.isfinite(loss) and not torch.equal(before, raw.final_conv.weight)
    raw.eval()
    with torch.no_grad():
        expected = raw(images)
    with patch("torch.cuda.is_available", return_value=False):
        parallel = nn.DataParallel(compiled)
    with tempfile.TemporaryDirectory() as tmp:
        for name, wrapped in (("compiled", compiled), ("parallel_compiled", parallel)):
            path = Path(tmp) / f"{name}.pth"
            train.save_checkpoint(path, wrapped, 1, 2, extra={"compiled": True, "fused_adam": False})
            # Inference must not invoke the compiler when reading these weights.
            with patch("torch.compile", side_effect=AssertionError("checkpoint load compiled a model")):
                restored, checkpoint = load_checkpoint(path)
            assert checkpoint["compiled"] is True
            assert not any(k.startswith(("_orig_mod.", "module.")) for k in checkpoint["model_state_dict"])
            with torch.no_grad():
                torch.testing.assert_close(restored(images), expected)


def check_optimization_requirements():
    """Unsupported requests fail with instructions before any data is processed."""
    eager = train.parse_args([])
    assert not eager.compile and not eager.fused_adam
    compiled = train.parse_args(["--compile", "--fused-adam", "--compile-mode", "default"])
    assert compiled.compile and compiled.fused_adam
    with patch.dict("sys.modules", {"triton": None}):
        try:
            train.check_optimization_support(compiled, torch.device("cuda"))
        except RuntimeError as exc:
            assert "Triton" in str(exc) and "--no-compile" in str(exc)
        else:
            raise AssertionError("missing Triton was not detected")
    try:
        train.check_optimization_support(compiled, torch.device("cpu"))
    except RuntimeError as exc:
        assert "--no-fused-adam" in str(exc)
    else:
        raise AssertionError("unsupported CPU fused-Adam request was accepted")


def check_ddp_training():
    """Two real worker processes train and save one ordinary inference checkpoint."""
    with tempfile.TemporaryDirectory(prefix="solar_ddp_check_") as tmp:
        root = Path(tmp)
        images = root / "train" / "train_images"
        images.mkdir(parents=True)
        coco = {"images": [], "annotations": []}
        split = {"train": [], "val": []}
        for i in range(8):
            name = f"{i}.png"
            Image.fromarray(np.full((256, 256), 120 + i, np.uint8)).save(images / name)
            coco["images"].append(dict(id=i, file_name=name, width=256, height=256))
            coco["annotations"].append(dict(id=i, image_id=i, segmentation=[[10, 10, 40, 10, 40, 20, 10, 20]]))
            split["train" if i < 5 else "val"].append(name)
        (root / "train" / "MAGFiLO_1.0_Annotations_kaggle2026_train.json").write_text(json.dumps(coco))
        split_path = root / "split.json"
        split_path.write_text(json.dumps(split))
        with patch.dict(os.environ, {"FILAMENT_DATA_ROOT": str(root), "CUDA_VISIBLE_DEVICES": "-1"}), \
             patch("torch.cuda.is_available", return_value=False):
            best = train.launch_training([
                "--ddp", "--ddp-backend", "gloo", "--out-dir", str(root / "run"),
                "--cache-dir", str(root / "cache"), "--split-path", str(split_path),
                "--epochs", "2", "--batch-size", "4", "--base-ch", "2", "--cat-ch", "2", "--levels", "4",
            ], processes=2)
        assert best.is_file()
        restored, checkpoint = load_checkpoint(root / "run" / "last_model.pth")
        assert checkpoint["ddp"] and checkpoint["world_size"] == 2 and checkpoint["ddp_backend"] == "gloo"
        assert checkpoint["sampler_padding"] == 1 and checkpoint["epoch"] == 2
        assert not any(k.startswith(("module.", "_orig_mod.")) for k in checkpoint["model_state_dict"])
        assert len((root / "run" / "training_history.csv").read_text().splitlines()) == 3
        assert '"built_sources": 8' in (root / "run" / "ddp_rank0.log").read_text()
        assert '"built_sources"' not in (root / "run" / "ddp_rank1.log").read_text()
        ids = train.tile_sample_ids(checkpoint["cache_path"], ["5", "6", "7"], 0, np.random.default_rng(42))
        dataset = CachedFilamentTileDataset(checkpoint["cache_path"], ids)
        try:
            _, iou = train.run_epoch(restored, torch.utils.data.DataLoader(dataset, batch_size=4),
                                       UNet3PlusLoss(), torch.device("cpu"))
            assert abs(iou - checkpoint["val_iou"]) < 1e-6
        finally:
            dataset.close()


def _compiled_ddp_worker(rank, store, output):
    """Spawn target: graph capture must preserve DDP's gradient synchronization."""
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method="file:///" + Path(store).resolve().as_posix().lstrip("/"),
                            rank=rank, world_size=2, timeout=timedelta(seconds=60))
    try:
        torch.manual_seed(42)
        raw = UNet(base_ch=2)
        model = torch.compile(nn.parallel.DistributedDataParallel(raw), backend="eager")
        optimizer = torch.optim.Adam(raw.parameters(), lr=1e-3)
        scaler = torch.amp.GradScaler("cpu", enabled=False)
        torch.manual_seed(123 + rank)
        images = torch.rand(2, 1, 32, 32)
        masks = (images > 0.5).float()
        for _ in range(2):
            loss, _ = train.run_epoch(model, [(images, masks)], BCEDiceLoss(), torch.device("cpu"),
                                      optimizer, scaler, distributed=True, progress=False)
            assert np.isfinite(loss)
        weights = torch.cat([p.detach().flatten() for p in raw.parameters()])
        gathered = [torch.empty_like(weights) for _ in range(2)]
        dist.all_gather(gathered, weights)
        torch.testing.assert_close(gathered[0], gathered[1], rtol=0, atol=0)
        if rank == 0:
            train.save_checkpoint(output, model, 2, 2, extra={"ddp": True, "compiled": True})
    finally:
        dist.destroy_process_group()


def check_compiled_ddp():
    with tempfile.TemporaryDirectory(prefix="solar_compiled_ddp_") as tmp:
        output = Path(tmp) / "model.pth"
        torch.multiprocessing.spawn(_compiled_ddp_worker,
                                     args=(str(Path(tmp) / "store"), str(output)), nprocs=2, join=True)
        _, checkpoint = load_checkpoint(output)
        assert checkpoint["compiled"] and checkpoint["ddp"]


def check_ddp_worker_failure():
    """A bad rank must stop its waiting peer rather than leave a hanging job."""
    workers = []
    popen = train.subprocess.Popen

    def start_worker(command, **kwargs):
        command = list(command)
        if kwargs["env"]["RANK"] == "1":
            command[command.index("--batch-size") + 1] = "3"  # invalid for world size two
        worker = popen(command, **kwargs)
        workers.append(worker)
        return worker

    with tempfile.TemporaryDirectory(prefix="solar_ddp_failure_") as tmp:
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "-1"}), \
             patch("torch.cuda.is_available", return_value=False), \
             patch.object(train.subprocess, "Popen", side_effect=start_worker):
            try:
                train.launch_training(["--ddp", "--batch-size", "4", "--out-dir", tmp], processes=2)
            except RuntimeError as exc:
                assert "rank 1" in str(exc) and "divisible" in str(exc)
            else:
                raise AssertionError("worker failure was ignored")
        assert len(workers) == 2 and all(worker.poll() is not None for worker in workers)


def check_zero_fraction():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        with patch.object(train, "load_coco", side_effect=AssertionError("zero run loaded annotations")):
            assert train.main(["--data-fraction", "0", "--out-dir", str(root / "run"),
                               "--cache-dir", str(root / "cache"), "--compile", "--fused-adam", "--ddp"]) is None
        for module in (evaluate, predict):
            with patch.object(module, "load_checkpoint", side_effect=AssertionError("zero run loaded checkpoint")):
                module.main(["--data-fraction", "0", "--checkpoint", str(root / "absent.pth")])
        assert list(root.iterdir()) == []


def check_fraction_training_cache():
    """Only selected images exist: touching the rest would fail immediately."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        images = root / "images"
        images.mkdir()
        split = {"train": ["train0.png", "train1.png"], "val": ["val0.png", "val1.png"]}
        selected = {key: data.fraction_subset(files, 0.5, 17) for key, files in split.items()}
        chosen = set(selected["train"] + selected["val"])
        coco = {"images": [], "annotations": []}
        for i, name in enumerate(split["train"] + split["val"], 1):
            coco["images"].append({"id": i, "file_name": name, "height": 256, "width": 256})
            coco["annotations"].append({"id": i, "image_id": i, "segmentation": [[10, 10, 20, 10, 20, 20, 10, 20]]})
            if name in chosen:
                Image.fromarray(np.full((256, 256), 120, np.uint8)).save(images / name)
        annotations = root / "annotations.json"
        annotations.write_text(json.dumps(coco))
        with patch("torch.cuda.is_available", return_value=False), \
             patch("torch.cuda.device_count", return_value=0), \
             patch.multiple(train, ANNOTATION_PATH=annotations, TRAIN_IMAGES=images,
                            load_coco=lambda: coco, load_or_make_split=lambda _: split), \
             patch.object(train, "run_epoch", return_value=dict(loss=0.1, iou=1/9,
                                                              precision=0.3, recall=0.4, false_positive_rate=0.1,
                                                              time_budget_reached=False)):
            best = train.main(["--out-dir", str(root / "run"), "--cache-dir", str(root / "cache"),
                               "--epochs", "1", "--base-ch", "2", "--data-fraction", "0.5", "--seed", "17"])
        checkpoint = torch.load(best, map_location="cpu", weights_only=False)
        assert checkpoint["data_fraction"] == 0.5 and checkpoint["seed"] == 17
        assert checkpoint["split"] == selected
        cache = Path(checkpoint['cache_path'])
        for item in coco["images"]:
            assert bool(sample_ids_for_source_images(cache, [item["id"]])) == (item["file_name"] in chosen)


def check_saved_inference_settings():
    """A one-image dummy validation sweep saves settings reused by submission."""
    prob = np.zeros((2048, 2048), np.float32)
    prob[100:110, 100:200] = 0.9
    validation_files = [f"val{i}.jpeg" for i in range(4)]
    selected_val = data.fraction_subset(validation_files, 0.25, 17)
    gt = {selected_val[0]: [[encode(prob > 0.5)]]}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        with patch("torch.cuda.is_available", return_value=False), \
             patch.multiple(evaluate, load_checkpoint=lambda *_: (Echo(), {}), load_coco=lambda: {},
                            load_or_make_split=lambda _: {"val": validation_files},
                            ground_truth=lambda *_: gt, load_gray=lambda _: np.zeros_like(prob, np.uint8)), \
             patch.object(evaluate, "predict_probability", return_value=(prob, [])) as validation_predict, \
             patch("pipeline.report.load_gray", return_value=np.zeros_like(prob, np.uint8)):
            evaluate.main(["--checkpoint", str(root / "dummy.pth"), "--thresholds", "0.5",
                           "--min-areas", "8", "--close-px", "0", "--stride", "128",
                           "--data-fraction", "0.25", "--seed", "17"])
        settings_path = root / "best_postprocess.json"
        settings = json.loads(settings_path.read_text())
        assert settings["val_pq"] == 1.0
        assert settings["data_fraction"] == 0.25 and settings["seed"] == 17 and settings["val_files"] == 1
        assert settings["tile_size"] == 256 and settings["tta"] is True
        assert settings["inference_mode"] == "seeded" and settings["seed_budget"] == 32
        assert settings["component_filter"]["max_span"] == 300
        assert settings['component_selection'] == dict(enabled=True, min_area=100, neighbor_gap=12)
        assert 'enabled' in settings['bridge'] and settings['inference_schema_version'] == 3
        assert settings['adaptive'] is None and settings['small_mask'] is None
        assert validation_predict.call_args.kwargs["stride"] == 128
        assert validation_predict.call_args.kwargs["tta"] is True
        assert not validation_predict.call_args.kwargs["candidate_mask"].any()
        test_paths = [Path(f"test{i}.jpeg") for i in range(10)]
        with patch("torch.cuda.is_available", return_value=False), \
             patch.multiple(predict, load_checkpoint=lambda *_: (Echo(), {}),
                            list_images=lambda _: test_paths), \
             patch.object(predict, "predict_counts", return_value={}) as submission_predict:
            predict.main(["--checkpoint", str(root / "dummy.pth"), "--postprocess", str(settings_path),
                          "--out", str(root / "submission.csv"), "--data-fraction", "0.2", "--seed", "17"])
        arguments = submission_predict.call_args.args
        assert arguments[1] == data.fraction_subset(test_paths, 0.2, 17)
        assert arguments[4:6] == (128, True)
        assert arguments[6] == settings["component_filter"]
        assert submission_predict.call_args.kwargs["inference_mode"] == settings["inference_mode"]
        assert submission_predict.call_args.kwargs["seed_budget"] == settings["seed_budget"]
        assert submission_predict.call_args.kwargs['component_selection'] == settings['component_selection']
        assert submission_predict.call_args.args[3]['bridge'] == settings['bridge']
        assert submission_predict.call_args.kwargs['batch_size'] == settings['batch_size']


def check_instances():
    prob = np.zeros((2048, 2048), dtype=np.float32)
    prob[100:110, 100:200] = 0.9   # 1000 px filament
    prob[500:503, 500:503] = 0.9   # 9 px speck
    assert len(probability_to_instances(prob, 0.5, min_area=0)) == 2
    assert len(probability_to_instances(prob, 0.5, min_area=50)) == 1


def check_pq():
    a = np.zeros((2048, 2048), dtype=bool); a[0:50, 0:50] = True
    b = np.zeros((2048, 2048), dtype=bool); b[300:320, 300:400] = True
    gt = {"img": [[encode(a), encode(b)]]}
    assert score({"img": [encode(a), encode(b)]}, gt)["pq"] == 1.0
    empty = score({}, gt)
    assert empty["pq"] == 0.0 and empty["fn"] == 2
    half = np.zeros_like(a); half[0:50, 0:20] = True  # IoU 0.4: below threshold -> FP + FN
    r = score({"img": [encode(half), encode(b)]}, gt)
    assert (r["tp"], r["fp"], r["fn"]) == (1, 1, 1) and abs(r["pq"] - 1 / 2) < 1e-9


def check_submission():
    mask = np.zeros((2048, 2048), dtype=bool); mask[5:40, 900:1300] = True
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "submission.csv"
        assert write_submission({"20150125172714Mh": [mask_to_counts(mask)], "20170501024112Bh": []}, path) == 1
        summary = validate_submission(path, ["20150125172714Mh", "20170501024112Bh"])
        assert summary["rows"] == 1
        line = path.read_text().splitlines()[1]
        assert line.startswith("20150125172714Mh_1,") and '"' not in line
        assert np.array_equal(counts_to_mask(line.split(",")[1]), mask)


if __name__ == "__main__":
    torch.set_num_threads(2)
    for check in (check_rle_orientation, check_stitching, check_components,
                  check_selected_tiles_and_three_predictions, check_empty_selection,
                  check_clahe_selection_and_submission, check_small_training,
                  check_compiled_checkpoint, check_optimization_requirements,
                  check_ddp_training, check_compiled_ddp, check_ddp_worker_failure,
                  check_data_fraction, check_zero_fraction, check_fraction_training_cache, check_saved_inference_settings,
                  check_instances, check_pq, check_submission):
        check()
        print(f"ok  {check.__name__}")
