"""Tiny pipeline integration checks; run with `python -m unittest discover -s tests -p test_pipeline_unet3plus.py -v`.

No real dataset is touched. CPU checks use base/cat channels=2, four levels and
32px tiles, plus one native-256 step. Set FILAMENT_TEST_CUDA=1 on a GPU host to
include real Inductor + fused Adam (and NCCL when two GPUs are visible).
"""
import ast
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("MPLBACKEND", "Agg")
import numpy as np
from PIL import Image
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from pipeline import data, evaluate, predict, train
from pipeline.models import UNet, UNet3Plus, UNet3PlusLoss, load_checkpoint

ROOT = Path(__file__).resolve().parents[1]


def reference_sources():
    notebook = json.loads((ROOT / "tests/Filament_UNet3Plus_Comparison.ipynb").read_text())
    result = {}
    for index in [6, 9]:
        for node in ast.parse("".join(notebook["cells"][index]["source"])).body:
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
                if node.targets[0].id in {"MODEL_SOURCE", "TRAINING_SOURCE"}:
                    result[node.targets[0].id] = ast.literal_eval(node.value)
    namespace = dict(torch=torch, nn=nn, F=F, TRAIN_STANDARD_UNET=False, RUN_FRACTION=0,
                     LOSS="bce_dice", BCE_WEIGHT=0.5)
    exec(result["MODEL_SOURCE"], namespace)
    # Extract only loss helpers; do not run the reference's data/config/training stages.
    tree = ast.parse(result["TRAINING_SOURCE"])
    helpers = [node for node in tree.body if isinstance(node, ast.FunctionDef)
               and node.name in {"loss_components", "combine_loss", "training_loss"}]
    exec(compile(ast.Module(body=helpers, type_ignores=[]), "<reference-loss>", "exec"), namespace)
    return namespace


def make_fixture(root, size=32):
    images = root / "train/train_images"
    images.mkdir(parents=True)
    coco, split = dict(images=[], annotations=[]), dict(train=[], val=[])
    for i in range(6):
        name = f"{i}.png"
        Image.fromarray(np.random.default_rng(i).integers(0, 256, (size, size), dtype=np.uint8)).save(images / name)
        coco["images"].append(dict(id=i, file_name=name, width=size, height=size))
        coco["annotations"].append(dict(image_id=i, segmentation=[[2, 2, 12, 2, 12, 12, 2, 12]]))
        split["train" if i < 5 else "val"].append(name)
    annotation = root / "train/MAGFiLO_1.0_Annotations_kaggle2026_train.json"
    annotation.write_text(json.dumps(coco))
    split_path = root / "split.json"
    split_path.write_text(json.dumps(split))
    return images, annotation, split_path


def compiled_worker(rank, root, store, cuda):
    """Exercise the real training driver with AOTAutograd/Gloo or Inductor/NCCL."""
    torch.set_num_threads(1)
    root = Path(root)
    device = torch.device("cuda", rank) if cuda else torch.device("cpu")
    if cuda:
        torch.cuda.set_device(device)
    dist.init_process_group("nccl" if cuda else "gloo", init_method=Path(store).as_uri(), rank=rank, world_size=2)
    try:
        compile_impl = torch.compile
        build_impl = train.build_model
        models = []
        def build_for_test(*args, **kwargs):
            model = build_impl(*args, **kwargs)
            models.append(model)
            return model
        def compile_for_test(model, **kwargs):
            return compile_impl(model, **kwargs) if cuda else compile_impl(model, backend="aot_eager")
        args = train.parse_args(["--ddp", "--compile", "--out-dir", str(root / "run"),
                                 "--cache-dir", str(root / "cache"), "--split-path", str(root / "split.json"),
                                 "--base-ch", "2", "--cat-ch", "2", "--levels", "4",
                                 "--batch-size", "4", "--epochs", "2",
                                 "--fused-adam" if cuda else "--no-fused-adam"])
        # Keep real cache, sampler, model, optimizer, validation and saves; replace only paths/tile size.
        with patch.multiple(train, TILE_SIZE=32,
                            ANNOTATION_PATH=root / "train/MAGFiLO_1.0_Annotations_kaggle2026_train.json",
                            TRAIN_IMAGES=root / "train/train_images", load_coco=lambda: data.load_coco(
                                root / "train/MAGFiLO_1.0_Annotations_kaggle2026_train.json")), \
             patch("torch.compile", side_effect=compile_for_test), \
             patch.object(train, "build_model", side_effect=build_for_test):
            train.train_run(args, device, rank, 2)
        # All parameters, including side heads, must participate in synchronized updates.
        raw = models[0]
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in raw.parameters())
        weights = torch.cat([p.detach().flatten() for p in raw.parameters()])
        gathered = [torch.empty_like(weights) for _ in range(2)]
        dist.all_gather(gathered, weights)
        torch.testing.assert_close(gathered[0], gathered[1], rtol=0, atol=0)
        if rank == 0:
            model, checkpoint = load_checkpoint(root / "run/last_model.pth")
            assert checkpoint["compiled"] and checkpoint["ddp"] and checkpoint["world_size"] == 2
            assert checkpoint["epoch"] == 2 and checkpoint["sampler_padding"] == 1
            assert checkpoint["tile_size"] == 32
            assert all(torch.isfinite(p).all() for p in model.parameters())
    finally:
        dist.destroy_process_group()


class PipelineUNet3PlusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_matches_reference_outputs_loss_and_gradients(self):
        reference = reference_sources()
        torch.manual_seed(17)
        expected = reference["UNet3Plus"](base_channels=2, cat_channels=2)
        actual = UNet3Plus(base_channels=2, cat_channels=2)
        actual.load_state_dict(expected.state_dict(), strict=True)
        x = torch.rand(2, 1, 32, 32)
        targets = x.round()
        left, right = expected(x), actual(x)
        self.assertEqual(len(right), 5)
        for a, b in zip(left, right):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        loss = UNet3PlusLoss()(right, targets)
        expected_loss = reference["training_loss"](left, targets)
        torch.testing.assert_close(loss, expected_loss)
        loss.backward()
        expected_loss.backward()
        for a, b in zip(actual.parameters(), expected.parameters()):
            self.assertIsNotNone(a.grad)
            torch.testing.assert_close(a.grad, b.grad)
        with torch.no_grad():
            torch.testing.assert_close(actual.eval()(x), expected.eval()(x), rtol=0, atol=0)

    def test_native_tiles_and_supervision_toggle(self):
        for deep in [True, False]:
            model = UNet3Plus(base_channels=2, cat_channels=2, levels=4, deep_supervision=deep)
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
            before = model.output.weight.detach().clone()
            images = torch.rand(1, 1, 256, 256)
            loss, _ = train.run_epoch(model, [(images, images.round())], UNet3PlusLoss(), torch.device("cpu"),
                                      optimizer, torch.amp.GradScaler("cpu", enabled=False), progress=False)
            self.assertTrue(np.isfinite(loss))
            self.assertFalse(torch.equal(before, model.output.weight))
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
            self.assertEqual(model.eval()(images).shape, images.shape)
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "checkpoint.pth"
                train.save_checkpoint(path, model, 1, 2)
                restored, checkpoint = load_checkpoint(path)
                self.assertEqual(checkpoint["deep_supervision"], deep)
                self.assertEqual(restored.levels, 4)
                torch.testing.assert_close(model(images), restored(images))

    def test_compiled_single_process_checkpoint_and_tta(self):
        raw = UNet3Plus(base_channels=2, cat_channels=2, levels=4).to(memory_format=torch.channels_last)
        model = torch.compile(raw, backend="aot_eager")
        optimizer = torch.optim.Adam(raw.parameters(), lr=1e-3)
        scaler = torch.amp.GradScaler("cpu", enabled=False)
        before = raw.output.weight.detach().clone()
        batches = [(torch.rand(n, 1, 32, 32), torch.rand(n, 1, 32, 32).round()) for n in [2, 1]]
        for _ in range(2):
            train.run_epoch(model, batches, UNet3PlusLoss(), torch.device("cpu"), optimizer, scaler, progress=False)
            loss, dice = train.run_epoch(model, batches[-1:], UNet3PlusLoss(), torch.device("cpu"), progress=False)
            self.assertTrue(np.isfinite(loss + dice))
        self.assertFalse(torch.equal(before, raw.output.weight))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pth"
            train.save_checkpoint(path, nn.DataParallel(model), 2, 2, extra={"compiled": True})
            with patch("torch.compile", side_effect=AssertionError("inference compiled")):
                restored, ckpt = load_checkpoint(path)
            self.assertFalse(any(k.startswith(("module.", "_orig_mod.")) for k in ckpt["model_state_dict"]))
            raw.eval()
            torch.testing.assert_close(raw(batches[0][0]), restored(batches[0][0]))
            image = np.random.default_rng(42).integers(0, 256, (32, 64), dtype=np.uint8)
            candidate = np.zeros_like(image, dtype=bool)
            candidate[4:10, 5:10] = True
            prob = predict.predict_probability(restored, image, tile=32, stride=32, batch_size=1,
                                                candidate_mask=candidate)
            x = torch.tensor(image[:, :32].copy(), dtype=torch.float32)[None, None] / 255
            with torch.no_grad():
                expected = (restored(x).sigmoid() + restored(x.flip(-1)).sigmoid().flip(-1)
                            + restored(x.flip(-2)).sigmoid().flip(-2)) / 3
            np.testing.assert_allclose(prob[:, :32], expected[0, 0].numpy(), atol=1e-6)
            self.assertFalse(prob[:, 32:].any())

    def test_legacy_checkpoint_without_architecture(self):
        raw = UNet(base_ch=2).eval()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "old.pth"
            torch.save(dict(model_state_dict=raw.state_dict(), in_channels=1, out_channels=1, base_ch=2), path)
            restored, _ = load_checkpoint(path)
            self.assertIsInstance(restored, UNet)
            x = torch.rand(1, 1, 32, 32)
            torch.testing.assert_close(raw(x), restored(x))

    def test_notebook_zero_fraction(self):
        notebook = json.loads((ROOT / "Pipeline.ipynb").read_text())
        namespace = {"__name__": "__main__"}
        for cell in notebook["cells"]:
            if cell["cell_type"] != "code":
                continue
            source = "".join(cell["source"]).replace('RUN_FRACTION = 0.1', 'RUN_FRACTION = 0')
            exec(compile(source, "<Pipeline.ipynb>", "exec"), namespace)
        self.assertIn("unet3plus4_cat4_levels5_ds", str(namespace["RUN_DIR"]))
        self.assertFalse(namespace["RUN_TRAINING"])

    def test_notebook_training_cell_and_checkpoint_guard(self):
        notebook = json.loads((ROOT / "Pipeline.ipynb").read_text())
        source = "".join(notebook["cells"][5]["source"])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images, annotation, split_path = make_fixture(root)
            namespace = dict(torch=torch, train=train, data=data, RUN_FRACTION=1.0, RUN_SEED=42,
                             RUN_DIR=root / "run", CHECKPOINT=root / "run/best_model.pth",
                             NUM_EPOCHS=1, BATCH_SIZE=2, BASE_CHANNELS=2, CAT_CHANNELS=2, LEVELS=4,
                             DEEP_SUPERVISION=True, LEARNING_RATE=1e-4, COMPILE_MODEL=False,
                             COMPILE_MODE="default", FUSED_ADAM=False, USE_DDP=False, DDP_ENABLED=False,
                             WORLD_SIZE=1, FRACTION_ARGS=["--data-fraction", "1", "--seed", "42"])
            with patch("torch.cuda.is_available", return_value=False), \
                 patch("torch.cuda.device_count", return_value=0), \
                 patch.object(data, "TILE_SIZE", 32), \
                 patch.multiple(train, PROJECT_ROOT=root, TILE_SIZE=32,
                                ANNOTATION_PATH=annotation, TRAIN_IMAGES=images,
                                load_coco=lambda: data.load_coco(annotation),
                                load_or_make_split=lambda coco: data.load_or_make_split(coco, split_path)):
                exec(compile(source, "<Pipeline-training-cell>", "exec"), namespace)
                self.assertTrue(namespace["CHECKPOINT"].is_file())
                namespace["LEVELS"] = 3
                with self.assertRaisesRegex(ValueError, "training settings do not match"):
                    exec(compile(source, "<Pipeline-checkpoint-guard>", "exec"), namespace)

    @unittest.skipUnless(dist.is_available() and dist.is_gloo_available(), "Gloo unavailable")
    def test_compiled_ddp_training_driver(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_fixture(root)
            with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "1"}):
                torch.multiprocessing.spawn(compiled_worker, args=(str(root), str(root / "store"), False),
                                             nprocs=2, join=True)
            rows = (root / "run/training_history.csv").read_text().splitlines()
            self.assertEqual(len(rows), 3)

    @unittest.skipUnless(os.environ.get("FILAMENT_TEST_CUDA") == "1" and torch.cuda.is_available(),
                         "Set FILAMENT_TEST_CUDA=1 on a CUDA host")
    def test_cuda_inductor_and_fused_adam(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images, annotation, split_path = make_fixture(root)
            with patch.multiple(train, TILE_SIZE=32, ANNOTATION_PATH=annotation, TRAIN_IMAGES=images,
                                load_coco=lambda: data.load_coco(annotation)):
                path = train.main(["--compile", "--fused-adam", "--base-ch", "2", "--cat-ch", "2", "--levels", "4",
                                   "--epochs", "2", "--batch-size", "2", "--max-batches", "1",
                                   "--out-dir", str(root / "run"), "--cache-dir", str(root / "cache"),
                                   "--split-path", str(split_path)])
            _, checkpoint = load_checkpoint(path)
            self.assertTrue(checkpoint["compiled"] and checkpoint["fused_adam"])

    @unittest.skipUnless(os.environ.get("FILAMENT_TEST_CUDA") == "1" and torch.cuda.device_count() >= 2,
                         "Requires FILAMENT_TEST_CUDA=1 and two CUDA GPUs")
    def test_cuda_compiled_ddp_fused_adam(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_fixture(root)
            torch.multiprocessing.spawn(compiled_worker, args=(str(root), str(root / "store"), True),
                                         nprocs=2, join=True)


if __name__ == "__main__":
    unittest.main()
