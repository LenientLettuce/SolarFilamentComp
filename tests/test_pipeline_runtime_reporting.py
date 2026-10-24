"""Synthetic CPU tests for Kaggle packaging, metrics, diagnostics and time limits."""
import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import weakref
from unittest.mock import patch
import zipfile

os.environ.setdefault("MPLBACKEND", "Agg")
import numpy as np
from PIL import Image
import torch
from torch import nn

from pipeline import data, evaluate, predict, train
from pipeline.check import Echo
from pipeline.components import DEFAULT_COMPONENT_FILTER, largest_component_ids
from pipeline.metrics import pixel_metrics
from pipeline.models import BCEDiceLoss, UNet3PlusLoss
from pipeline.report import ranked_examples, training_curves, validation_diagnostics

ROOT = Path(__file__).resolve().parents[1]


def bootstrap_helpers():
    notebook = json.loads((ROOT / "Pipeline.ipynb").read_text(encoding="utf-8"))
    tree = ast.parse("".join(notebook["cells"][1]["source"]))
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    import hashlib
    from pathlib import PurePosixPath
    namespace = dict(Path=Path, PurePosixPath=PurePosixPath, zipfile=zipfile,
                     hashlib=hashlib, INPUT_ROOT=Path("/kaggle/input"))
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "<bootstrap>", "exec"), namespace)
    return namespace


class RuntimeReportingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_pixel_counts_and_empty_masks(self):
        result = pixel_metrics([1, 1, 0, 0, 0, 0], [1, 0, 1, 0, 0, 0])
        self.assertEqual([result[k] for k in ("tp", "fp", "fn", "tn")], [1, 1, 1, 3])
        self.assertEqual(result["dice"], 0.5)
        self.assertAlmostEqual(result["iou"], 1 / 3)
        self.assertEqual(result["precision"], 0.5)
        self.assertEqual(result["recall"], 0.5)
        self.assertEqual(result["false_positive_rate"], 0.25)
        empty = pixel_metrics(np.zeros(10), np.zeros(10))
        self.assertEqual((empty["dice"], empty["iou"], empty["false_positive_rate"]), (1, 1, 0))
        self.assertEqual(pixel_metrics(np.zeros(10), np.ones(10))["recall"], 0)

    def test_epoch_metrics_are_batch_size_independent(self):
        images = torch.tensor([[[[0.9, 0.9], [0.1, 0.1]]], [[[0.1, 0.1], [0.1, 0.1]]]])
        masks = torch.tensor([[[[1., 0.], [1., 0.]]], [[[0., 0.], [0., 0.]]]])
        batch = train.run_epoch(Echo(), [(images, masks)], BCEDiceLoss(), torch.device("cpu"),
                                return_metrics=True, progress=False)
        single = train.run_epoch(Echo(), [(images[i:i+1], masks[i:i+1]) for i in range(2)],
                                 BCEDiceLoss(), torch.device("cpu"), return_metrics=True, progress=False)
        for key in ("dice", "iou", "precision", "recall", "false_positive_rate"):
            self.assertAlmostEqual(batch[key], single[key])
        self.assertEqual(batch["dice"], 0.75)  # mean of 0.5 and empty/empty=1
        self.assertAlmostEqual(batch["iou"], 2 / 3)
        self.assertAlmostEqual(batch["false_positive_rate"], 1 / 6)

    def test_training_budget_finishes_one_step(self):
        clock = [0.0]
        class TimedModel(nn.Conv2d):
            def forward(self, images):
                clock[0] = 2.0
                return super().forward(images)
        model = TimedModel(1, 1, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        scaler = torch.amp.GradScaler("cpu", enabled=False)
        before = model.weight.detach().clone()
        images, masks = torch.ones(2, 1, 8, 8), torch.zeros(2, 1, 8, 8)
        with patch.object(train.time, "monotonic", side_effect=lambda: clock[0]):
            metrics = train.run_epoch(model, [(images, masks)] * 4, BCEDiceLoss(), torch.device("cpu"),
                                      optimizer, scaler, deadline=1., ensure_batch=True,
                                      return_metrics=True, progress=False)
        self.assertEqual(metrics["tiles"], 2)
        self.assertTrue(metrics["time_budget_reached"])
        self.assertFalse(metrics["completed_epoch"])
        self.assertFalse(torch.equal(before, model.weight))

    def test_training_releases_gradients_and_previous_outputs_before_forward(self):
        class ProbedModel(nn.Conv2d):
            previous_outputs = ()
            calls = 0

            def forward(self, images):
                assert all(parameter.grad is None for parameter in self.parameters())
                assert all(ref() is None for ref in self.previous_outputs)
                primary = super().forward(images)
                outputs = (primary, primary * 0.5)
                self.previous_outputs = tuple(weakref.ref(output) for output in outputs)
                self.calls += 1
                return outputs

        torch.manual_seed(42)
        model, reference = ProbedModel(1, 1, 1), nn.Conv2d(1, 1, 1)
        reference.load_state_dict(model.state_dict())
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        reference_optimizer = torch.optim.SGD(reference.parameters(), lr=0.01)
        scaler = torch.amp.GradScaler("cpu", enabled=False)
        criterion = UNet3PlusLoss()
        images, masks = torch.rand(2, 1, 8, 8), torch.randint(0, 2, (2, 1, 8, 8)).float()
        metrics = train.run_epoch(model, [(images, masks)] * 3, criterion, torch.device("cpu"),
                                  optimizer, scaler, return_metrics=True, progress=False)
        for _ in range(3):
            reference_optimizer.zero_grad(set_to_none=True)
            logits = reference(images)
            criterion((logits, logits * 0.5), masks).backward()
            reference_optimizer.step()
        self.assertEqual(model.calls, 3)
        self.assertTrue(all(ref() is None for ref in model.previous_outputs))
        for actual, expected in zip(model.parameters(), reference.parameters()):
            torch.testing.assert_close(actual, expected)
        self.assertEqual(metrics["tiles"], 6)
        self.assertEqual(metrics["peak_allocated_gib"], 0)

    def test_time_limited_training_saves_best_and_finishes_ddp(self):
        for processes in (1, 2):
            with self.subTest(processes=processes), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                image_dir = root / "train/train_images"
                image_dir.mkdir(parents=True)
                coco, split = dict(images=[], annotations=[]), dict(train=[], val=[])
                for i in range(6):
                    name = f"{i}.png"
                    Image.fromarray(np.full((256, 256), 120, np.uint8)).save(image_dir / name)
                    coco["images"].append(dict(id=i, file_name=name, width=256, height=256))
                    coco["annotations"].append(dict(image_id=i, segmentation=[[10, 10, 40, 10, 40, 20, 10, 20]]))
                    split["train" if i < 4 else "val"].append(name)
                annotations = root / "train/MAGFiLO_1.0_Annotations_kaggle2026_train.json"
                annotations.write_text(json.dumps(coco))
                split_path = root / "split.json"
                split_path.write_text(json.dumps(split))
                with patch.dict(os.environ, FILAMENT_DATA_ROOT=str(root), CUDA_VISIBLE_DEVICES="-1"), \
                     patch("torch.cuda.is_available", return_value=False), \
                     patch.multiple(train, ANNOTATION_PATH=annotations, TRAIN_IMAGES=image_dir,
                                    load_coco=lambda: data.load_coco(annotations)):
                    best = train.launch_training([
                        "--ddp", "--ddp-backend", "gloo", "--out-dir", str(root / "run"),
                        "--cache-dir", str(root / "cache"), "--split-path", str(split_path),
                        "--max-training-minutes", "0.000000001", "--epochs", "10", "--batch-size", "2",
                        "--base-ch", "2", "--cat-ch", "2", "--levels", "4"], processes=processes)
                checkpoint = torch.load(best, map_location="cpu", weights_only=False)
                self.assertEqual(checkpoint["epoch"], 1)
                self.assertTrue(checkpoint["train_metrics"]["time_budget_reached"])
                self.assertFalse(checkpoint["train_metrics"]["completed_epoch"])
                self.assertEqual(checkpoint["val_metrics"]["tiles"], 2)
                self.assertGreaterEqual(checkpoint["val_iou"], 0)
                self.assertEqual(len((root / "run/training_history.csv").read_text().splitlines()), 2)
                self.assertTrue((root / "run/last_model.pth").exists())
                if processes == 1:
                    # A worse partial final epoch must not replace an earlier best.
                    epoch = [0]
                    def fake_epoch(model, loader, criterion, device, optimizer=None, *args, **kwargs):
                        metrics = dict(checkpoint["train_metrics"])
                        if optimizer is not None:
                            epoch[0] += 1
                            with torch.no_grad():
                                next(model.parameters()).fill_(epoch[0])
                            metrics["time_budget_reached"] = epoch[0] == 3
                        else:
                            metrics["dice"] = [0.4, 0.8, 0.1][epoch[0] - 1]
                            metrics["time_budget_reached"] = False
                        return metrics
                    with patch.multiple(train, ANNOTATION_PATH=annotations, TRAIN_IMAGES=image_dir,
                                        load_coco=lambda: data.load_coco(annotations)), \
                         patch.object(train, "run_epoch", side_effect=fake_epoch):
                        args = train.parse_args(["--out-dir", str(root / "selection_run"),
                            "--cache-dir", str(root / "cache"), "--split-path", str(split_path),
                            "--max-training-minutes", "100", "--epochs", "5", "--base-ch", "2",
                            "--cat-ch", "2", "--levels", "4"])
                        train.train_run(args, torch.device("cpu"))
                    best_model = torch.load(root / "selection_run/best_model.pth", weights_only=False)
                    last_model = torch.load(root / "selection_run/last_model.pth", weights_only=False)
                    self.assertEqual(best_model["epoch"], 2)
                    self.assertEqual(last_model["epoch"], 3)
                    self.assertTrue(torch.all(next(iter(best_model["model_state_dict"].values())) == 2))

    def test_zip_folder_and_contents_are_standalone(self):
        helpers = bootstrap_helpers()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for prefix in ("pipeline/", "", "upload/code/pipeline/"):
                source = root / "input"
                source.mkdir(exist_ok=True)
                archive = source / "pipeline.zip"
                with zipfile.ZipFile(archive, "w") as handle:
                    for path in (ROOT / "pipeline").glob("*.py"):
                        handle.write(path, prefix + path.name)
                code = helpers["discover_pipeline_code"](True, input_root=source, working=root / "working")
                # Import/train CLI must work without repository files on sys.path.
                result = subprocess.run([sys.executable, "-I", "-c",
                    "import sys; sys.path.insert(0, sys.argv[1]); "
                    "from pipeline import train, evaluate; "
                    "assert train.parse_args([]).max_training_minutes is None", str(code)],
                    cwd=root, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_zip_ambiguity_and_path_traversal(self):
        helpers = bootstrap_helpers()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("first.zip", "second.zip"):
                with zipfile.ZipFile(root / name, "w") as handle:
                    for filename in ("__init__.py", "data.py", "train.py", "predict.py", "cache.py"):
                        handle.writestr("pipeline/" + filename, "")
            with self.assertRaisesRegex(FileNotFoundError, "multiple versions"):
                helpers["discover_pipeline_code"](True, input_root=root, working=root / "working")
            with zipfile.ZipFile(root / "first.zip", "a") as handle:
                handle.writestr("pipeline/../../outside.py", "")
            with zipfile.ZipFile(root / "first.zip") as handle:
                with self.assertRaisesRegex(ValueError, "Unsafe"):
                    helpers["pipeline_sources"](handle)

    def test_unpacked_pipeline_contents(self):
        helpers = bootstrap_helpers()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            package = root / "input/private-dataset"
            package.mkdir(parents=True)
            for filename in ("__init__.py", "data.py", "train.py", "predict.py", "cache.py"):
                (package / filename).write_text("# package file")
            code = helpers["discover_pipeline_code"](True, input_root=root / "input", working=root / "working")
            self.assertTrue((code / "pipeline/train.py").is_file())
            self.assertTrue(code.is_relative_to(root / "working"))

    def test_zero_fraction_notebook_on_simulated_kaggle(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs, working = root / "input", root / "working"
            inputs.mkdir()
            with zipfile.ZipFile(inputs / "pipeline.zip", "w") as handle:
                for path in (ROOT / "pipeline").glob("*.py"):
                    handle.write(path, "pipeline/" + path.name)
            nb = json.loads((ROOT / "Pipeline.ipynb").read_text(encoding="utf-8"))
            sources = ["".join(cell["source"]) for cell in nb["cells"] if cell["cell_type"] == "code"]
            sources[0] = sources[0].replace('RUN_FRACTION = 0.1', 'RUN_FRACTION = 0')
            sources[0] = sources[0].replace('KAGGLE = Path("/kaggle/input").is_dir()', 'KAGGLE = True')
            sources[0] = sources[0].replace('/kaggle/input', inputs.as_posix())
            sources[0] = sources[0].replace('/kaggle/working', working.as_posix())
            runner = root / "run_notebook.py"
            runner.write_text("\n".join(sources) + "\nassert data.OUTPUT_ROOT == OUTPUT_ROOT\n"
                              "assert train.parse_args([]).cache_dir == CACHE_DIR\n", encoding="utf-8")
            result = subprocess.run([sys.executable, "-I", str(runner)], cwd=root,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "MPLBACKEND": "Agg"},
                capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("Environment: Kaggle", result.stdout)
            self.assertIn("Diagnostics skipped", result.stdout)
            self.assertFalse((working / "runs").exists())

    def test_submission_rejects_old_component_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = Path(tmp) / "postprocess.json"
            settings.write_text(json.dumps(dict(component_filter=dict(top_percent=2.5))))
            with patch.object(predict, "load_checkpoint", return_value=(Echo(), {})), \
                 patch.object(predict, "predict_counts", side_effect=AssertionError("stale selection used")):
                with self.assertRaisesRegex(ValueError, "Re-run validation"):
                    predict.main(["--checkpoint", "unused.pth", "--postprocess", str(settings)])

    def test_nested_dataset_discovery(self):
        helpers = bootstrap_helpers()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = root / "competition" / "MAGFiLO_1.0_Kaggle_2026"
            (dataset / "train/train_images").mkdir(parents=True)
            (dataset / "test/test_images").mkdir(parents=True)
            (dataset / "train/MAGFiLO_1.0_Annotations_kaggle2026_train.json").write_text("{}")
            self.assertEqual(helpers["discover_dataset"](True, input_root=root), dataset)

    def test_top_two_percent(self):
        self.assertEqual(DEFAULT_COMPONENT_FILTER["top_percent"], 2.0)
        self.assertEqual(largest_component_ids(np.arange(10, 110), np.zeros(100)).tolist(), [100, 99])
        self.assertEqual(len(largest_component_ids(np.arange(10, 111), np.zeros(101))), 3)

    def test_reports_score_every_annotator_and_save_galleries(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image_dir = root / "images"
            image_dir.mkdir()
            probs, gt, predictions = {}, {}, {}
            target = np.zeros((32, 32), bool)
            target[4:12, 4:12] = True
            for i in range(9):
                name = f"image{i}.png"
                mask = np.zeros_like(target)
                mask[4:12, 4:4+i] = True
                probs[name] = mask.astype(np.float32) * 0.9
                predictions[name] = [evaluate.encode(mask)] if mask.any() else []
                # A second annotator has an empty mask: do not merge it away.
                gt[name] = [[evaluate.encode(target)], []]
                Image.fromarray(np.full((32, 32), 100, np.uint8)).save(image_dir / name)
            table, summary = validation_diagnostics(probs, gt, predictions, dict(threshold=0.5),
                                                     root / "report", image_dir, examples=2)
            self.assertEqual(summary["drawings"], 18)
            self.assertEqual(summary["pixel_micro"]["tp"], sum(i * 8 for i in range(9)))
            self.assertEqual(summary["pixel_micro"]["fp"], sum(i * 8 for i in range(9)))
            groups = ranked_examples(table, 2)
            self.assertEqual(groups["best"][0], "image8.png")
            self.assertEqual(groups["worst"][0], "image0.png")
            self.assertEqual(len({name for names in groups.values() for name in names}), 6)
            for name in ("validation_summary.png", "best_predictions.png", "average_predictions.png", "worst_predictions.png",
                         "best_details.png", "average_details.png", "worst_details.png"):
                self.assertTrue((root / "report" / name).stat().st_size > 0)
            history = root / "training_history.csv"
            history.write_text("epoch,train_loss,val_loss,train_dice,val_dice,train_iou,val_iou\n1,1,1,0.5,0.4,0.3,0.2\n")
            self.assertTrue(training_curves(history, root / "report").is_file())


if __name__ == "__main__":
    unittest.main()
