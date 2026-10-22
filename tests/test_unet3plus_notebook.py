"""Execute the self-contained notebook against tiny, real SQLite-backed tiles.

Run with .venv/Scripts/python -m pytest tests/test_unet3plus_notebook.py -q.
Set FILAMENT_TEST_CUDA=1 to include actual CUDA/Inductor training and scoring.
The two-process CPU test uses AOTAutograd to exercise compiled DDP on one-GPU hosts.
"""
import ast
import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import pytest
import torch


NOTEBOOK = Path(__file__).with_name("Filament_UNet3Plus_Comparison.ipynb")


def execute_cell(namespace, cell, overrides=None):
    tree = ast.parse("".join(cell["source"]))
    if overrides:
        class Settings(ast.NodeTransformer):
            def visit_Assign(self, node):
                if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                    key = node.targets[0].id
                    if key in overrides:
                        node.value = ast.parse(repr(overrides[key]), mode="eval").body
                return node
        tree = ast.fix_missing_locations(Settings().visit(tree))
    exec(compile(tree, "<notebook-test>", "exec"), namespace)


def notebook_namespace(tmp_path, *, enabled=True, cuda=False, baseline=True):
    root = tmp_path / "dataset"
    images = root / "train" / "train_images"
    images.mkdir(parents=True)
    records, annotations = [], []
    for index in range(6):
        name = f"frame_{index}.jpg"
        image = np.random.default_rng(index).integers(0, 256, (64, 64), dtype=np.uint8)
        Image.fromarray(image).save(images / name)
        # Two annotators of the validation file stay on the same side of the split.
        for drawing in range(2 if index == 5 else 1):
            key = f"{index}_{drawing}"
            records.append(dict(id=key, file_name=name, height=64, width=64))
            annotations.append(dict(id=key, image_id=key, segmentation=[[2, 2, 14, 2, 14, 14, 2, 14]]))
    annotation = root / "train" / "MAGFiLO_1.0_Annotations_kaggle2026_train.json"
    annotation.write_text(json.dumps(dict(images=records, annotations=annotations)))
    split = tmp_path / "splits" / "split_by_file.json"
    split.parent.mkdir()
    split.write_text(json.dumps(dict(train=[f"frame_{i}.jpg" for i in range(5)], val=["frame_5.jpg"])))
    settings = dict(kaggle=False, DATASET_ROOT=str(root), RUN_FRACTION=1 if enabled else 0,
                    TIME_BUDGET_MINUTES=None, NUM_EPOCHS=2, BATCH_SIZE=4, TILE_SIZE=32,
                    STANDARD_BASE_CHANNELS=1, UNET3PLUS_BASE_CHANNELS=1, UNET3PLUS_CAT_CHANNELS=1,
                    COMPILE_MODEL=cuda, FUSED_ADAM=cuda, USE_AMP=cuda,
                    USE_DATA_PARALLEL=False, GPU_COUNT=1, NUM_WORKERS=0,
                    TRAIN_STANDARD_UNET=baseline, MICROBATCH_SIZE=2,
                    BENCHMARK_WARMUP=1, BENCHMARK_REPEATS=2)
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    namespace = {"__name__": "__main__"}
    execute_cell(namespace, notebook["cells"][1], settings)
    execute_cell(namespace, notebook["cells"][2])
    if not cuda:
        namespace.update(DEVICE=torch.device("cpu"), AMP_ENABLED=False, N_GPUS=0)
    torch.set_num_threads(1)
    for index in [4, 6, 7, 9]:
        execute_cell(namespace, notebook["cells"][index])
    namespace["display"] = lambda *args, **kwargs: None
    return notebook, namespace


def check_artifacts(namespace, expected_models):
    out = namespace["OUTPUT_DIR"]
    scores = pd.read_csv(out / "model_scores.csv", index_col="model")
    assert list(scores.index) == expected_models
    assert np.isfinite(scores.values).all()
    assert ((scores[["val_dice", "val_iou"]] >= 0) & (scores[["val_dice", "val_iou"]] <= 1)).all().all()
    per_tile = pd.read_csv(out / "validation_per_tile.csv")
    for model in expected_models:
        rows = per_tile[per_tile.model == model]
        assert set(rows.sample_id) == set(namespace["sample_ids"]["val"])
        assert not rows.sample_id.duplicated().any()
        assert namespace["histories"][model].train_tiles.tolist() == [5, 5]
        assert namespace["histories"][model].val_tiles.tolist() == [len(namespace["sample_ids"]["val"])] * 2
        loaded, checkpoint = namespace["load_experiment_checkpoint"](out / f"{model}_best.pt")
        assert not any(key.startswith(("module.", "_orig_mod.")) for key in checkpoint["model_state"])
        assert all(torch.isfinite(p).all() for p in loaded.parameters())
    for name in ["learning_curves.png", "validation_metrics.png", "prediction_comparison.png"]:
        assert (out / name).stat().st_size > 0


@pytest.mark.parametrize("baseline", [True, False])
def test_entire_notebook(tmp_path, baseline):
    notebook, ns = notebook_namespace(tmp_path, baseline=baseline)
    # Cache resumes without decoding/rebuilding existing drawings.
    summary = ns["build_cache"](ns["ANNOTATION_PATH"], ns["IMAGE_DIR"], ns["cache_path"], tile_size=32)
    assert summary["built_sources"] == 0
    assert summary["skipped_sources"] == 7
    for index in [11, 13, 14, 15]:
        execute_cell(ns, notebook["cells"][index])
    check_artifacts(ns, ["standard_unet", "unet3plus"] if baseline else ["unet3plus"])
    plt.close("all")


def test_zero_fraction_and_expired_budget(tmp_path):
    notebook, ns = notebook_namespace(tmp_path, enabled=False)
    for index in [11, 13, 14, 15]:
        execute_cell(ns, notebook["cells"][index])
    assert not ns["MODEL_NAMES"] and not ns["OUTPUT_DIR"].exists()
    dataset = torch.utils.data.TensorDataset(torch.zeros(1, 1, 32, 32), torch.zeros(1, 1, 32, 32))
    loader = torch.utils.data.DataLoader(dataset)
    model = ns["build_model"]("unet3plus")
    optimizer = torch.optim.Adam(model.parameters())
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    metrics, rows, complete = ns["run_epoch"](model, loader, optimizer, scaler, deadline=0)
    assert metrics is None and not rows and not complete


def test_global_sampler_weights_and_loss(tmp_path):
    _, ns = notebook_namespace(tmp_path)
    ns.update(WORLD_SIZE=2, DISTRIBUTED=True)
    for length in [1, 3, 5, 7, 8]:
        shards = []
        for rank in [0, 1]:
            ns["RANK"] = rank
            shards.append(list(ns["DistributedGlobalBatches"](length, epoch=1)))
        assert len(shards[0]) == len(shards[1])
        actual = []
        for left, right in zip(*shards):
            assert len(left) == len(right)
            valid = [(index, weight) for index, weight in left + right if weight > 0]
            actual.extend(index for index, _ in valid)
            assert all(weight == (len(left) + len(right)) / len(valid) for _, weight in valid)
        assert sorted(actual) == list(range(length))
    logits = torch.randn(3, 1, 32, 32, requires_grad=True)
    target = torch.rand_like(logits).round()
    reference = ns["training_loss"](logits, target)
    reference.backward()
    expected_grad = logits.grad.clone()
    padded = torch.cat([logits.detach(), logits.detach()[:1]]).requires_grad_()
    padded_target = torch.cat([target, target[:1]])
    loss = sum(ns["training_loss"](padded[i:i + 2], padded_target[i:i + 2],
                                  torch.tensor([4 / 3, 4 / 3] if i == 0 else [4 / 3, 0]))
               for i in [0, 2]) / 2
    loss.backward()
    torch.testing.assert_close(loss, reference)
    torch.testing.assert_close(padded.grad[:3], expected_grad)
    assert not padded.grad[3].any()


@pytest.mark.skipif(not torch.distributed.is_available(), reason="PyTorch distributed unavailable")
@pytest.mark.parametrize("val_count", [1, 2])
def test_compiled_two_process_ddp(tmp_path, val_count):
    notebook, ns = notebook_namespace(tmp_path)
    # Exercise the exact exported worker/launcher on two CPU ranks; CUDA remains
    # a separate integration check. AOTAutograd compiles both forward and backward.
    ns.update(N_GPUS=2, GPU_COUNT=2, USE_DATA_PARALLEL=True, COMPILE_MODEL=True)
    ns["sample_ids"]["val"] = ns["sample_ids"]["val"][:val_count]
    ns["config"].update(GPU_COUNT=2, USE_DATA_PARALLEL=True, COMPILE_MODEL=True)
    ns["DDP_WORKER_SOURCE"] = ns["DDP_WORKER_SOURCE"].replace(
        'DEVICE = torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")',
        'DEVICE = torch.device("cpu")\n    torch.set_num_threads(1)')
    ns["EXECUTION_SOURCE"] = ns["EXECUTION_SOURCE"].replace(
        'torch.compile(model, mode=COMPILE_MODE)', 'torch.compile(model, backend="aot_eager")')
    execute_cell(ns, notebook["cells"][11])
    for report in ns["reports"]:
        assert report["compiled"] and report["distributed"] and report["world_size"] == 2
        assert report["optimizer_steps"] == 4
        assert report["training_tiles_seen"] == 10
    # Reload DDP-selected checkpoints in the parent for the complete scoring/plot flow.
    ns.update(COMPILE_MODEL=False, USE_DATA_PARALLEL=False, N_GPUS=0)
    for index in [13, 14, 15]:
        execute_cell(ns, notebook["cells"][index])
    check_artifacts(ns, ["standard_unet", "unet3plus"])
    plt.close("all")


def test_native_256_tiles_and_deep_supervision(tmp_path):
    _, ns = notebook_namespace(tmp_path)
    for name in ["standard_unet", "unet3plus"]:
        for deep_supervision in ([True, False] if name == "unet3plus" else [False]):
            spec = ns["model_spec"](name)
            if name == "unet3plus":
                spec["deep_supervision"] = deep_supervision
            model = ns["build_model"](name, spec).train()
            images = torch.rand(1, 1, 256, 256)
            targets = torch.rand_like(images).round()
            outputs = model(images)
            heads = outputs if isinstance(outputs, tuple) else (outputs,)
            assert len(heads) == (5 if deep_supervision else 1)
            assert all(head.shape == targets.shape for head in heads)
            loss = ns["training_loss"](outputs, targets)
            loss.backward()
            assert torch.isfinite(loss)
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
            model.eval()
            with torch.inference_mode():
                assert model(images).shape == targets.shape


@pytest.mark.skipif(os.environ.get("FILAMENT_TEST_CUDA") != "1" or not torch.cuda.is_available(),
                    reason="Set FILAMENT_TEST_CUDA=1 on a CUDA/Inductor host")
def test_actual_cuda_compilation(tmp_path):
    notebook, ns = notebook_namespace(tmp_path, cuda=True)
    for index in [11, 13, 14, 15]:
        execute_cell(ns, notebook["cells"][index])
    check_artifacts(ns, ["standard_unet", "unet3plus"])
    assert all(report["compiled"] and report["fused_adam"] for report in ns["reports"])
    plt.close("all")


@pytest.mark.skipif(os.environ.get("FILAMENT_TEST_CUDA") != "1" or torch.cuda.device_count() < 2,
                    reason="Requires FILAMENT_TEST_CUDA=1 and at least two CUDA GPUs")
def test_actual_two_cuda_compilation(tmp_path):
    notebook, ns = notebook_namespace(tmp_path, cuda=True)
    ns.update(N_GPUS=2, GPU_COUNT=2, USE_DATA_PARALLEL=True)
    ns["config"].update(GPU_COUNT=2, USE_DATA_PARALLEL=True)
    for index in [11, 13, 14, 15]:
        execute_cell(ns, notebook["cells"][index])
    check_artifacts(ns, ["standard_unet", "unet3plus"])
    assert all(report["compiled"] and report["distributed"] and report["world_size"] == 2
               for report in ns["reports"])
    plt.close("all")


@pytest.mark.skipif(os.environ.get("FILAMENT_TEST_CUDA") != "1" or not torch.cuda.is_available(),
                    reason="Set FILAMENT_TEST_CUDA=1 on a CUDA host")
def test_configured_cuda_native_tile_step(tmp_path):
    _, ns = notebook_namespace(tmp_path)
    # The notebook's configured widths and per-GPU workload on a two-GPU run.
    # This separately checks native tile memory/FP16 behavior, beyond tiny compile tests.
    for name, spec in [("standard_unet", dict(base_channels=16)),
                       ("unet3plus", dict(base_channels=4, cat_channels=4, deep_supervision=True))]:
        model = ns["build_model"](name, spec).to("cuda", memory_format=torch.channels_last)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, fused=True)
        scaler = torch.amp.GradScaler("cuda")
        images = torch.rand(8, 1, 256, 256, device="cuda").contiguous(memory_format=torch.channels_last)
        targets = torch.rand_like(images).round()
        with torch.autocast("cuda", dtype=torch.float16):
            outputs = model(images)
        loss = ns["training_loss"](outputs, targets)
        assert torch.isfinite(loss)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        assert all(torch.isfinite(p).all() for p in model.parameters())
        del model, optimizer, scaler, outputs, loss, images, targets
        torch.cuda.empty_cache()
