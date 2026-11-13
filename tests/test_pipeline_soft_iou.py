"""Production soft IoU objective and successful-update CLR behavior."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image
from pycocotools import mask as coco_mask
from torch.utils.data import DataLoader, TensorDataset

from pipeline.bce_targets import DISPUTED_BCE_TARGETS, DisputedBCETileDataset, build_bce_cache, load_bce_targets
from pipeline.cache import CachedFilamentTileDataset, _sample_rows, build_cache, default_cache_path
from pipeline.models import BCESoftIoULoss, ModelWithLoss
from pipeline.train import SampledTileOrientations, deadline_stop_ready, flip_rotate, make_lr_scheduler, parse_args, run_epoch


def test_weighted_per_tile_multi_head_loss_and_gradients():
    torch.manual_seed(4)
    heads = [torch.randn(3, 1, 8, 8, requires_grad=True) for _ in range(3)]
    target = (torch.rand_like(heads[0]) > .8).float()
    target[0] = 0
    expected = []
    for head in heads:
        tiles = []
        for logits, mask in zip(head, target):
            probs = logits.sigmoid()
            intersection = (probs * mask).sum()
            iou = (intersection + .5) / (probs.sum() + mask.sum() - intersection + .5)
            tiles.append(.2 * F.binary_cross_entropy_with_logits(logits, mask) + .8 * (1 - iou))
        expected.append(torch.stack(tiles).mean())
    expected = torch.stack(expected).mean()
    actual = BCESoftIoULoss()(heads, target)
    torch.testing.assert_close(actual, expected)
    actual_grads = torch.autograd.grad(actual, heads, retain_graph=True)
    expected_grads = torch.autograd.grad(expected, heads)
    for a, b in zip(actual_grads, expected_grads):
        torch.testing.assert_close(a, b)
        assert torch.isfinite(a).all() and a.abs().sum() > 0


def test_shared_bce_cache_and_augmentation(tmp_path):
    # The other drawing's nearest foreground at x=16 lies outside the x=0 tile.
    first = np.zeros((32, 32), dtype=np.uint8)
    second = first.copy()
    first[4, 13] = first[7, 3] = first[10, 10] = 1
    second[4, 16] = second[10, 10] = 1
    files = {"pair.jpg": (first, second), "one.jpg": (first,),
             "three.jpg": (first, second, first), "val.jpg": (first, second)}
    coco = {"images": [], "annotations": []}
    for filename, masks in files.items():
        Image.fromarray(np.arange(1024, dtype=np.uint8).reshape(32, 32)).save(tmp_path / filename)
        for index, mask in enumerate(masks):
            drawing = f"{filename}:{index}"
            coco["images"].append(dict(id=drawing, file_name=filename, width=32, height=32))
            rle = coco_mask.encode(np.asfortranarray(mask))
            rle["counts"] = rle["counts"].decode("ascii")
            coco["annotations"].append(dict(id=drawing, image_id=drawing, segmentation=rle))
    annotation_path = tmp_path / "prepared.json"
    annotation_path.write_text(json.dumps(coco))
    fitting = list(files)[:-1]
    drawing_ids = [row["id"] for row in coco["images"]]
    fit_ids = [row["id"] for row in coco["images"] if row["file_name"] in fitting]
    hard_path = default_cache_path(tmp_path, annotation_path, 16, dense_image_ids=fit_ids)
    build_cache(annotation_path, tmp_path, hard_path, tile_size=16, dense_image_ids=fit_ids)
    sidecar = build_bce_cache(hard_path, annotation_path, fitting)
    assert build_bce_cache(hard_path, annotation_path, fitting) == sidecar
    soft = load_bce_targets(sidecar)
    rows = list(_sample_rows(hard_path, drawing_ids, "sample_id, source_image_id, x, y, has_filament", ""))
    assert {key for key, drawing, _, _, positive in rows
            if drawing.startswith("pair.jpg:") and positive} <= set(soft)
    assert any(drawing.startswith("three.jpg:") and key in soft for key, drawing, *_ in rows)
    assert all(drawing.startswith(("pair.jpg:", "three.jpg:")) for key, drawing, *_ in rows if key in soft)
    samples = [row[0] for row in rows if row[1].startswith("pair.jpg:") and row[2:4] == (0, 0)]
    hard_ds = CachedFilamentTileDataset(hard_path, samples)
    soft_ds = DisputedBCETileDataset(hard_path, samples, soft)
    augmented_ds = DisputedBCETileDataset(hard_path, samples, soft, transform=flip_rotate)
    try:
        image, hard, bce = soft_ds[0]
        torch.testing.assert_close(bce, soft_ds[1][2], rtol=0, atol=0)
        assert hard[0, 4, 13] == 1 and soft_ds[1][1][0, 4, 13] == 0
        assert bce[0, 4, 13] == 0.47 and bce[0, 7, 3] == 0.26
        assert bce[0, 10, 10] == 1 and bce[0, 0, 0] == 0
        torch.manual_seed(5)
        augmented_image, augmented_hard, augmented_bce = augmented_ds[0]
        torch.manual_seed(5)
        expected_image, expected_hard = flip_rotate(*hard_ds[0])
        assert torch.equal(augmented_image, expected_image)
        assert torch.equal(augmented_hard, expected_hard)
        assert torch.equal(augmented_bce.unique(), bce.unique())

        shared_loss = BCESoftIoULoss(shared_targets=True)
        logits = torch.zeros_like(hard.unsqueeze(0))
        torch.testing.assert_close(shared_loss(logits, hard.unsqueeze(0), bce.unsqueeze(0)),
                                   shared_loss(logits, soft_ds[1][1].unsqueeze(0), bce.unsqueeze(0)))
        soft_batch = bce.unsqueeze(0)
        matching_logits = torch.logit(soft_batch.clamp(1e-6, 1 - 1e-6))
        assert shared_loss(matching_logits, hard.unsqueeze(0), soft_batch) < shared_loss(
            matching_logits + 0.5, hard.unsqueeze(0), soft_batch)
        views = SampledTileOrientations(soft_ds, seed=42)
        assert len(views) == 4 * len(soft_ds)
        loader = DataLoader(views, batch_size=None, num_workers=1, persistent_workers=True)
        original_choices = views.orientations.clone()
        for epoch in range(2):
            views.set_epoch(epoch)
            for choices in views.orientations.tolist():
                assert len(set(choices)) == 4
            for index, actual in enumerate(loader):
                tile_index, slot = divmod(index, 4)
                orientation = int(views.orientations[tile_index, slot])
                for source, transformed in zip(soft_ds[tile_index], actual):
                    source = source.numpy()
                    if orientation >= 4:
                        source = np.flip(source, axis=-1)
                    expected = np.rot90(source, orientation % 4, axes=(-2, -1))
                    np.testing.assert_array_equal(transformed.numpy(), expected)
        assert not torch.equal(original_choices, views.orientations)
        del loader
    finally:
        for dataset in (hard_ds, soft_ds, augmented_ds):
            dataset.close()


@pytest.mark.parametrize("wrapped", [False, True])
def test_training_epoch_routes_soft_targets_to_bce_only(wrapped):
    model = torch.nn.Conv2d(1, 1, 1)
    torch.nn.init.constant_(model.weight, 0.5)
    torch.nn.init.constant_(model.bias, 0.5)
    criterion = BCESoftIoULoss()
    images = torch.ones(1, 1, 2, 2)
    hard = torch.tensor([[[[1., 0.], [1., 0.]]]])
    soft = torch.tensor([[[[0.47, 0.26], [1., 0.]]]])
    with torch.no_grad():
        logits = model(images)
        binary = criterion(logits, hard)
        torch.testing.assert_close(criterion(logits, hard, hard), binary, rtol=0, atol=0)
        delta = .2 * (F.binary_cross_entropy_with_logits(logits, soft)
                      - F.binary_cross_entropy_with_logits(logits, hard))
    execution = ModelWithLoss(model, criterion) if wrapped else model
    optimizer = torch.optim.SGD(model.parameters(), lr=0)
    metrics = run_epoch(execution, DataLoader(TensorDataset(images, hard, soft)), criterion,
                        torch.device("cpu"), optimizer, torch.amp.GradScaler("cpu", enabled=False),
                        progress=False, return_metrics=True, model_with_loss=wrapped)
    assert metrics["loss"] == pytest.approx(float(binary + delta))
    assert metrics["iou"] == pytest.approx(0.5)
    assert metrics["optimizer_steps"] == 1
    assert parse_args([]).bce_targets == DISPUTED_BCE_TARGETS
    assert parse_args(["--loss", "bce_dice"]).bce_targets == "binary"


def test_clr_bounds_and_fixed_adam_momentum():
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.Adam([p], lr=.1)
    scheduler, config = make_lr_scheduler(opt, parse_args([]), 1)
    assert config['half_cycle_updates'] == 2
    betas = opt.param_groups[0]['betas']
    rates = []
    for _ in range(9):
        rates.append(opt.param_groups[0]['lr'])
        opt.zero_grad(); p.sum().backward(); opt.step(); scheduler.step()
    assert rates == pytest.approx([.0001,.00255,.005,.00255,.0001,.00255,.005,.00255,.0001])
    assert opt.param_groups[0]['betas'] == betas


@pytest.mark.parametrize('wrapped', [False, True])
def test_epoch_skips_clr_on_overflow_and_during_validation(wrapped):
    model = torch.nn.Conv2d(1, 1, 1)
    criterion = BCESoftIoULoss()
    execution = ModelWithLoss(model, criterion) if wrapped else model
    opt = torch.optim.SGD(model.parameters(), lr=.0001)
    scheduler, _ = make_lr_scheduler(opt, parse_args([]), 2)
    images = torch.randn(2, 1, 8, 8)
    loader = DataLoader(TensorDataset(images, torch.zeros_like(images)), batch_size=1)
    class SkipFirst:
        value = 8.
        attempt = 0
        def scale(self, loss): return loss
        def get_scale(self): return self.value
        def step(self, optimizer):
            self.attempt += 1
            if self.attempt > 1: optimizer.step()
        def update(self):
            if self.attempt == 1: self.value /= 2
    metrics = run_epoch(execution, loader, criterion, torch.device('cpu'), opt, SkipFirst(),
                        progress=False, return_metrics=True, lr_scheduler=scheduler, model_with_loss=wrapped)
    assert metrics['optimizer_steps'] == 1 and metrics['amp_skipped_updates'] == 1
    assert scheduler.last_epoch == 1
    assert metrics['lr_start'] == pytest.approx(.0001)
    run_epoch(execution, loader, criterion, torch.device('cpu'), progress=False,
              lr_scheduler=scheduler, model_with_loss=wrapped)
    assert scheduler.last_epoch == 1


@pytest.mark.parametrize('arguments', [ ['--clr-min-lr', 'nan'], ['--clr-max-lr', '0'],
    ['--clr-half-cycle-epochs', '0'] ])
def test_invalid_cycles(arguments):
    opt = torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))])
    with pytest.raises(ValueError): make_lr_scheduler(opt, parse_args(arguments), 2)


def test_notebook_code_compiles_and_forwards_new_options():
    book = json.loads((Path(__file__).resolve().parents[1] / 'Pipeline.ipynb').read_text(encoding='utf-8'))
    for cell in book['cells']:
        if cell['cell_type'] == 'code': compile(''.join(cell['source']), '<Pipeline>', 'exec')
    source = ''.join(''.join(c['source']) for c in book['cells'])
    for option in ['--loss', '--bce-targets', '--lr-schedule', '--clr-min-lr', '--clr-max-lr', '--clr-half-cycle-epochs']:
        assert option in source


@pytest.mark.parametrize('skip_first', [False, True])
def test_expired_budget_finishes_cycle_across_epochs(skip_first):
    model = torch.nn.Conv2d(1, 1, 1)
    criterion = BCESoftIoULoss()
    opt = torch.optim.Adam(model.parameters())
    args = parse_args(['--clr-half-cycle-epochs', '.75'])
    scheduler, _ = make_lr_scheduler(opt, args, 4)  # 3 up + 3 down
    images = torch.randn(4, 1, 4, 4)
    loader = DataLoader(TensorDataset(images, torch.zeros_like(images)), batch_size=1)
    class Scaler:
        value = 8.
        attempts = 0
        def scale(self, loss): return loss
        def get_scale(self): return self.value
        def step(self, optimizer):
            self.attempts += 1
            if not skip_first or self.attempts > 1: optimizer.step()
        def update(self):
            if skip_first and self.attempts == 1: self.value /= 2
    scaler = Scaler()
    state = {}
    first = run_epoch(model, loader, criterion, torch.device('cpu'), opt, scaler,
                      progress=False, return_metrics=True, lr_scheduler=scheduler,
                      deadline=0., ensure_batch=True, deadline_check_steps=16, deadline_state=state)
    assert not first['time_budget_reached'] and first['completed_epoch']
    assert state['stop_after_update'] == 6
    assert not deadline_stop_ready(scheduler, state, True)
    final = run_epoch(model, loader, criterion, torch.device('cpu'), opt, scaler,
                      progress=False, return_metrics=True, lr_scheduler=scheduler,
                      deadline=0., deadline_check_steps=16, deadline_state=state)
    assert final['time_budget_reached'] and not final['completed_epoch']
    assert scheduler.last_epoch == 6
    assert scaler.attempts == 6 + int(skip_first)
    assert opt.param_groups[0]['lr'] == pytest.approx(args.clr_min_lr)


def test_deadline_at_boundary_does_not_start_extra_cycle():
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.Adam([p])
    scheduler, _ = make_lr_scheduler(opt, parse_args([]), 1)
    for _ in range(4):
        opt.zero_grad(); p.sum().backward(); opt.step(); scheduler.step()
    assert deadline_stop_ready(scheduler, {}, True)
    assert not deadline_stop_ready(scheduler, {}, False)
    assert deadline_stop_ready(None, {}, True)
    assert not deadline_stop_ready(None, {}, False)
