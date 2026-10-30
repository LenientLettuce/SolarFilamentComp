"""Production soft IoU objective and successful-update CLR behavior."""
import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from pipeline.models import BCESoftIoULoss, ModelWithLoss
from pipeline.train import deadline_stop_ready, make_lr_scheduler, parse_args, run_epoch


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
    for option in ['--loss', '--lr-schedule', '--clr-min-lr', '--clr-max-lr', '--clr-half-cycle-epochs']:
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
