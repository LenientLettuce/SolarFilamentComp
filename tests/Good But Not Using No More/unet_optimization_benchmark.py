"""Fresh-process CUDA benchmark launched by UNet_Training_Optimizations.ipynb."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--variant', choices=['baseline', 'ddp', 'compile_fused', 'compile_fused_ddp'], required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    sys.path.insert(0, cfg['project_root'])
    import torch
    import torch.distributed as dist
    from torch import nn
    from torch.utils.data import DataLoader, Dataset, Sampler
    from pipeline.models import UNet, BCEDiceLoss

    distributed = args.variant in ('ddp', 'compile_fused_ddp')
    compiled = args.variant in ('compile_fused', 'compile_fused_ddp')
    rank = int(os.environ.get('RANK', 0))
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    world = int(os.environ.get('WORLD_SIZE', 1)) if distributed else 1
    assert torch.cuda.is_available(), 'A CUDA GPU is required.'
    gpu_count = cfg['gpu_count']
    assert gpu_count >= 1, 'This comparison requires at least one GPU.'
    assert torch.cuda.device_count() >= gpu_count, 'Not enough visible GPUs.'
    assert not distributed or world == gpu_count
    assert cfg['batch_size'] % gpu_count == 0, 'Global batch size must divide evenly across GPUs.'
    torch.cuda.set_device(local_rank if distributed else 0)
    device = torch.device('cuda', local_rank if distributed else 0)
    if distributed:
        dist.init_process_group('nccl')
    try:
        torch.set_num_threads(cfg['cpu_threads_per_process'])
        torch.manual_seed(cfg['seed'])
        torch.cuda.manual_seed_all(cfg['seed'])
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
        # No TF32/BF16 dependency: benchmark uses FP16 autocast and gradient scaling.
        global_batch = cfg['batch_size']
        local_batch = global_batch // world
        n_samples = global_batch * cfg['batches_in_pool']

        class SyntheticTiles(Dataset):
            def __len__(self):
                return n_samples

            def __getitem__(self, index):
                rng = torch.Generator().manual_seed(cfg['seed'] + index)
                shape = (1, cfg['tile_size'], cfg['tile_size'])
                image = torch.rand(shape, generator=rng)
                mask = (torch.rand(shape, generator=rng) > 0.95).float()
                return image, mask

        class RankSamples(Sampler):
            # Contiguous slices of each global batch reproduce DataParallel's split.
            def __iter__(self):
                for start in range(0, n_samples, global_batch):
                    yield from range(start + rank * local_batch,
                                     start + (rank + 1) * local_batch)

            def __len__(self):
                return n_samples // world

        if cfg['data_mode'] == 'cache':
            from filament_cache import CachedFilamentTileDataset
            from pipeline.train import flip_rotate
            ids = cfg['sample_ids']
            assert len(ids) >= global_batch, 'Need at least one complete global batch.'
            # Repeat the same selected tiles if the requested pool exceeds available data.
            ids = (ids * ((n_samples + len(ids) - 1) // len(ids)))[:n_samples]
            dataset = CachedFilamentTileDataset(cfg['cache_path'], ids, transform=flip_rotate)
        else:
            dataset = SyntheticTiles()
        loader = DataLoader(dataset, batch_size=local_batch,
                            sampler=RankSamples() if distributed else None,
                            num_workers=cfg['workers_per_process'], pin_memory=True,
                            persistent_workers=cfg['workers_per_process'] > 0,
                            drop_last=True)
        model = UNet(base_ch=cfg['base_ch']).to(device=device, memory_format=torch.channels_last)
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg['lr'],
                                     **({'fused': True} if compiled else {}))
        if distributed:
            model = nn.parallel.DistributedDataParallel(model, device_ids=[local_rank])
            if compiled:
                model = torch.compile(model, mode=cfg['compile_mode'])
        else:
            if compiled:
                model = torch.compile(model, mode=cfg['compile_mode'])
            if gpu_count > 1:
                model = nn.DataParallel(model, device_ids=list(range(gpu_count)))
        model.train()
        criterion = BCEDiceLoss()
        scaler = torch.amp.GradScaler('cuda')
        iterator = iter(loader)

        def sync():
            if distributed:
                torch.cuda.synchronize(device)
                dist.barrier()
            else:
                for i in range(gpu_count):
                    torch.cuda.synchronize(i)

        def step():
            nonlocal iterator
            try:
                images, masks = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                images, masks = next(iterator)
            images = images.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
            masks = masks.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.float16):
                logits = model(images)
                loss = criterion(logits, masks)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            return loss.detach()

        sync()
        for i in ([local_rank] if distributed else range(gpu_count)):
            torch.cuda.reset_peak_memory_stats(i)
        start = time.perf_counter()
        step()  # Includes lazy compilation, cuDNN tuning, first data load and optimizer allocation.
        sync()
        first_step_seconds = time.perf_counter() - start
        start = time.perf_counter()
        for _ in range(cfg['warmup_steps']):
            step()
        sync()
        warmup_seconds = time.perf_counter() - start
        start = time.perf_counter()
        loss_sum = torch.zeros((), device=device)
        scale_before = scaler.get_scale()
        for _ in range(cfg['measured_steps']):
            loss_sum += step()
        sync()
        elapsed = time.perf_counter() - start
        scale_after = scaler.get_scale()
        mean_loss = loss_sum / cfg['measured_steps']
        if distributed:
            dist.all_reduce(mean_loss)
            mean_loss /= world
        assert torch.isfinite(mean_loss).item(), 'Non-finite training loss.'
        memories = [torch.cuda.max_memory_allocated(i) / 2**30
                    for i in ([local_rank] if distributed else range(gpu_count))]
        if distributed:
            values = torch.tensor([elapsed, first_step_seconds, warmup_seconds, max(memories)],
                                  device=device, dtype=torch.float64)
            dist.all_reduce(values, op=dist.ReduceOp.MAX)
            elapsed, first_step_seconds, warmup_seconds, max_memory = values.tolist()
        else:
            max_memory = max(memories)
        if rank == 0:
            result = dict(variant=args.variant, status='ok',
                          seconds_per_step=elapsed / cfg['measured_steps'],
                          tiles_per_second=global_batch * cfg['measured_steps'] / elapsed,
                          first_step_seconds=first_step_seconds, warmup_seconds=warmup_seconds,
                          peak_allocated_gib_per_gpu=max_memory,
                          mean_training_loss=mean_loss.item(),
                          amp_scale_before=scale_before, amp_scale_after=scale_after,
                          torch_version=torch.__version__, cuda_version=torch.version.cuda,
                          cudnn_version=torch.backends.cudnn.version(),
                          gpu_names=[torch.cuda.get_device_name(i) for i in range(gpu_count)],
                          global_batch_size=global_batch, base_ch=cfg['base_ch'],
                          data_mode=cfg['data_mode'])
            Path(args.output).write_text(json.dumps(result, indent=2))
            print(json.dumps(result, indent=2), flush=True)
    finally:
        if distributed:
            dist.destroy_process_group()


if __name__ == '__main__':
    main()
