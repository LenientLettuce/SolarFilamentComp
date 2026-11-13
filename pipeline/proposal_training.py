"""Shared execution settings for fitting the proposal models."""

from math import ceil
from time import perf_counter

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data.distributed import DistributedSampler


def orient_array(array, orientation):
    mirror, turns = divmod(orientation, 4)
    if mirror:
        array = np.flip(array, axis=-1)
    return np.rot90(array, turns, axes=(-2, -1))


def four_orientations(rng, count):
    return rng.random((count, 8)).argsort(axis=1)[:, :4]


class ProposalTraining:
    def __init__(self, device, *, compile_model=False, rank=0, world=1):
        self.device = device
        self.compile_model = compile_model
        self.rank = rank
        self.world = world
        self.stop = torch.zeros((), dtype=torch.int32, device=device) if world > 1 else None

    def wrap(self, model):
        if self.world > 1:
            device_ids = [self.device.index] if self.device.type == "cuda" else None
            model = DistributedDataParallel(model, device_ids=device_ids)
        return torch.compile(model) if self.compile_model else model

    def sampler(self, size, seed):
        if self.world > 1:
            return DistributedSampler(range(size), num_replicas=self.world, rank=self.rank, seed=seed)
        return None

    def batch_size(self, target):
        return ceil(target / self.world)

    def expired(self, deadline, steps):
        if deadline == float("inf"):
            return False
        if self.world == 1 and not self.compile_model:
            return perf_counter() >= deadline
        # Every worker makes the same decision before entering another DDP step.
        if steps != 1 and steps % 16:
            return False
        if self.device.type == "cuda":
            torch.cuda.current_stream(self.device).synchronize()
        expired = perf_counter() >= deadline
        if self.stop is None:
            return expired
        self.stop.fill_(expired)
        dist.all_reduce(self.stop, op=dist.ReduceOp.MAX)
        return bool(self.stop.item())
