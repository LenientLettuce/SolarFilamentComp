"""Load frozen legacy or snapshotted ridge/native crop-selection backends."""
import hashlib
import importlib.util
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

from MOAB.routing import COORDS, TileRouter
from MOAB.storage import read_json


def sha256(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def routing_cache_paths(run_dir):
    """Legacy cache identity stays unchanged; new routes hash all runtime code."""
    run_dir = Path(run_dir)
    if not (run_dir / 'routing.json').exists():
        return ()
    config = read_json(run_dir / 'routing.json')
    return (run_dir / 'routing.json',
            *(run_dir / name for name in sorted(config['code_sha256'])),
            Path(__file__), Path(__file__).with_name('ensemble.py'))


def load_module(path):
    name = '_nightmare_route_' + sha256(path)[:20]
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


class RidgeNativeRouter(nn.Module):
    display_name = 'Balanced ridge + native router'

    def __init__(self, run_dir, device):
        super().__init__()
        run_dir = Path(run_dir)
        self.config = read_json(run_dir / 'routing.json')
        if self.config['policy'] != 'ridge_balanced_native_0.95':
            raise ValueError('This backend implements the explicitly selected balanced policy.')
        for name, expected in self.config['code_sha256'].items():
            if sha256(run_dir / name) != expected:
                raise ValueError(f'Routing source snapshot changed: {name}')
        if sha256(run_dir / 'router.pth') != self.config['checkpoint_sha256']:
            raise ValueError('Native router checkpoint changed.')
        native = load_module(run_dir / 'routing_code/native_router.py')
        self.detector = load_module(run_dir / 'routing_code/coherent_proposals.py')
        self.proposals = load_module(run_dir / 'routing_code/proposals.py')
        self.score_tiles = native.scores
        self.native = native.NativeRouter().to(device).eval()
        state = torch.load(run_dir / 'router.pth', map_location=device, weights_only=True)
        self.native.load_state_dict(state['model'])
        self.eval().requires_grad_(False)

    @torch.inference_mode()
    def select_indices(self, image, threshold, device):
        if image.shape != (2048, 2048) or image.dtype != np.uint8:
            raise ValueError('Expected native 2048x2048 uint8 input.')
        if float(threshold) != self.config['threshold']:
            raise ValueError('The frozen balanced routing cutoff must not be overridden.')
        response = self.detector.ridge_response(image)
        mask = self.detector.ridge_mask(response, self.detector.PRESETS['ridge_balanced'])
        candidates = self.proposals.tile_candidates(mask, COORDS)
        # Preserve the exact validated scoring batches before intersecting with
        # proposals. The inexpensive router costs much less than the experts.
        probabilities = self.score_tiles(self.native, image, COORDS, device)
        return np.flatnonzero(candidates & (probabilities >= threshold))


def load_router(run_dir, device):
    run_dir = Path(run_dir)
    if (run_dir / 'routing.json').exists():
        router = RidgeNativeRouter(run_dir, device)
        return router, router.config['threshold']
    state = torch.load(run_dir / 'router.pth', map_location=device, weights_only=True)
    router = TileRouter().to(device).eval()
    router.load_state_dict(state['model'])
    return router, state['threshold']
