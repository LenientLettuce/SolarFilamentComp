"""Routing dispatch, legacy compatibility, and frozen-source integrity."""
import json

import numpy as np
import pytest
import torch

from MOAB.ensemble import selected_indices
from MOAB.routing import TileRouter
from MOAB.routing_backend import load_router, routing_cache_paths


def test_native_dispatch_preserves_backend_selected_coordinates():
    class Backend:
        def select_indices(self, image, threshold, device):
            assert threshold == .08343505859375
            return np.array([2, 7, 31])
    actual = selected_indices(Backend(), .08343505859375, None, torch.device('cpu'))
    assert actual.tolist() == [2, 7, 31]


def test_legacy_checkpoint_and_cache_identity_remain_supported(tmp_path):
    source = TileRouter()
    torch.save(dict(model=source.state_dict(), threshold=.17), tmp_path / 'router.pth')
    loaded, threshold = load_router(tmp_path, torch.device('cpu'))
    assert threshold == .17
    assert routing_cache_paths(tmp_path) == ()
    pixels = torch.rand(3, 1, 64, 64)
    with torch.inference_mode():
        assert torch.equal(source(pixels), loaded(pixels))


def test_changed_routing_snapshot_is_rejected_before_loading_weights(tmp_path):
    folder = tmp_path / 'routing_code'
    folder.mkdir()
    (folder / 'native_router.py').write_text('# modified source\n')
    (tmp_path / 'routing.json').write_text(json.dumps(dict(
        policy='ridge_balanced_native_0.95',
        code_sha256={'routing_code/native_router.py': '0'*64})))
    with pytest.raises(ValueError, match='Routing source snapshot changed'):
        load_router(tmp_path, torch.device('cpu'))
