"""Opt-in crop selection adapter. Leaves production inference untouched."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
from MOAB.routing import COORDS
from proposals import PRESETS, response_map, proposal_mask, tile_candidates
from coherent_proposals import PRESETS as RIDGE_PRESETS, ridge_response, ridge_mask
from router import NativeRouter, scores


class CropSelector:
    """Load a completed experiment and request native 256px crop coordinates.

    Explicit policy examples: 'native_0.995', 'sensitive_native_0.98',
    'detector_balanced'. This adapter does not run segmentation or blending.
    """
    def __init__(self, run_dir=HERE / 'run_002', policy='recommended', device=None):
        self.run_dir = Path(run_dir)
        if policy == 'recommended':
            report = json.loads((self.run_dir / 'coverage_report.json').read_text())
            policy = report['recommended_policy']
            ridge_report = self.run_dir / 'ridge_coverage_report.json'
            if ridge_report.exists():
                ridge = json.loads(ridge_report.read_text())
                candidate = ridge['selected_policy']
                if (candidate and ridge['results']['tuning'][candidate]['tiles']
                        < report['results']['tuning'][policy]['tiles']):
                    policy = candidate
        self.policy = policy
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.model = NativeRouter().to(self.device).eval()
        state = torch.load(self.run_dir / 'native_router.pth', map_location=self.device, weights_only=True)
        self.model.load_state_dict(state['model'])
        self.thresholds = json.loads((self.run_dir / 'thresholds.json').read_text())['thresholds']
        native_policies = ['native_' + target for target in self.thresholds]
        valid = native_policies + ['detector_' + p for p in PRESETS]
        valid += [p + '_' + n for p in PRESETS for n in native_policies]
        valid += list(RIDGE_PRESETS)
        valid += [p + '_' + n for p in RIDGE_PRESETS for n in native_policies]
        if policy not in valid:
            raise ValueError(f'Unknown policy {policy!r}; choose one of {valid}')

    def select(self, image):
        if image.shape != (2048, 2048) or image.dtype != np.uint8:
            raise ValueError('Expected a 2048x2048 uint8 grayscale image')
        keep = np.ones(len(COORDS), bool)
        if 'native_' in self.policy:
            target = self.policy.rsplit('_', 1)[-1]
            keep &= scores(self.model, image, COORDS, self.device) >= self.thresholds[target]
        preset = next((p for p in PRESETS if self.policy.startswith(p + '_')
                       or self.policy == 'detector_' + p), None)
        if preset:
            keep &= tile_candidates(proposal_mask(response_map(image), PRESETS[preset]), COORDS)
        ridge_preset = next((p for p in RIDGE_PRESETS if self.policy == p
                             or self.policy.startswith(p + '_native_')), None)
        if ridge_preset:
            keep &= tile_candidates(ridge_mask(ridge_response(image), RIDGE_PRESETS[ridge_preset]), COORDS)
        return [COORDS[i] for i in np.flatnonzero(keep)]
