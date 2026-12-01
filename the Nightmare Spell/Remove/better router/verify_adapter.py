"""Verify opt-in inference coordinates exactly match scored cached policies."""
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from inference import CropSelector
from experiment import digest
from MOAB.routing import COORDS
from coherent_proposals import PRESETS


def main():
    torch.set_num_threads(2); cv2.setNumThreads(2)
    here = Path(__file__).resolve().parent
    run = here / 'run_002'
    manifest = json.loads((run / 'manifest.json').read_text())
    ridge_report = json.loads((run / 'ridge_coverage_report.json').read_text())
    assert ridge_report['detector_code_sha256'] == digest(here / 'coherent_proposals.py')
    assert ridge_report['source_router_sha256'] == digest(run / 'native_router.pth')
    ridge = np.load(run / 'cache/ridge_selections.npz')
    selected = np.load(run / 'cache/selections.npz')
    images = np.load(run / 'cache/images.npy', mmap_mode='r')
    slots = {n: i for i, n in enumerate(selected['names'].tolist())}
    ridge_slots = {n: i for i, n in enumerate(ridge['names'].tolist())}
    results = []
    for requested in ('native_0.95', 'ridge_balanced_native_0.95', 'recommended'):
        selector = CropSelector(run, requested)
        policy = selector.policy
        target = policy.rsplit('_', 1)[-1]
        for name in manifest['split']['calibration'][:3]:
            keep = selected['native_scores'][slots[name]] >= selector.thresholds[target]
            preset = next((p for p in PRESETS if policy.startswith(p + '_native_')), None)
            if preset:
                keep &= ridge[preset][ridge_slots[name]]
            expected = [COORDS[i] for i in np.flatnonzero(keep)]
            actual = selector.select(images[manifest['files'].index(name)])
            assert actual == expected, (policy, name, len(actual), len(expected))
            results.append(dict(policy=policy, filename=name, tiles=len(actual), exact_match=True))
    audit = dict(checks=len(results), all_exact_matches=True,
                 evaluation_code_sha256=digest(here / 'fast_coverage.py'),
                 refined_detector_sha256=digest(here / 'coherent_proposals.py'), results=results)
    (run / 'adapter_verification.json').write_text(json.dumps(audit, indent=2) + '\n')
    print('9 exact adapter/cache matches; refined detector and router hashes verified.')


if __name__ == '__main__':
    main()
