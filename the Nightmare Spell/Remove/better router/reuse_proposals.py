"""Evaluate a trained router using another trial's identical fixed proposals.

This avoids repeating the expensive legacy CLAHE planner. It always recomputes
native-router scores with the destination checkpoint. Destination training must
be finished, and no other writer may be running in that destination directory.
"""
import argparse
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
import torch

from experiment import digest
from fast_coverage import evaluate
from MOAB.routing import COORDS
from proposals import PRESETS
from router import NativeRouter, scores


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=here / 'run_001')
    parser.add_argument('--destination', type=Path, default=here / 'run_002')
    args = parser.parse_args()
    source = json.loads((args.source / 'manifest.json').read_text())
    destination = json.loads((args.destination / 'manifest.json').read_text())
    for key in ('files', 'split', 'inputs_sha256', 'annotation_sha256', 'code_sha256',
                'source_router_sha256', 'tile', 'stride', 'native_shape'):
        assert source[key] == destination[key], f'Incompatible proposal cache: {key}'
    history = json.loads((args.destination / 'training_history.json').read_text())
    assert len(history) == destination['epochs'], 'Router training is incomplete'
    torch.set_num_threads(2); cv2.setNumThreads(2)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint = torch.load(args.destination / 'native_router.pth', map_location=device, weights_only=True)
    assert checkpoint['manifest_sha256'] == digest(args.destination / 'manifest.json')
    model = NativeRouter().to(device).eval()
    model.load_state_dict(checkpoint['model'])
    shared = dict(np.load(args.source / 'cache/selections.npz'))
    images = np.load(args.destination / 'cache/images.npy', mmap_mode='r')
    labels = np.load(args.destination / 'cache/labels.npz')
    ids = {name: i for i, name in enumerate(destination['files'])}
    native = []
    for i, name in enumerate(shared['names'].tolist()):
        native.append(scores(model, images[ids[name]], COORDS, device))
        if (i+1) % 25 == 0 or i+1 == len(shared['names']):
            print(f'Recomputed 24-epoch router scores {i+1}/{len(shared["names"])}', flush=True)
    selected = dict(names=shared['names'], native_scores=np.array(native),
                    **{p: shared[p] for p in PRESETS})
    np.savez(args.destination / 'cache/selections.npz', **selected)
    shutil.copyfile(args.source / 'cache/legacy_coords.json', args.destination / 'cache/legacy_coords.json')
    provenance = dict(source=str(args.source.resolve()), destination=str(args.destination.resolve()),
                      reused='Only fixed detector masks and legacy CLAHE crop coordinates',
                      native_scores='Recomputed from destination trained checkpoint',
                      destination_router_sha256=digest(args.destination / 'native_router.pth'),
                      source_selections_sha256=digest(args.source / 'cache/selections.npz'),
                      compatible_manifests=True)
    (args.destination / 'proposal_cache_provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    report, _ = evaluate(args.destination, destination, images, labels['occupied'], labels['old_scores'],
                         float(labels['old_threshold']), selected)
    print('Completed', args.destination / 'REPORT.md', flush=True)
    print('Tuning-selected policy:', report['recommended_policy'], flush=True)


if __name__ == '__main__':
    main()
