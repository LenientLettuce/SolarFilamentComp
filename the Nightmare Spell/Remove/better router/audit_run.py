"""Verify split isolation, source immutability, and checkpoint provenance."""
import argparse
import hashlib
import json
from pathlib import Path

import torch


def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=here / 'run_002')
    args = parser.parse_args()
    manifest = json.loads((args.run / 'manifest.json').read_text())
    split = manifest['split']
    overlaps = {f'{left}/{right}': sorted(set(split[left]) & set(split[right]))
                for i, left in enumerate(split) for right in list(split)[:i]}
    checkpoint = torch.load(args.run / 'native_router.pth', map_location='cpu', weights_only=True)
    history = json.loads((args.run / 'training_history.json').read_text())
    source = here.parent / 'MOAB_50_50_validation_20261119/router.pth'
    audit = dict(split_sizes={k: len(v) for k, v in split.items()}, overlaps=overlaps,
                 all_splits_file_disjoint=not any(overlaps.values()),
                 original_router_unchanged=digest(source) == manifest['source_router_sha256'],
                 experiment_sources_unchanged={name: digest(here / name) == expected
                                              for name, expected in manifest['code_sha256'].items()},
                 checkpoint_matches_manifest=checkpoint['manifest_sha256'] == digest(args.run / 'manifest.json'),
                 completed_epochs=len(history), selected_epoch=checkpoint['epoch'],
                 selected_tuning_ap=checkpoint['tuning_tile_ap'],
                 native_router_sha256=digest(args.run / 'native_router.pth'),
                 gradient_training_split='train only; tuning uses inference_mode, calibration selects cutoffs, validation scores coverage',
                 segmenters_loaded=False)
    assert audit['all_splits_file_disjoint']
    assert audit['original_router_unchanged']
    assert all(audit['experiment_sources_unchanged'].values())
    assert audit['checkpoint_matches_manifest']
    assert audit['completed_epochs'] == manifest['epochs']
    (args.run / 'weights_audit.json').write_text(json.dumps(audit, indent=2) + '\n', encoding='utf8')
    print(json.dumps(audit, indent=2))


if __name__ == '__main__':
    main()
