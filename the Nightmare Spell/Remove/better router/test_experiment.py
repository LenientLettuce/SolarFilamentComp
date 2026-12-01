"""Meaningful detector failure cases and coverage geometry checks."""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from pycocotools import mask as rle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from proposals import PRESETS, proposal_mask, response_map, tile_candidates
from router import NativeRouter
from experiment import coverage, make_manifest
from argparse import Namespace


def test_featureless_and_unstructured_noise_do_not_force_proposals():
    blank = np.full((512, 512), 128, np.uint8)
    assert not response_map(blank).any()
    rng = np.random.default_rng(42)
    noise = np.clip(128 + rng.normal(0, 3, blank.shape), 0, 255).astype(np.uint8)
    response = response_map(noise)
    assert all(not proposal_mask(response, config).any() for config in PRESETS.values())


def test_thin_dark_structure_survives_noise_and_support_rule():
    rng = np.random.default_rng(42)
    image = np.clip(128 + rng.normal(0, 3, (512, 512)), 0, 255).astype(np.uint8)
    cv2.line(image, (150, 200), (350, 260), 70, 5)
    mask = proposal_mask(response_map(image), PRESETS['balanced'])
    assert mask[225:235, 245:255].any()
    assert tile_candidates(mask, [(128, 128)]).item()
    isolated = np.zeros((512, 512), bool); isolated[200, 200] = True
    assert not tile_candidates(isolated, [(128, 128)]).item()


def test_instance_coverage_uses_union_without_double_counting_overlap():
    mask = np.zeros((2048, 2048), np.uint8)
    mask[100:110, 200:400] = 1
    encoded = rle.encode(np.asfortranarray(mask))
    fractions, areas = coverage([(0, 0), (0, 192)], [encoded])
    assert fractions.tolist() == [1.0]
    assert areas.tolist() == [2000]
    partial, _ = coverage([(0, 0)], [encoded])
    assert partial.item() == .28
    empty, _ = coverage([], [encoded])
    assert empty.item() == 0


def test_router_preserves_native_input_and_spatial_targets():
    model = NativeRouter().eval()
    with torch.inference_mode():
        logits, spatial = model(torch.zeros(2, 1, 256, 256), return_spatial=True)
    assert logits.shape == (2,)
    assert spatial.shape == (2, 1, 16, 16)
    assert torch.isfinite(logits).all()


def test_router_splits_are_file_disjoint_and_keep_original_validation():
    manifest = make_manifest(Namespace(seed=20261119, epochs=8))
    splits = list(manifest['split'].values())
    assert sorted(map(len, splits)) == [60, 60, 106, 481]
    assert sum(map(len, splits)) == len(set(sum(splits, [])))


def test_sparse_foreground_coverage_matches_dense_on_real_calibration_masks():
    from pipeline.data import load_coco
    from pipeline.evaluate import ground_truth
    manifest = make_manifest(Namespace(seed=20261119, epochs=8))
    names = manifest['split']['calibration'][:3]
    truth = ground_truth(load_coco(), names)
    covered = np.zeros((2048, 2048), bool)
    covered[:1200, 300:1450] = True
    checked = 0
    for drawings in truth.values():
        for drawing in drawings:
            for instance in drawing:
                binary = rle.decode(instance).astype(bool)
                yy, xx = np.nonzero(binary)
                assert covered[binary].mean() == covered[yy, xx].mean()
                checked += 1
    assert checked > 0


def test_coherent_detector_keeps_dark_ridge_without_noise_quota():
    from coherent_proposals import ridge_response, ridge_mask, PRESETS as RIDGE_PRESETS
    rng = np.random.default_rng(53)
    image = np.clip(128 + rng.normal(0, 3, (2048, 2048)), 0, 255).astype(np.uint8)
    response = ridge_response(image)
    assert not ridge_mask(response, RIDGE_PRESETS['ridge_balanced']).any()
    cv2.line(image, (600, 900), (1400, 1100), 70, 7)
    response = ridge_response(image)
    assert all(ridge_mask(response, config)[990:1010, 990:1010].any()
               for config in RIDGE_PRESETS.values())
