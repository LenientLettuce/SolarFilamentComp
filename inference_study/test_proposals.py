import cv2
import numpy as np
import torch

from inference_study.evidence import keep_with_evidence
from inference_study.manual_heads import copy_head
from inference_study.proposals import ridge_crops
from inference_study.ranked_inference import blend_local, combined_labels, mask_support
from inference_study.rescue import component_elongation


def test_ridge_proposals_center_dark_line_and_respect_existing_coverage():
    image = np.full((512, 512), 20, dtype=np.uint8)
    cv2.circle(image, (256, 256), 220, 140, -1)
    cv2.line(image, (258, 248), (296, 266), 128, 3)
    crops = ridge_crops(image, budget=1)
    assert len(crops) == 1
    y, x = crops[0]
    assert abs(y + 128 - 257) < 25
    assert abs(x + 128 - 277) < 25
    assert crops[0] not in ridge_crops(image, known=crops, budget=1)
    assert ridge_crops(np.full_like(image, 140), budget=24) == []


def test_small_mask_admission_uses_shape_and_confidence():
    config = dict(feature="elongation", level=2.2, area=475, small_area=350,
                  confidence=.89, screen_below=900)
    areas = np.array([349, 350, 400, 475, 600, 900])
    features = dict(elongation=np.array([3., 2.3, 2.3, 2.2, 2.1, 1.]),
                    confidence=np.array([.95, .89, .88, .71, .95, .71]))
    np.testing.assert_array_equal(keep_with_evidence(areas, features, config),
                                  [False, True, False, True, False, True])


def test_elongation_is_rotation_invariant():
    labels = np.zeros((32, 32), dtype=np.int32)
    labels[1:4, 2:22] = 1
    labels[15:23, 15:23] = 2
    areas = np.bincount(labels.ravel())[1:]
    elongation = component_elongation(labels, areas)
    np.testing.assert_allclose(elongation, component_elongation(np.rot90(labels), areas))
    assert elongation[0] > 2.2
    assert elongation[1] == 1.


def test_added_views_leave_distant_baseline_probabilities_untouched():
    base = np.full((160, 160), .2, dtype=np.float32)
    extra = np.full_like(base, .8)
    refined = blend_local(base, extra, [(80, 80)])
    assert refined[0, 0] == base[0, 0]
    assert refined[80, 80] > base[80, 80]
    assert refined[80, 80] < extra[80, 80]
    assert blend_local(np.zeros_like(base), extra, [(80, 80)])[80, 80] == extra[80, 80]


def test_mask_support_uses_only_nearby_proposals():
    labels = np.zeros((80, 80), dtype=np.int32)
    labels[15:18, 15:18] = 1
    labels[60:63, 60:63] = 2
    proposals = (np.array([[16, 16], [45, 15]]), np.array([.7, .9]))
    np.testing.assert_allclose(mask_support(labels, np.array([9, 9]), proposals), [.7, 0.])


def test_rescue_keeps_large_prediction_and_requires_proposal_support_for_small_one():
    base = np.zeros((100, 100), dtype=np.float32)
    base[5:25, 5:33] = .92
    base[70:78, 35:80] = .95
    config = dict(mode="ranked_rescue", threshold=.75, screen_below=1000, screen_elongation=1.8,
                  screen_support=.4, elongation=2.2, small_area=350, confidence=.89,
                  small_support=.75, native_support=.25)
    centers = np.array([[14, 18], [73, 57]])
    labels, keep = combined_labels(base, base, (centers, np.array([.9, .85])), config)
    assert keep[labels[14, 18]-1]
    assert keep[labels[73, 57]-1]
    labels, keep = combined_labels(base, base, (centers, np.array([.9, .7])), config)
    assert keep[labels[14, 18]-1]
    assert not keep[labels[73, 57]-1]


def test_manual_head_scaling_preserves_the_original_parameters():
    head = torch.nn.Conv2d(3, 1, 3)
    original = {name: tensor.clone() for name, tensor in head.state_dict().items()}
    edited = copy_head(head, .8, .35)
    torch.testing.assert_close(edited.weight, original["weight"]*.8)
    torch.testing.assert_close(edited.bias, original["bias"]*.8+.35)
    for name, tensor in head.state_dict().items():
        torch.testing.assert_close(tensor, original[name])
