"""Regression checks for small-mask eligibility and organizer scoring."""

import numpy as np
from pycocotools import mask as coco_mask

from inference_round2.candidates import build_bank, encode_region, pairwise_containment
from inference_round2.evaluation import Frame, counts, overlaps
from inference_round2.verifier import select
from pipeline.evaluate import score_drawing


def test_sparse_rle_preserves_pixels_at_the_frame_border():
    expected = np.zeros((20, 24), np.uint8)
    mask = np.array([[1, 1, 1], [1, 0, 1]], np.uint8)
    expected[-2:, -3:] = mask
    encoded = encode_region(mask, 21, 18, expected.shape)
    np.testing.assert_array_equal(coco_mask.decode(encoded), expected)


def test_exactly_200_pixels_eligible_and_overlapping_versions_are_suppressed():
    image = np.full((128, 128), 100, dtype=np.uint8)
    prob = np.zeros_like(image, dtype=np.float32)
    prob[20:30, 15:35] = .95
    prob[70:80, 50:70] = .95
    prob[70, 50] = 0  # second core is 199 pixels
    blank = np.zeros_like(prob)
    bank = build_bank(image, prob, blank, blank, use_extra=False)
    assert bank.areas.min() == 200
    assert not bank.baseline.any()
    quality = np.where(bank.areas == 200, .6, .1)
    keep = select(bank.areas, pairwise_containment(bank), quality,
                  dict(floor=200, score=.18, small_score=.18, containment=.55), bank.native)
    assert bank.areas[keep].tolist() == [200]


def test_counts_match_organizer_and_skip_empty_drawings():
    image = np.full((128, 128), 100, dtype=np.uint8)
    prob = np.zeros_like(image, dtype=np.float32)
    prob[20:30, 15:35] = .95
    blank = np.zeros_like(prob)
    bank = build_bank(image, prob, blank, blank, use_extra=False)
    truth = [[bank.rles[0]], []]
    iou, sizes, areas = overlaps(bank, truth)
    frame = Frame("test", bank, pairwise_containment(bank), iou, sizes, areas)
    keep = bank.unrestricted
    expected = score_drawing(truth[0], [bank.rles[i] for i in np.flatnonzero(keep)])
    np.testing.assert_array_equal(counts(frame, keep)[:4], [expected["tp"], expected["fp"],
                                                           expected["fn"], sum(expected["ious"])])
