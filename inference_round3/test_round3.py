import numpy as np

from inference_round3.audit import band_counts
from inference_round3.candidates import split_probability
from inference_round3.edits import Anchors, edit


def test_edit_preserves_other_size_predictions_and_blocks_conflicting_rescue():
    areas = np.array([450, 900, 1100, 3100, 1300])
    keep = np.array([True, True, False, True, False])
    containment = np.eye(len(areas))
    containment[0, 2] = containment[2, 0] = .60
    quality = np.array([.00, .00, .95, .00, .72])
    rule = dict(add=.20, drop=.10, margin=.20, swap_floor=.20, extra=True)
    actual = edit(Anchors(areas, containment, np.zeros(len(areas)), keep), quality, rule)
    np.testing.assert_array_equal(actual, [True, False, False, True, True])


def test_size_attribution_keeps_organizer_pooled_counts():
    overlaps = np.array([[.70, 0., 0.], [0., .51, .50], [0., 0., 0.]])
    rows = band_counts(overlaps, np.array([500, 3000, 4200]), np.array([499, 3000, 3001]), [2, 1])
    np.testing.assert_allclose(rows.sum(axis=0), [2, 4, 1, 1.21])
    np.testing.assert_allclose(rows[0], [1, 0, 0, .70])
    np.testing.assert_allclose(rows[-1], [0, 2, 1, 0.])


def test_split_requires_two_separated_supported_centers():
    probability = np.zeros((96, 96), dtype=np.float32)
    probability[18:76, 25:70] = .75
    proposals = np.array([[30, 32, .40, 50, 36], [64, 60, .40, 50, 36]], np.float32)
    np.testing.assert_array_equal(split_probability(probability, proposals[:1]), probability)
    split = split_probability(probability, proposals)
    assert 0 < (split == .75).sum() < (probability == .75).sum()
    assert split[30, 32] == split[64, 60] == .75


def test_boundary_guard_retains_original_mask_even_against_higher_scoring_alternative():
    areas = np.array([530, 690])
    original = np.array([True, False])
    containment = np.array([[1., .64], [.64, 1.]])
    quality = np.array([.10, .90])
    rule = dict(add=.20, drop=.20, margin=.10, swap_floor=.20, extra=True, guard_below=550)
    keep = edit(Anchors(areas, containment, np.zeros(2), original), quality, rule)
    np.testing.assert_array_equal(keep, original)
