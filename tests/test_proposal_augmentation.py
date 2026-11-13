import numpy as np
from pycocotools import mask as coco_mask

from pipeline.proposal_detector import CENTER_SIZE, make_targets, sample
from pipeline.proposal_scorers import labels
from pipeline.proposal_training import orient_array
from pipeline.train_proposals import native_peaks, oriented_masks, scorer_views


def test_detector_quarter_turn_keeps_center_and_swaps_dimensions():
    images = np.zeros((1, 2, 4 * CENTER_SIZE, 4 * CENTER_SIZE), dtype=np.uint8)
    targets = np.zeros((1, 3, CENTER_SIZE, CENTER_SIZE), dtype=np.float32)
    targets[0, :, 2, 5] = (1, 3, 7)
    images[0, 0, 8:12, 20:24] = 255
    image_batch, target_batch = sample(images, targets, [0], crop=32,
                                       coords=np.array([[0, 0]]), orientations=np.array([[1, 0, 2, 3]]))
    np.testing.assert_array_equal(image_batch[0, 0, ::4, ::4] > 0, target_batch[0, 0] > 0)
    np.testing.assert_array_equal(target_batch[0, :, 2, 2], [1, 7, 3])


def test_scorer_views_align_masks_and_centers():
    views = list(scorer_views(["a", "b"]))
    assert views[:2] == [("a", 0), ("b", 0)]
    assert all(len({orientation for name, orientation in views if name == frame}) == 4 for frame in ("a", "b"))
    mask = np.zeros((32, 32), dtype=np.uint8)
    mask[4:8, 12:21] = 1
    drawing = [[coco_mask.encode(np.asfortranarray(mask))], []]
    point = np.zeros_like(mask)
    point[4, 12] = 1
    for orientation in range(8):
        actual = coco_mask.decode(oriented_masks(drawing, orientation)[0][0])
        np.testing.assert_array_equal(actual, orient_array(mask, orientation))
        y, x = np.argwhere(orient_array(point, orientation))[0]
        width, height = (4, 9) if orientation % 2 else (9, 4)
        peak = native_peaks(np.array([[y, x, .8, width, height]]), orientation, 32)
        np.testing.assert_array_equal(peak, [[4, 12, .8, 9, 4]])


def test_annotation_order_and_empty_drawings():
    wide = dict(bbox=[40, 64, 48, 16], area=768)
    tall = dict(bbox=[56, 48, 16, 48], area=768)
    forward = make_targets([wide, tall, wide], min_area=200)
    np.testing.assert_array_equal(forward, make_targets([tall, wide], min_area=200))
    np.testing.assert_allclose(forward[1:, 9, 8], np.log1p([4, 4]))
    peak = np.array([[72, 64, .8, 48, 16]])
    np.testing.assert_allclose(labels(peak, [[wide], []], include_empty=True), [[.5, .5, .5]])
