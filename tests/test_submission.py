import numpy as np
import pytest
from pycocotools import mask as mask_utils

from pipeline.data import IMAGE_SIZE
from pipeline.submission import disjoint_rles, mask_to_counts, validate_submission


def test_disjoint_rles_preserves_uncontested_pixels_and_input_order():
    first = np.zeros((8, 8), dtype=np.uint8, order="F")
    first[1:4, 1:4] = 1
    higher_priority = np.zeros_like(first)
    higher_priority[3:6, 3:6] = 1
    duplicate = higher_priority.copy(order="F")
    rles = mask_utils.encode(np.stack([first, higher_priority, duplicate], axis=2).copy(order="F"))

    fixed = disjoint_rles(rles, [1, 0, 2])

    assert len(fixed) == 2
    np.testing.assert_array_equal(mask_utils.decode(fixed[0]), first & ~higher_priority)
    assert fixed[1] == rles[1]


def test_validator_checks_overlap_even_when_image_rows_are_interleaved(tmp_path):
    mask = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=bool)
    mask[10:12, 20:22] = True
    counts = mask_to_counts(mask)
    path = tmp_path / "submission.csv"
    valid = f"filament_id,segmentation_rle\nimage_a_1,{counts}\nimage_b_1,{counts}\n"
    path.write_text(valid, encoding="ascii")
    assert validate_submission(path)["rows"] == 2

    mask[10, 20] = False
    mask[12:14, 20:22] = True
    path.write_text(valid + f"image_a_2,{mask_to_counts(mask)}\n", encoding="ascii")
    with pytest.raises(ValueError, match="line 4: overlapping masks for image 'image_a'"):
        validate_submission(path)
