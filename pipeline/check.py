"""Self-tests for the parts that fail silently: RLE orientation, stitching, PQ, CSV format.

    python -m pipeline.check
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from pipeline.evaluate import encode, score
from pipeline.predict import predict_probability, probability_to_instances
from pipeline.submission import counts_to_mask, mask_to_counts, validate_submission, write_submission


class Echo(nn.Module):
    """Fake model whose sigmoid output equals its input, so stitching must return the image."""

    def forward(self, x):
        return torch.logit(x.clamp(1e-6, 1 - 1e-6))


def check_rle_orientation():
    mask = np.zeros((2048, 2048), dtype=bool)
    mask[10:20, 100:400] = True  # wide, not tall: a transposed decode would differ
    assert np.array_equal(counts_to_mask(mask_to_counts(mask)), mask)


def check_stitching():
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, (2048, 2048), dtype=np.uint8)
    for stride in (512, 384, 256):
        prob = predict_probability(Echo(), image, stride=stride)
        assert np.abs(prob - image / 255.0).max() < 1e-4, f"stitching broken at stride {stride}"


def check_instances():
    prob = np.zeros((2048, 2048), dtype=np.float32)
    prob[100:110, 100:200] = 0.9   # 1000 px filament
    prob[500:503, 500:503] = 0.9   # 9 px speck
    assert len(probability_to_instances(prob, 0.5, min_area=0)) == 2
    assert len(probability_to_instances(prob, 0.5, min_area=50)) == 1


def check_pq():
    a = np.zeros((2048, 2048), dtype=bool); a[0:50, 0:50] = True
    b = np.zeros((2048, 2048), dtype=bool); b[300:320, 300:400] = True
    gt = {"img": [[encode(a), encode(b)]]}
    assert score({"img": [encode(a), encode(b)]}, gt)["pq"] == 1.0
    empty = score({}, gt)
    assert empty["pq"] == 0.0 and empty["fn"] == 2
    half = np.zeros_like(a); half[0:50, 0:20] = True  # IoU 0.4: below threshold -> FP + FN
    r = score({"img": [encode(half), encode(b)]}, gt)
    assert (r["tp"], r["fp"], r["fn"]) == (1, 1, 1) and abs(r["pq"] - 1 / 2) < 1e-9


def check_submission():
    mask = np.zeros((2048, 2048), dtype=bool); mask[5:40, 900:1300] = True
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "submission.csv"
        assert write_submission({"20150125172714Mh": [mask_to_counts(mask)], "20170501024112Bh": []}, path) == 1
        summary = validate_submission(path, ["20150125172714Mh", "20170501024112Bh"])
        assert summary["rows"] == 1
        line = path.read_text().splitlines()[1]
        assert line.startswith("20150125172714Mh_1,") and '"' not in line
        assert np.array_equal(counts_to_mask(line.split(",")[1]), mask)


if __name__ == "__main__":
    for check in (check_rle_orientation, check_stitching, check_instances, check_pq, check_submission):
        check()
        print(f"ok  {check.__name__}")
