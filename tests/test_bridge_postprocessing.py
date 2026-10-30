"""Behavior checks for supported bridges and area-filter ordering."""
import unittest

import numpy as np

from pipeline.bridge_postprocessing import (candidate_bridges, supported_path, add_bridges,
                                           filtered_labels, probability_to_bridged_instances)


class BridgeTests(unittest.TestCase):
    def fixture(self):
        prob = np.zeros((40, 60), 'float32')
        prob[15:25, 5:15] = .9
        prob[15:25, 30:40] = .9
        prob[18:22, 15:30] = .45
        return prob

    def test_supported_bridge_rescues_subcutoff_chunks(self):
        prob = self.fixture()
        high, pairs = candidate_bridges(prob, max_gap=24)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(len(filtered_labels(high, 200)[1]), 0)
        pair = pairs[0]
        path = supported_path(prob, pair[1], pair[2], .4, 24)
        self.assertIsNotNone(path)
        joined = add_bridges(prob, high, [path], .4)
        self.assertEqual(len(filtered_labels(joined, 200)[1]), 1)
        self.assertTrue(joined[high].all())
        self.assertTrue((prob[joined & ~high] >= .4).all())
        self.assertIsNone(supported_path(prob, pair[1], pair[2], .5, 24))
        self.assertEqual(len(probability_to_bridged_instances(prob, min_area=200)), 1)

    def test_distant_chunks_are_not_candidates(self):
        high, pairs = candidate_bridges(self.fixture(), max_gap=12)
        self.assertFalse(pairs)

    def test_no_bridge_means_no_growth(self):
        prob = self.fixture()
        high, _ = candidate_bridges(prob)
        np.testing.assert_array_equal(add_bridges(prob, high, [], .3), high)


if __name__ == '__main__':
    unittest.main()
