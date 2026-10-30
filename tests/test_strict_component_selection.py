import unittest

import numpy as np

from pipeline.components import filter_small_components, restrict_groups


class SelectionTests(unittest.TestCase):
    def test_large_isolated_small_and_close_pair(self):
        mask = np.zeros((100, 100), bool)
        mask[5:15, 5:15] = True  # exactly 100
        mask[60:63, 5:8] = True  # isolated
        mask[40:43, 40:43] = True
        mask[40:43, 54:57] = True  # closest centers 12 apart
        kept, stats = filter_small_components(mask)
        self.assertTrue(kept[5:15, 5:15].all())
        self.assertFalse(kept[60:63, 5:8].any())
        self.assertTrue(kept[40:43, 40:43].all())
        self.assertTrue(kept[40:43, 54:57].all())
        self.assertEqual(stats['components_after'], 3)
        self.assertFalse((kept & ~mask).any())
        hard, _ = filter_small_components(mask, neighbor_gap=0)
        self.assertEqual(int(hard.sum()), 100)

    def test_above_distance_boundary_and_empty(self):
        mask = np.zeros((50, 50), bool)
        mask[5:8, 5:8] = True
        mask[5:8, 20:23] = True  # closest distance 13
        kept, _ = filter_small_components(mask)
        self.assertFalse(kept.any())
        kept, _ = filter_small_components(np.zeros_like(mask))
        self.assertFalse(kept.any())

    def test_seed_groups_only_use_retained_centers(self):
        mask = np.zeros((10, 10), bool)
        mask[2, 2] = True
        groups = [dict(centers=[(2,2), (3,3)], strength=10), dict(centers=[(4,4)], strength=5)]
        result = restrict_groups(groups, mask)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]['centers'], [(2,2)])
        self.assertEqual(groups[0]['centers'], [(2,2), (3,3)])



if __name__ == '__main__':
    unittest.main()
