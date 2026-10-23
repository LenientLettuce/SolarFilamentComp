"""Check inference-only relationship plots and unambiguous region-growth accounting."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault('MPLBACKEND', 'Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import test_unet3plus_confidence_refinement_notebook as comparison
from test_unet3plus_fine_structure_notebook import execute


def fixture(root, enabled=False):
    ns, sources = comparison.fixture(root, enabled=enabled)
    execute(ns, sources['relationship_helpers'])
    return ns


class ConfidenceRelationshipsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def tearDown(self):
        plt.close('all')

    def test_growth_matches_annotation_precision_and_preserves_seed_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            ns = fixture(Path(tmp))
            probability = np.zeros((12, 15), np.float32)
            truth = np.zeros_like(probability)
            truth[2:5, 2:5] = 1
            probability[2:5, 2:5] = .4
            probability[3, 5] = .4
            probability[7:10, 9:12] = .4
            probability[3, 3] = probability[8, 10] = .95
            quality = np.zeros_like(probability)
            quality[3, 3], quality[8, 10] = .8, .1
            refined = np.zeros_like(probability)
            refined[2:5, 2:5] = .9
            refined[3, 5] = .9
            refined[10, 1] = .9  # new island without a surviving seed
            regions, thresholds, learned, summary = ns['measure_learned_refinement'](
                probability, refined, truth, quality, growth_thresholds=(.35,))
            self.assertEqual(len(regions), 2)
            self.assertEqual(regions[0]['region_precision'], 1)
            self.assertAlmostEqual(regions[0]['target_coverage'], 1 / 9)
            self.assertTrue(np.isnan(regions[1]['target_coverage']))
            self.assertAlmostEqual(regions[0]['learned_quality'], .8)
            self.assertEqual(thresholds[0]['useful_pixels'], 8)
            self.assertEqual(thresholds[0]['harmful_pixels'], 1)
            self.assertEqual(learned[0]['useful_pixels'], 8)
            self.assertEqual(learned[0]['harmful_pixels'], 1)
            self.assertEqual(learned[1]['added_pixels'], 0)
            self.assertTrue(learned[1]['seed_erased'])
            self.assertEqual(summary['erased_seeds'], 1)
            self.assertEqual(summary['unattached_new_components'], 1)
            self.assertEqual(summary['unattached_added_false'], 1)

    def test_mergers_splits_and_pixel_weighted_bins(self):
        with tempfile.TemporaryDirectory() as tmp:
            ns = fixture(Path(tmp))
            probability = np.zeros((7, 9), np.float32)
            probability[3, 1] = probability[3, 7] = .9
            refined = probability.copy()
            refined[3, 1:8] = .9
            _, _, learned, _ = ns['measure_learned_refinement'](
                probability, refined, np.zeros_like(probability), probability)
            self.assertTrue(all(row['merged'] for row in learned))
            self.assertTrue(all(row['added_pixels'] == 5 for row in learned))
            # One initial region split into two final components should be measured once.
            probability[3, 1:8] = .9
            refined[3, 4] = 0
            _, _, learned, _ = ns['measure_learned_refinement'](
                probability, refined, np.zeros_like(probability), probability)
            self.assertEqual(len(learned), 1)
            self.assertEqual(learned[0]['refined_components'], 2)
            self.assertFalse(learned[0]['merged'])
            self.assertEqual(learned[0]['added_pixels'], 0)
            rows = pd.DataFrame([
                dict(method='refiner', region_id=1, learned_quality=.8, merged=False, useful_pixels=1, harmful_pixels=0, added_pixels=1),
                dict(method='refiner', region_id=2, learned_quality=.8, merged=False, useful_pixels=0, harmful_pixels=9, added_pixels=9),
                dict(method='refiner', region_id=3, learned_quality=.8, merged=True, useful_pixels=100, harmful_pixels=0, added_pixels=100)])
            bins = ns['relationship_growth_bins'](rows, 'learned_quality', ['method'])
            self.assertEqual(len(bins), 10)
            populated = bins[bins.added_pixels > 0].iloc[0]
            self.assertEqual(populated.region_rows, 2)
            self.assertEqual(populated.added_pixels, 10)
            self.assertAlmostEqual(populated.growth_precision, .1)
            self.assertTrue(bins.loc[bins.added_pixels == 0, 'growth_precision'].isna().all())

    def test_saved_checkpoints_inference_only_and_exact_validation_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            ns = fixture(Path(tmp), enabled=True)
            output = ns['OUTPUT_DIR']
            for name in ['baseline', 'confidence']:
                model = ns['initialize_model'](name)
                with torch.no_grad():
                    model.output.weight.zero_()
                    model.output.bias.fill_(2)
                    if name == 'confidence':
                        model.refinement_trained.fill_(True)
                ns['save_checkpoint'](output / f'{name}_best.pt', model, name, 1, {})
            with (patch.object(torch, 'compile', side_effect=AssertionError('No compilation')),
                  patch.object(torch.optim, 'Adam', side_effect=AssertionError('No training'))):
                result = ns['analyze_confidence_relationships'](output, batch_size=2)
            regions = result['regions']
            self.assertEqual(set(regions.sample_id), set(ns['staged_split']['evaluation']))
            self.assertEqual(set(regions.model), {'baseline', 'confidence_initial', 'confidence_refined'})
            self.assertEqual(len(result['learned_growth']), 2)
            settings = json.loads((result['output'] / 'settings.json').read_text())
            self.assertEqual(settings['validation_tiles'], 2)
            for filename in ['probability_confidence_and_growth.png', 'learned_quality_confidence_and_growth.png',
                             'regions.csv', 'threshold_growth.csv', 'learned_refinement_growth.csv',
                             'probability_growth_bins.csv', 'learned_quality_growth_bins.csv']:
                self.assertGreater((result['output'] / filename).stat().st_size, 0)


if __name__ == '__main__':
    unittest.main()
