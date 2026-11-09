"""Production wiring: cleaner crops, bridge/area order, PQ sweep and JSON reuse."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from pipeline import predict
from pipeline.components import centered_seed_coords
from pipeline.evaluate import sweep, score, encode
from pipeline.inference_settings import DEFAULT_BRIDGE, DEFAULT_COMPONENT_SELECTION, bridge_settings


class PipelineInferenceTests(unittest.TestCase):
    def fixture(self):
        prob = np.zeros((64, 64), 'float32')
        prob[20:30, 5:15] = .9
        prob[20:30, 25:35] = .9
        prob[23:27, 15:25] = .4
        return prob

    def test_bridge_before_area_filter_and_legacy_api(self):
        prob = self.fixture()
        self.assertEqual(len(predict.probability_to_instances(prob, .65, 200)), 0)
        masks = predict.probability_to_instances(prob, .65, 200, bridge=DEFAULT_BRIDGE)
        self.assertEqual(len(masks), 1)
        self.assertTrue(masks[0][prob >= .65].all())

    def test_joint_sweep_matches_coco_reference_for_every_candidate(self):
        prob = self.fixture()
        gt = {'image': [[encode(prob >= .3)], [encode(prob >= .65)]]}
        bridges = [None, DEFAULT_BRIDGE,
                   {**DEFAULT_BRIDGE, 'max_gap': 8},
                   {**DEFAULT_BRIDGE, 'seed_min_area': 200},
                   {**DEFAULT_BRIDGE, 'low_threshold': .5},
                   {**DEFAULT_BRIDGE, 'bridge_radius': 0, 'path_box_margin': 2}]
        table = sweep({'image': prob}, gt, [.65, .8], [0, 100, 220], [0, 1], bridges,
                      [dict(min_area=50, mean_confidence=.85)])
        self.assertTrue(table['small_mask_enabled'].any())
        self.assertNotIn('matched_dice_mean', table)
        for row in table.to_dict('records'):
            bridge = {k: row['bridge_'+k] for k in DEFAULT_BRIDGE}
            rescue = (dict(min_area=row['small_min_area'], mean_confidence=row['small_mean_confidence'])
                      if row['small_mask_enabled'] else None)
            masks = predict.probability_to_instances(prob, row['threshold'], row['min_area'], row['close_px'], bridge, rescue)
            reference = score({'image': [encode(m) for m in masks]}, gt)
            for key in ['pq', 'sq', 'rq', 'tp', 'fp', 'fn', 'one_to_many', 'many_to_one']:
                self.assertAlmostEqual(row[key], reference[key], places=12)

    def test_adaptive_crops_continue_across_tile_edge(self):
        class Echo(torch.nn.Module):
            def forward(self, batch):
                return 20 * (batch - .5)

        image = np.zeros((32, 64), np.uint8)
        image[5:9, 9:27] = 255
        candidate = np.zeros_like(image, dtype=bool)
        candidate[6, 10] = True
        options = dict(tile=16, stride=16, tta=False, candidate_mask=candidate, inference_mode='grid', return_coords=True)
        base, coords = predict.predict_probability(Echo(), image, **options)
        config = dict(shift=4, min_edge_run=3, trigger_min_area=4, trigger_bridge={'enabled': False})
        refined, shifted = predict.predict_probability(Echo(), image, **options, adaptive=config)
        self.assertEqual(coords, [(0, 0)])
        self.assertEqual(shifted, [(0, 0), (0, 4), (0, 8)])
        self.assertTrue((refined[5:9, 16:24] > .99).all())
        self.assertFalse(base[:, 16:].any())
        self.assertFalse(refined[:, 24:].any())

    def test_rescue_requires_both_area_and_confidence(self):
        prob = np.zeros((32, 32), np.float32)
        prob[:4, :4] = .99
        prob[6:10, :4] = .9
        prob[12:14, :2] = .99
        prob[18:24, :5] = .8
        _, areas = predict.probability_to_labels(prob, .7, 25,
                                                small_mask=dict(min_area=10, mean_confidence=.98))
        np.testing.assert_array_equal(areas, [16, 30])

    def test_crop_planner_matches_selected_experiment(self):
        image = np.zeros((512, 512), 'uint8')
        base = np.zeros_like(image, bool)
        base[10:20, 10:20] = True
        base[300:303, 300:303] = True  # isolated small base candidate
        seeds = np.zeros_like(base)
        seeds[260:270, 30:40] = True
        seeds[400:404, 400:404] = True  # isolated small seed
        groups = [dict(centers=[(y,x) for y in range(260,270) for x in range(30,40)], strength=20),
                  dict(centers=[(y,x) for y in range(400,404) for x in range(400,404)], strength=10)]
        expected = [(0,0)] + centered_seed_coords(image.shape, [groups[0]], [(0,0)], 32, 256)
        with patch('pipeline.components.select_component_mask', return_value=base), \
             patch('pipeline.predict.seed_regions', return_value=(seeds, seeds, groups)):
            actual = predict.inference_tile_coords(image)
            legacy = predict.inference_tile_coords(image, component_selection={'enabled': False})
        self.assertEqual(actual, expected)
        self.assertNotEqual(actual, legacy)

    def test_saved_and_legacy_prediction_settings(self):
        for modern in [False, True]:
            with self.subTest(modern=modern), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                settings = dict(threshold=.65, min_area=475, close_px=0)
                if modern:
                    settings.update(component_selection=DEFAULT_COMPONENT_SELECTION, bridge=DEFAULT_BRIDGE, batch_size=3,
                                    adaptive={'shift': 64}, small_mask={'min_area': 200, 'mean_confidence': .98})
                path = root/'settings.json'
                path.write_text(json.dumps(settings))
                with patch.object(predict, 'load_checkpoint', return_value=(None, {})), \
                     patch.object(predict, 'list_images', return_value=[]), \
                     patch.object(predict, 'predict_counts', return_value={}) as call:
                    predict.main(['--checkpoint', 'dummy', '--postprocess', str(path), '--out', str(root/'out.csv')])
                self.assertEqual(call.call_args.kwargs['component_selection']['enabled'], modern)
                self.assertEqual(call.call_args.args[3]['bridge']['enabled'], modern)
                self.assertEqual(call.call_args.kwargs['batch_size'], 3 if modern else 4)
                self.assertEqual(bool(call.call_args.kwargs['adaptive']), modern)
                self.assertEqual(call.call_args.args[3].get('small_mask'), settings.get('small_mask'))

    def test_invalid_bridge_parameters_fail_before_mask_creation(self):
        for config in [dict(low_threshold=.7), dict(max_gap=1.5), dict(bridge_radius=-1)]:
            with self.assertRaises(ValueError):
                bridge_settings(config, .65)


if __name__ == '__main__':
    unittest.main()
