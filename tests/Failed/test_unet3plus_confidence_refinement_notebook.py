"""Smoke/regression checks for stable quality learning and matched frozen refiners."""
import ast
import json
import os
from pathlib import Path
import tempfile
import unittest

os.environ.setdefault('MPLBACKEND', 'Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import torch

import test_unet3plus_fine_structure_notebook as reference

NOTEBOOK = Path(__file__).with_name('Filament_UNet3Plus_Confidence_Refinement_Comparison.ipynb')


def fixture(root, enabled=True, cuda=False):
    images = root / 'dataset' / 'train' / 'train_images'
    images.mkdir(parents=True)
    records, annotations = [], []
    for i in range(9):
        name = f'frame_{i}.png'
        image = np.random.default_rng(i).integers(80, 180, (32, 32), dtype=np.uint8)
        image[12:15, 2:28] = 70
        Image.fromarray(image).save(images / name)
        records.append(dict(id=str(i), file_name=name, height=32, width=32))
        annotations.append(dict(image_id=str(i), segmentation=[[2, 12, 27, 12, 27, 14, 2, 14]]))
    annotation = images.parent / 'MAGFiLO_1.0_Annotations_kaggle2026_train.json'
    annotation.write_text(json.dumps(dict(images=records, annotations=annotations)))
    split = root / 'split.json'
    split.write_text(json.dumps(dict(train=[f'frame_{i}.png' for i in range(5)],
                                    val=[f'frame_{i}.png' for i in range(5, 9)])))
    notebook = json.loads(NOTEBOOK.read_text(encoding='utf-8'))
    sources = {c['metadata']['tags'][0]: ''.join(c['source']) for c in notebook['cells'] if c['cell_type'] == 'code'}
    ns = {'__name__': '__main__'}
    settings = dict(kaggle=False, DATASET_ROOT=str(images.parent.parent),
                    OUTPUT_ROOT_OVERRIDE=str(root / 'outputs'), CACHE_DIR_OVERRIDE=str(root / 'cache'),
                    SPLIT_OVERRIDE=str(split), RUN_FRACTION=1. if enabled else 0.,
                    BASE_CHANNELS=1, CAT_CHANNELS=1, TILE_SIZE=32, BATCH_SIZE=4, MICROBATCH_SIZE=2,
                    NUM_EPOCHS=2, QUALITY_EPOCHS=2, TIME_BUDGET_MINUTES=None,
                    USE_AMP=cuda, COMPILE_MODEL=False, TRAIN_BASELINE=False,
                    EXISTING_BASELINE_CHECKPOINT=str(root / 'baseline_seed.pt'))
    reference.execute(ns, sources['settings'], settings)
    reference.execute(ns, sources['runtime'])
    ns.update(DEVICE=torch.device('cuda:0' if cuda else 'cpu'), AMP_ENABLED=cuda)
    ns['display'] = lambda *args, **kwargs: None
    for tag in ['data_helpers', 'data', 'models', 'preview', 'losses', 'training']:
        reference.execute(ns, sources[tag])
    if enabled:
        model = ns['initialize_model']('baseline')
        with torch.no_grad():
            model.output.weight.zero_()
            model.output.bias.fill_(2.)  # guaranteed candidates for tiny quality-stage smoke
        ns['save_checkpoint'](root / 'baseline_seed.pt', model, 'baseline', 1, dict(dice=.1))
    return ns, sources


class ConfidenceNotebookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def tearDown(self):
        plt.close('all')

    def test_standalone_defaults_and_reference_backbone(self):
        notebook = json.loads(NOTEBOOK.read_text(encoding='utf-8'))
        for c in notebook['cells']:
            if c['cell_type'] == 'code':
                source = ''.join(c['source'])
                ast.parse(source)
                self.assertNotIn('torch.compile(', source)
                self.assertNotIn('from pipeline', source)
                self.assertFalse(c['outputs'])
        with tempfile.TemporaryDirectory() as tmp:
            ns, _ = fixture(Path(tmp), enabled=False)
            expected = reference.reference_namespace()['UNet3Plus'](1, 1, True).train()
            model = ns['initialize_model']('baseline').train()
            expected.load_state_dict(model.state_dict(), strict=True)
            images = torch.rand(2, 1, 32, 32)
            targets = images.round()
            left, right = model(images), expected(images)
            for a, b in zip(left, right):
                torch.testing.assert_close(a, b, atol=0, rtol=0)
            actual, _ = ns['loss_bundle'](left, targets)
            torch.testing.assert_close(actual, reference.reference_namespace()['training_loss'](right, targets))

    def test_frozen_backbone_bn_and_gradient_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            ns, _ = fixture(Path(tmp), enabled=False)
            model = ns['initialize_model']('confidence')
            with torch.no_grad():
                model.output.weight.zero_()
                model.output.bias.fill_(2.)
            images = torch.rand(2, 1, 32, 32)
            targets = torch.zeros_like(images)
            targets[:, :, 10:12, 5:25] = 1
            keys = set(ns['build_model']('baseline').state_dict())
            original = {k: v.clone() for k, v in model.state_dict().items() if k in keys}
            for stage, prefix in [('quality', 'quality_'), ('refinement', 'refinement_head.')]:
                model.configure_stage(stage).train()
                self.assertFalse(model.encoders.training)
                self.assertFalse(model.decoders.training)
                optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-3)
                optimizer.zero_grad(set_to_none=True)
                output = model(images, refine=True)
                self.assertFalse(output['quality_map'].requires_grad)
                loss, _ = ns['loss_bundle'](output, targets, training=True)
                loss.backward()
                self.assertGreater(sum(float(p.grad.abs().sum()) for k, p in model.named_parameters()
                                       if k.startswith(prefix) and p.grad is not None), 0)
                for key, parameter in model.named_parameters():
                    if not key.startswith(prefix):
                        self.assertFalse(parameter.requires_grad)
                optimizer.step()
                for key, value in original.items():
                    torch.testing.assert_close(model.state_dict()[key], value, rtol=0, atol=0)
                model.zero_grad(set_to_none=True)

    def test_quality_targets_controls_and_edit_penalty(self):
        with tempfile.TemporaryDirectory() as tmp:
            ns, _ = fixture(Path(tmp), enabled=False)
            probability = torch.zeros(2, 1, 32, 32)
            truth = torch.zeros_like(probability)
            truth[0, :, 2:10, 2:10] = 1
            probability[0, :, 3:5, 3:5] = .9
            probability[0, :, 20:22, 20:24] = .9
            probability[1, :, 10:12, 10:14] = .9
            truth[1, :, 10:12, 10:12] = 1
            labels, owners = ns['candidate_labels'](probability, .5)
            targets, _ = ns['region_quality_targets'](labels, truth, len(owners))
            torch.testing.assert_close(targets, torch.tensor([1., 0., .5]))
            state = ns['initialize_model']('confidence').state_dict()
            images = torch.rand_like(truth)
            counts = []
            for name in ns['REFINER_NAMES']:
                model = ns['build_model'](name).eval()
                model.load_state_dict(state, strict=True)
                model.configure_stage('refinement')
                with torch.no_grad():
                    model.output.weight.zero_()
                    model.output.bias.fill_(2.)
                out = model(images, refine=True)
                torch.testing.assert_close(out['refined'], out['initial'][0])
                counts.append(sum(p.numel() for p in model.parameters()))
                if name == 'refiner_none':
                    self.assertFalse(out['quality_map'].any())
                elif name == 'refiner_probability':
                    torch.testing.assert_close(out['quality_map'], torch.ones_like(images) * torch.sigmoid(torch.tensor(2.)))
                logits = out['refined'].detach().clone().requires_grad_()
                out['refined'] = logits + .5
                _, parts = ns['loss_bundle'](out, truth, training=True)
                expected = ((logits.detach() + .5).sigmoid() - out['initial'][0].detach().sigmoid()) * (1 - truth)
                torch.testing.assert_close(parts['harmful_edit_penalty'], expected.mean((1, 2, 3)))
            self.assertEqual(len(set(counts)), 1)

    def test_entire_staged_notebook_reuse_reload_and_equal_exposure(self):
        with tempfile.TemporaryDirectory() as tmp:
            ns, sources = fixture(Path(tmp))
            for tag in ['run', 'results', 'diagnostics', 'panels']:
                reference.execute(ns, sources[tag])
            out = ns['OUTPUT_DIR']
            self.assertEqual(set(ns['comparison'].index), {'baseline', 'initial', *ns['REFINER_NAMES']})
            initial, _ = ns['load_experiment_checkpoint'](out / 'initial_best.pt')
            quality, _ = ns['load_experiment_checkpoint'](out / 'quality_best.pt')
            exposures = []
            for name in ns['REFINER_NAMES']:
                model, checkpoint = ns['load_experiment_checkpoint'](out / f'{name}_last.pt')
                self.assertEqual(checkpoint['protocol'], 'staged_v2')
                self.assertEqual(checkpoint['training_stage'], 'refinement')
                self.assertEqual(model.stage, 'refinement')
                self.assertTrue(all(p.requires_grad == key.startswith('refinement_head.')
                                    for key, p in model.named_parameters()))
                self.assertEqual(checkpoint['evaluation_ids'], ns['staged_split']['evaluation'])
                self.assertEqual(checkpoint['selection_ids'], ns['staged_split']['selection'])
                self.assertEqual(checkpoint['model_spec']['quality_mode'], ns['model_spec'](name)['quality_mode'])
                for key, value in initial.state_dict().items():
                    torch.testing.assert_close(model.state_dict()[key], value, atol=0, rtol=0)
                for key, value in quality.state_dict().items():
                    if key.startswith('quality_'):
                        torch.testing.assert_close(model.state_dict()[key], value, atol=0, rtol=0)
                rows = ns['histories'][name]
                exposures.append((len(rows), rows.train_tiles.sum(), rows.train_optimizer_batches.sum()))
                self.assertTrue(model.refinement_head[-1].weight.any())
            self.assertEqual(len(set(exposures)), 1)
            self.assertEqual(exposures[0], (2, 10, 4))
            self.assertTrue(set(ns['staged_split']['selection_files']).isdisjoint(ns['staged_split']['evaluation_files']))
            self.assertEqual(set(ns['per_tile'].sample_id), set(ns['staged_split']['evaluation']))
            self.assertEqual(set(ns['refinement_scores'].index), {'initial', 'refined', 'zero_quality', 'shuffled_quality', 'oracle_quality'})
            for filename in ['quality_best.pt', 'quality_last.pt', 'quality_history.csv', 'evaluation_model_scores.csv',
                             'refinement_deltas_vs_initial.csv', 'selection_threshold_curves.csv',
                             'evaluation_selected_operating_points.csv', 'refinement_split.json',
                             'initial_vs_refined.csv', 'hard_example_predictions.png', 'quality_learning_curve.png']:
                self.assertGreater((out / filename).stat().st_size, 0)
            self.assertEqual(ns['reports'][0]['source'], 'reused')

    def test_budget_and_missing_baseline_initial_stage(self):
        with tempfile.TemporaryDirectory() as tmp:
            ns, sources = fixture(Path(tmp))
            ns.update(TIME_BUDGET_MINUTES=1e-9)
            reference.execute(ns, sources['run'])
            self.assertEqual([len(ns['histories'][name]) for name in ns['REFINER_NAMES']], [1, 1, 1])
        with tempfile.TemporaryDirectory() as tmp:
            ns, sources = fixture(Path(tmp))
            ns.update(EXISTING_BASELINE_CHECKPOINT=str(Path(tmp) / 'missing.pt'), NUM_EPOCHS=1)
            called = []
            def seed_training(name):
                called.append(name)
                model, _ = ns['load_experiment_checkpoint'](Path(tmp) / 'baseline_seed.pt')
                ns['save_checkpoint'](ns['OUTPUT_DIR'] / 'initial_best.pt', model, 'initial', 1, {})
                return pd.DataFrame([dict(model='initial', epoch=1)]), dict(training_seconds=0., epochs_recorded=1, training_tiles_seen=5)
            ns['train_experiment'] = seed_training
            reference.execute(ns, sources['run'])
            self.assertEqual(called, ['initial'])
            self.assertNotIn('baseline', [r['model'] for r in ns['reports']])

    def test_legacy_checkpoint_and_zero_fraction(self):
        with tempfile.TemporaryDirectory() as tmp:
            ns, sources = fixture(Path(tmp), enabled=False)
            for tag in ['run', 'results', 'diagnostics', 'panels']:
                reference.execute(ns, sources[tag])
            self.assertFalse(ns['OUTPUT_DIR'].exists())
            legacy_path = Path(tmp) / 'legacy.pt'
            model = ns['initialize_model']('confidence')
            spec = ns['model_spec']('confidence')
            spec.pop('quality_mode')
            torch.save(dict(model='confidence', model_spec=spec, model_state=model.state_dict()), legacy_path)
            loaded, _ = ns['load_experiment_checkpoint'](legacy_path)
            self.assertEqual(loaded.quality_mode, 'learned')

    def test_train_initial_baseline_and_reject_quality_without_candidates(self):
        with tempfile.TemporaryDirectory() as tmp:
            ns, sources = fixture(Path(tmp))
            ns.update(TRAIN_BASELINE=True, NUM_EPOCHS=1, QUALITY_EPOCHS=1)
            initialize = ns['initialize_model']
            def initialize_with_candidates(name):
                model = initialize(name)
                if name == 'baseline':
                    with torch.no_grad():
                        model.output.weight.zero_()
                        model.output.bias.fill_(2.)
                return model
            ns['initialize_model'] = initialize_with_candidates
            reference.execute(ns, sources['run'])
            self.assertEqual(ns['reports'][0]['source'], 'trained_here')
            self.assertEqual(len(ns['histories']['baseline']), 1)
            self.assertTrue((ns['OUTPUT_DIR'] / 'baseline_last.pt').is_file())
        with tempfile.TemporaryDirectory() as tmp:
            ns, _ = fixture(Path(tmp))
            model = ns['initialize_model']('baseline')
            with torch.no_grad():
                model.output.weight.zero_()
                model.output.bias.fill_(-20.)
            checkpoint = Path(tmp) / 'empty_seed.pt'
            ns['save_checkpoint'](checkpoint, model, 'baseline', 1, {})
            with self.assertRaisesRegex(RuntimeError, 'No initial candidates'):
                ns['train_quality_stage'](checkpoint)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_native_256_cuda_amp_frozen_stages(self):
        with tempfile.TemporaryDirectory() as tmp:
            ns, _ = fixture(Path(tmp), enabled=False, cuda=True)
            ns.update(BASE_CHANNELS=8, CAT_CHANNELS=8)
            model = ns['initialize_model']('confidence').cuda()
            torch.backends.cudnn.benchmark = False
            with torch.no_grad():
                model.output.weight.zero_()
                model.output.bias.fill_(2.)
            images = torch.rand(2, 1, 256, 256, device='cuda')
            targets = torch.zeros_like(images)
            targets[:, :, 100:104, 20:200] = 1
            for stage in ['quality', 'refinement']:
                model.configure_stage(stage).train()
                optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-4)
                optimizer.zero_grad(set_to_none=True)
                scaler = torch.amp.GradScaler('cuda')
                with torch.autocast('cuda', dtype=torch.float16):
                    output = model(images, refine=True)
                loss, _ = ns['loss_bundle'](output, targets, training=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                self.assertTrue(torch.isfinite(loss))
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
                scaler.step(optimizer)
                scaler.update()


if __name__ == '__main__':
    unittest.main()
