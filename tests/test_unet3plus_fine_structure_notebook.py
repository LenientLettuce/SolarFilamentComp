"""CPU regression/integration checks for the standalone two-model notebook.

Run: .venv/bin/python -m unittest discover -s tests -p test_unet3plus_fine_structure_notebook.py -v
Set FILAMENT_TEST_CUDA=1 to additionally exercise real CUDA/Inductor training.
"""
import ast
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
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F


NOTEBOOK = Path(__file__).with_name('Filament_UNet3Plus_FineStructure_Comparison.ipynb')
REFERENCE = Path(__file__).with_name('Filament_UNet3Plus_Comparison.ipynb')


def cells_by_tag():
    notebook = json.loads(NOTEBOOK.read_text())
    return {cell['metadata']['tags'][0]: ''.join(cell['source'])
            for cell in notebook['cells'] if cell['cell_type'] == 'code'}


def execute(ns, source, overrides=None):
    tree = ast.parse(source)
    if overrides:
        class ReplaceSettings(ast.NodeTransformer):
            def visit_Assign(self, node):
                if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                    key = node.targets[0].id
                    if key in overrides:
                        node.value = ast.parse(repr(overrides[key]), mode='eval').body
                return node
        tree = ast.fix_missing_locations(ReplaceSettings().visit(tree))
    exec(compile(tree, '<fine-structure-notebook>', 'exec'), ns)


def fixture(root, *, enabled=True, cuda=False):
    images = root / 'dataset' / 'train' / 'train_images'
    images.mkdir(parents=True)
    records, annotations = [], []
    for i in range(6):
        filename = f'frame_{i}.png'
        image = np.random.default_rng(i).integers(80, 180, (32, 32), dtype=np.uint8)
        image[12:15, 2:28] = 70
        image[3:9, 18:25] = 75  # dark distractor, outside the drawn filament
        Image.fromarray(image).save(images / filename)
        for drawing in range(2 if i == 5 else 1):
            key = f'{i}_{drawing}'
            records.append(dict(id=key, file_name=filename, height=32, width=32))
            annotations.append(dict(image_id=key, segmentation=[[2, 12, 27, 12, 27, 14, 2, 14]]))
    annotation = images.parent / 'MAGFiLO_1.0_Annotations_kaggle2026_train.json'
    annotation.write_text(json.dumps(dict(images=records, annotations=annotations)))
    split = root / 'split.json'
    split.write_text(json.dumps(dict(train=[f'frame_{i}.png' for i in range(5)], val=['frame_5.png'])))
    settings = dict(kaggle=False, DATASET_ROOT=str(images.parent.parent),
                    OUTPUT_ROOT_OVERRIDE=str(root / 'outputs'), CACHE_DIR_OVERRIDE=str(root / 'cache'),
                    SPLIT_OVERRIDE=str(split), RUN_FRACTION=1. if enabled else 0.,
                    BASE_CHANNELS=1, CAT_CHANNELS=1, TILE_SIZE=32,
                    BATCH_SIZE=4, MICROBATCH_SIZE=2, NUM_WORKERS=0,
                    NUM_EPOCHS=2, TIME_BUDGET_MINUTES=None,
                    USE_AMP=cuda, COMPILE_MODEL=cuda)
    sources = cells_by_tag()
    ns = {'__name__': '__main__'}
    execute(ns, sources['settings'], settings)
    execute(ns, sources['runtime'])
    if not cuda:
        ns.update(DEVICE=torch.device('cpu'), AMP_ENABLED=False)
    for tag in ['data_helpers', 'data', 'models', 'preview', 'losses', 'training']:
        execute(ns, sources[tag])
    ns['display'] = lambda *args, **kwargs: None
    return ns, sources


def reference_namespace():
    notebook = json.loads(REFERENCE.read_text())
    ns = dict(torch=torch, nn=nn, F=F, TRAIN_STANDARD_UNET=False, RUN_FRACTION=0,
              LOSS='bce_dice', BCE_WEIGHT=.5)
    model_code = ast.literal_eval(ast.parse(''.join(notebook['cells'][6]['source'])).body[0].value)
    exec(model_code, ns)
    training_code = ast.literal_eval(ast.parse(''.join(notebook['cells'][9]['source'])).body[0].value)
    helpers = [node for node in ast.parse(training_code).body if isinstance(node, ast.FunctionDef)
               and node.name in {'loss_components', 'combine_loss', 'training_loss'}]
    exec(compile(ast.Module(body=helpers, type_ignores=[]), '<reference-loss>', 'exec'), ns)
    return ns


class FineStructureNotebookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_baseline_matches_reference_outputs_objective_and_gradients(self):
        with tempfile.TemporaryDirectory() as tmp:
            ns, _ = fixture(Path(tmp), enabled=False)
            reference = reference_namespace()
            actual = ns['initialize_model']('baseline').train()
            expected = reference['UNet3Plus'](1, 1, True).train()
            expected.load_state_dict(actual.state_dict(), strict=True)
            images = torch.rand(2, 1, 32, 32)
            targets = torch.rand_like(images).round()
            left, right = actual(images), expected(images)
            for a, b in zip(left, right):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            loss, parts = ns['loss_bundle'](left, targets)
            original = reference['training_loss'](right, targets)
            torch.testing.assert_close(loss, original)
            primary_bce, primary_dice = reference['loss_components'](right[0], targets)
            torch.testing.assert_close(parts['bce'].mean(), primary_bce)
            torch.testing.assert_close(parts['dice_loss'].mean(), primary_dice)
            loss.backward()
            original.backward()
            for a, b in zip(actual.parameters(), expected.parameters()):
                torch.testing.assert_close(a.grad, b.grad)

    def test_identity_initialization_and_ablation(self):
        with tempfile.TemporaryDirectory() as tmp:
            ns, _ = fixture(Path(tmp), enabled=False)
            baseline = ns['initialize_model']('baseline').train()
            focused = ns['initialize_model']('fine_structure').train()
            images = torch.rand(2, 1, 32, 32)
            targets = images.round()
            left, right = baseline(images), focused(images)
            for a, b in zip(left, right):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            loss, _ = ns['loss_bundle'](left, targets)
            ablated, _ = ns['loss_bundle'](right, targets, focused=True,
                                          head_weights=[1.] * 5, gamma=0., thin_weight=0.,
                                          hard_weight=0., boundary_weight=0.)
            torch.testing.assert_close(loss, ablated, rtol=0, atol=0)
            focused_loss, _ = ns['loss_bundle'](right, targets, focused=True)
            focused_loss.backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in focused.parameters()))
            self.assertTrue(any(g.score.weight.grad.abs().sum() > 0 for d in focused.decoders.values() for g in d.gates))

    def test_loss_is_computed_once_per_head_and_reporting_is_detached(self):
        with tempfile.TemporaryDirectory() as tmp:
            ns, _ = fixture(Path(tmp), enabled=False)
            heads = tuple(torch.randn(2, 1, 32, 32, requires_grad=True) for _ in range(5))
            targets = torch.rand_like(heads[0]).round()
            implementation = F.binary_cross_entropy_with_logits
            for focused in [False, True]:
                with patch.object(F, 'binary_cross_entropy_with_logits', wraps=implementation) as bce:
                    loss, parts = ns['loss_bundle'](heads, targets, focused=focused)
                    self.assertEqual(bce.call_count, 5)
                self.assertTrue(loss.requires_grad)
                self.assertTrue(all(not value.requires_grad for value in parts.values()))
            # Explicit GPU synchronization/scalar reads are absent inside both loop levels.
            tree = ast.parse(cells_by_tag()['training'])
            epoch = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'run_epoch')
            loop = next(n for n in ast.walk(epoch) if isinstance(n, ast.For))
            forbidden = {'item', 'cpu', 'synchronize', 'synchronize_timing', 'get_scale'}
            calls = [n.func.attr if isinstance(n.func, ast.Attribute) else n.func.id
                     for n in ast.walk(loop) if isinstance(n, ast.Call)
                     and isinstance(n.func, (ast.Name, ast.Attribute))]
            self.assertFalse(forbidden.intersection(calls))

    def test_hard_pixels_preserve_prevalence_and_correct_both_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            ns, _ = fixture(Path(tmp), enabled=False)
            # Two foreground pixels, six background: hardest half of EACH class.
            target = torch.tensor([[[[1., 1., 0., 0., 0., 0., 0., 0.]]]])
            logits = torch.tensor([[[[-4., 4., 4., 2., 1., -1., -2., -4.]]]], requires_grad=True)
            bce = F.binary_cross_entropy_with_logits(logits, target, reduction='none')
            loss = ns['prevalence_region_bce'](bce, (target.bool(), ~target.bool()), .5).mean()
            expected = .25 * bce.flatten()[0] + .75 * bce.flatten()[2:5].mean()
            torch.testing.assert_close(loss, expected)
            loss.backward()
            self.assertLess(logits.grad.flatten()[0], 0)  # recover missed foreground
            self.assertGreater(logits.grad.flatten()[2], 0)  # suppress confident false blob
            self.assertEqual(logits.grad.flatten()[1], 0)  # easy foreground not mined
            self.assertEqual(logits.grad.flatten()[-1], 0)  # easy background not mined

    def test_sparse_foreground_does_not_get_half_the_auxiliary_weight(self):
        with tempfile.TemporaryDirectory() as tmp:
            ns, _ = fixture(Path(tmp), enabled=False)
            target = torch.zeros(1, 1, 10, 10)
            target[0, 0, 5, 5] = 1  # 1% foreground
            for fraction in [.2, 1.]:
                logits = torch.zeros_like(target, requires_grad=True)
                bce = F.binary_cross_entropy_with_logits(logits, target, reduction='none')
                loss = ns['prevalence_region_bce'](
                    bce, (target.bool(), ~target.bool()), fraction).mean()
                loss.backward()
                foreground_gradient = logits.grad[target.bool()].abs().sum()
                background_gradient = logits.grad[~target.bool()].abs().sum()
                torch.testing.assert_close(background_gradient / foreground_gradient, torch.tensor(99.))
                if fraction == 1.:
                    torch.testing.assert_close(loss, bce.mean())
            # Boundary bands must also retain the FULL tile's 1:99 proportions.
            logits = torch.zeros_like(target, requires_grad=True)
            bce = F.binary_cross_entropy_with_logits(logits, target, reduction='none')
            bands = ns['boundary_regions'](target)
            counts = (target.bool().sum((1, 2, 3)), (~target.bool()).sum((1, 2, 3)))
            ns['prevalence_region_bce'](bce, bands, class_counts=counts).sum().backward()
            ratio = logits.grad[bands[1]].abs().sum() / logits.grad[bands[0]].abs().sum()
            torch.testing.assert_close(ratio, torch.tensor(99.))

    def test_boundary_bands_and_empty_full_masks(self):
        with tempfile.TemporaryDirectory() as tmp:
            ns, _ = fixture(Path(tmp), enabled=False)
            target = torch.zeros(3, 1, 32, 32)
            target[0, :, 8:24, 8:24] = 1
            target[2] = 1
            inner, outer = ns['boundary_regions'](target)
            self.assertTrue(inner[0, 0, 8, 12])
            self.assertTrue(outer[0, 0, 7, 12])
            self.assertFalse(inner[0, 0, 16, 16])
            self.assertFalse(outer[0, 0, 0, 0])
            self.assertFalse((inner & outer).any())
            self.assertFalse(inner[1:].any())
            self.assertFalse(outer[1:].any())
            logits = torch.zeros_like(target, requires_grad=True)
            bce = F.binary_cross_entropy_with_logits(logits, target, reduction='none')
            boundary = ns['prevalence_region_bce'](bce, (inner, outer))
            boundary.sum().backward()
            self.assertLess(logits.grad[0, 0, 8, 12], 0)
            self.assertGreater(logits.grad[0, 0, 7, 12], 0)
            self.assertEqual(logits.grad[0, 0, 16, 16], 0)
            torch.testing.assert_close(boundary[1:], torch.zeros(2))
            for empty_or_full in target[1:]:
                output = torch.zeros_like(empty_or_full[None], requires_grad=True)
                loss, _ = ns['loss_bundle'](output, empty_or_full[None], focused=True)
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
                self.assertTrue(torch.isfinite(output.grad).all())

    def test_thin_proxy_and_microbatch_gradients(self):
        with tempfile.TemporaryDirectory() as tmp:
            ns, _ = fixture(Path(tmp), enabled=False)
            targets = torch.zeros(3, 1, 32, 32)
            targets[:, :, 10, 3:27] = 1
            targets[:, :, 19:29, 4:14] = 1
            thin = ns['thin_target_mask'](targets)
            self.assertTrue(thin[:, :, 10, 3:27].all())
            self.assertFalse(thin[:, :, 22:26, 7:11].any())
            self.assertFalse((thin > targets).any())
            logits = torch.randn_like(targets, requires_grad=True)
            loss, _ = ns['loss_bundle'](logits, targets, focused=True)
            loss.backward()
            expected = logits.grad.clone()
            chunked = logits.detach().clone().requires_grad_()
            for start in [0, 2]:
                objective, _ = ns['loss_bundle'](chunked[start:start + 2], targets[start:start + 2], focused=True)
                (objective * (len(chunked[start:start + 2]) / 3)).backward()
            torch.testing.assert_close(chunked.grad, expected)

    def check_run(self, ns, sources):
        for tag in ['run', 'results', 'panels']:
            execute(ns, sources[tag])
        out = ns['OUTPUT_DIR']
        scores = pd.read_csv(out / 'model_scores.csv', index_col='model')
        self.assertEqual(list(scores.index), ['baseline', 'fine_structure'])
        self.assertTrue(np.isfinite(scores.values).all())
        self.assertTrue(((scores[['val_thin_recall', 'val_dark_background_fpr']] >= 0)
                         & (scores[['val_thin_recall', 'val_dark_background_fpr']] <= 1)).all().all())
        for name in ns['MODEL_NAMES']:
            self.assertEqual(ns['histories'][name].train_tiles.tolist(), [5, 5])
            self.assertEqual(ns['histories'][name].val_tiles.tolist(), [2, 2])
            rows = ns['per_tile'][ns['per_tile'].model == name]
            self.assertEqual(set(rows.sample_id), set(ns['sample_ids']['val']))
            self.assertFalse(rows.sample_id.duplicated().any())
            model, checkpoint = ns['load_experiment_checkpoint'](out / f'{name}_best.pt')
            self.assertFalse(any(key.startswith('_orig_mod.') for key in checkpoint['model_state']))
            self.assertTrue(all(torch.isfinite(p).all() for p in model.parameters()))
            initial = ns['initialize_model'](name)
            self.assertFalse(torch.equal(model.output.weight, initial.output.weight))
            self.assertTrue((out / f'{name}_last.pt').exists())
        for filename in ['learning_curves.png', 'hard_example_predictions.png', 'config.json']:
            self.assertGreater((out / filename).stat().st_size, 0)
        table = ns['parameter_table']
        self.assertLess(table.loc['fine_structure', 'inference_conv_macs_per_native_tile'],
                        table.loc['baseline', 'inference_conv_macs_per_native_tile'] * 1.1)
        plt.close('all')

    def test_entire_notebook_with_native_cache_and_checkpoint_reload(self):
        with tempfile.TemporaryDirectory() as tmp:
            ns, sources = fixture(Path(tmp))
            self.check_run(ns, sources)

    def test_compiled_training_validation_and_reload(self):
        with tempfile.TemporaryDirectory() as tmp:
            ns, sources = fixture(Path(tmp))
            ns['COMPILE_MODEL'] = True
            compile_impl = torch.compile
            # AOTAutograd compiles real forward/backward graphs on CPU; Inductor is GPU-tested separately.
            with patch.object(torch, 'compile', side_effect=lambda model, **kwargs: compile_impl(model, backend='aot_eager')):
                self.check_run(ns, sources)
            self.assertTrue(all(report['compiled'] for report in ns['reports']))

    def test_native_256_step_for_both_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            ns, _ = fixture(Path(tmp), enabled=False)
            for name in ['baseline', 'fine_structure']:
                model = ns['initialize_model'](name).train()
                images = torch.rand(1, 1, 256, 256)
                targets = images.round()
                outputs = model(images)
                self.assertEqual(len(outputs), 5)
                self.assertTrue(all(head.shape == targets.shape for head in outputs))
                loss, _ = ns['loss_bundle'](outputs, targets, focused=name == 'fine_structure')
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
                with torch.inference_mode():
                    self.assertEqual(model.eval()(images).shape, images.shape)

    def test_zero_fraction_and_expired_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            ns, sources = fixture(Path(tmp), enabled=False)
            for tag in ['run', 'results', 'panels']:
                execute(ns, sources[tag])
            self.assertFalse(ns['OUTPUT_DIR'].exists())
            dataset = torch.utils.data.TensorDataset(torch.zeros(1, 1, 32, 32), torch.zeros(1, 1, 32, 32))
            model = ns['initialize_model']('baseline')
            metrics, rows, complete = ns['run_epoch'](model, torch.utils.data.DataLoader(dataset), 'baseline',
                torch.optim.Adam(model.parameters()), torch.amp.GradScaler('cuda', enabled=False), deadline=0)
            self.assertIsNone(metrics)
            self.assertTrue(rows.empty)
            self.assertFalse(complete)

    def test_region_confidence_and_useful_vs_harmful_growth(self):
        with tempfile.TemporaryDirectory() as tmp:
            ns, sources = fixture(Path(tmp), enabled=False)
            execute(ns, sources['region_diagnostics'])
            probability = np.zeros((10, 12), dtype=np.float32)
            truth = np.zeros_like(probability)
            truth[2:5, 1:4] = 1
            probability[2:5, 1:4] = .4
            probability[3, 4] = .4  # spill outside true structure
            probability[6:9, 8:11] = .4  # false blob
            probability[3, 2] = probability[7, 9] = .95
            rows, growth = ns['measure_probability_regions'](probability, truth, growth_thresholds=(.35,))
            self.assertEqual(len(rows), 2)
            actual, false = rows
            self.assertEqual(actual['region_precision'], 1.)
            self.assertAlmostEqual(actual['target_coverage'], 1 / 9)
            self.assertEqual(false['category'], 'false')
            self.assertTrue(np.isnan(false['target_coverage']))
            self.assertEqual(growth[0]['useful_pixels'], 8)
            self.assertEqual(growth[0]['harmful_pixels'], 1)
            self.assertAlmostEqual(growth[0]['growth_precision'], 8 / 9)
            self.assertEqual(growth[1]['harmful_pixels'], 8)
            self.assertEqual(growth[1]['growth_precision'], 0)
            self.assertFalse(any(row['merged'] for row in growth))
            self.assertEqual(ns['confidence_auc'](pd.DataFrame(rows), 'confidence_top20'), .5)
            self.assertTrue(np.isnan(ns['confidence_auc'](pd.DataFrame([actual]), 'confidence_top20')))
            self.assertEqual(ns['measure_probability_regions'](np.zeros_like(truth), truth), ([], []))
            # Pure Python labeling must give the same measurements as OpenCV.
            with patch.dict(ns, cv2=None):
                other_rows, other_growth = ns['measure_probability_regions'](
                    probability, truth, growth_thresholds=(.35,))
            pd.testing.assert_frame_equal(pd.DataFrame(rows), pd.DataFrame(other_rows))
            pd.testing.assert_frame_equal(pd.DataFrame(growth), pd.DataFrame(other_growth))

    def test_growth_mergers_and_saved_checkpoint_diagnostic(self):
        with tempfile.TemporaryDirectory() as tmp:
            ns, sources = fixture(Path(tmp))
            execute(ns, sources['region_diagnostics'])
            probability = np.zeros((5, 7), dtype=np.float32)
            probability[2, 1:6] = .4
            probability[2, 1] = probability[2, 5] = .95
            _, growth = ns['measure_probability_regions'](
                probability, np.zeros_like(probability), growth_thresholds=(.35,))
            self.assertTrue(all(row['merged'] and row['attached_seed_count'] == 2 for row in growth))
            for name in ns['MODEL_NAMES']:
                model = ns['initialize_model'](name)
                with torch.no_grad():
                    model.output.weight.zero_()
                    model.output.bias.fill_(2.)
                ns['save_checkpoint'](ns['OUTPUT_DIR'] / f'{name}_best.pt', model, name, 0, {})
            with patch.dict(ns, COMPILE_MODEL=True), patch.object(torch, 'compile', side_effect=AssertionError('No compilation')):
                regions, growth, summary, output = ns['analyze_saved_regions'](ns['OUTPUT_DIR'])
            self.assertEqual(len(regions), 4)  # two exact saved validation IDs per model
            self.assertEqual(set(regions.sample_id), set(ns['sample_ids']['val']))
            self.assertEqual(len(summary), 6)
            self.assertTrue(growth.growth_precision.isna().all())  # full-tile seeds cannot grow
            for filename in ['settings.json', 'regions.csv', 'growth.csv', 'confidence_auc.csv',
                             'confidence_bins.csv', 'growth_bins.csv', 'confidence_and_growth.png']:
                self.assertTrue((output / filename).is_file())
            plt.close('all')

    @unittest.skipUnless(os.environ.get('FILAMENT_TEST_CUDA') == '1' and torch.cuda.is_available(),
                         'Set FILAMENT_TEST_CUDA=1 on a CUDA/Inductor host')
    def test_actual_cuda_compilation(self):
        with tempfile.TemporaryDirectory() as tmp:
            ns, sources = fixture(Path(tmp), cuda=True)
            self.check_run(ns, sources)


if __name__ == '__main__':
    unittest.main()
