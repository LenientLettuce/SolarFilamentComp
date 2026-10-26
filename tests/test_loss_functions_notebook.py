"""Check the standalone loss comparison without running the real training job."""
import ast
import json
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from pipeline import models, predict


NOTEBOOK = Path(__file__).with_name('Filament_Loss_Functions.ipynb')


def sources():
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(notebook)
    return [c.source for c in notebook.cells]


def definitions(source):
    tree = ast.parse(source)
    tree.body = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
    return compile(tree, '<notebook_definitions>', 'exec')


@pytest.fixture
def ns():
    cells = sources()
    namespace = {'__name__': 'loss_notebook_test'}
    # Load helpers and defaults, without data discovery, training, or plotting.
    exec(cells[1], namespace)
    namespace.update(DEVICE=torch.device('cpu'), COMPILE_MODEL=False, FUSED_ADAM=False,
                     USE_DDP=False, USE_AMP=False, BASE_CHANNELS=1, CAT_CHANNELS=1,
                     LEVELS=2, TILE=32, EPOCHS=1, BATCH_SIZE=2,
                     MICRO_BATCH_SIZE=2,
                     CLDICE_ITERATIONS=1, BOOTSTRAPS=20, INFERENCE_BATCH_SIZE=2,
                     INFERENCE_STRIDE=32, SEED_BUDGET=3)
    for index in [3, 5]:
        exec(definitions(cells[index]), namespace)
    # VERSION is a top-level constant in the policy cell, unnecessary for scoring.
    for index in [9, 10, 11, 15, 17, 19, 21, 22]:
        exec(cells[index], namespace)
    exec(definitions(cells[23]), namespace)
    namespace['selected_selector'] = dict(namespace['DEFAULT_COMPONENT_FILTER'])
    return namespace


def test_notebook_and_embedded_workers_compile():
    cells = sources()
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    for index, source in enumerate(cells):
        if notebook.cells[index].cell_type != 'code':
            continue
        tree = ast.parse(source)
        compile(tree, f'<cell_{index}>', 'exec')
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id.endswith('_SOURCE') for t in node.targets
            ):
                compile(ast.literal_eval(node.value), '<embedded_worker_source>', 'exec')


def test_baseline_matches_pipeline_loss_and_gradients(ns):
    torch.manual_seed(12)
    heads = tuple(torch.randn(2, 1, 16, 16, requires_grad=True) for _ in range(3))
    targets = (torch.rand_like(heads[0]) > .7).float()
    # The notebook baseline explicitly fixes 0.5/0.5; pipeline defaults are editable.
    reference = models.UNet3PlusLoss(bce_weight=0.5)(heads, targets)
    actual, parts = ns['BaselineLossAdapter']()(heads, targets, None, None, None, True)
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    for a, b in zip(torch.autograd.grad(actual, heads, retain_graph=True),
                    torch.autograd.grad(reference, heads)):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    torch.testing.assert_close(actual, .5*parts['bce']+.5*parts['dice_loss'])


@pytest.mark.parametrize('mode', ['seeded', 'grid'])
@pytest.mark.parametrize('tta', [True, False])
def test_inference_and_postprocessing_match_pipeline(ns, mode, tta):
    image = np.full((96, 96), 15, np.uint8)
    import cv2
    cv2.circle(image, (48, 48), 43, 190, -1)
    image[30:36, 20:80] = 30
    image[60:66, 35:65] = 45
    model = torch.nn.Conv2d(1, 1, 1).eval()
    settings = dict(tile=32, stride=32, batch_size=2, tta=tta,
                    inference_mode=mode, seed_budget=3)
    expected_coords = predict.inference_tile_coords(image, tile=32, stride=32,
                                                    inference_mode=mode, seed_budget=3)
    assert expected_coords
    assert ns['inference_tile_coords'](image, tile=32, stride=32,
        inference_mode=mode, seed_budget=3) == expected_coords
    expected = predict.predict_probability(model, image, **settings)
    actual = ns['predict_probability'](model, image, **settings)
    np.testing.assert_array_equal(actual, expected)
    # Include closing and a small hole to exercise instance extraction.
    probability = np.zeros((40, 40), np.float32)
    probability[8:25, 8:25] = .8
    probability[15, 15] = 0
    for closing in [0, 2]:
        expected_masks = predict.probability_to_instances(probability, .5, 5, closing)
        actual_masks = ns['probability_to_instances'](probability, .5, 5, closing)
        assert len(actual_masks) == len(expected_masks)
        for a, b in zip(actual_masks, expected_masks): np.testing.assert_array_equal(a, b)


def test_two_arm_training_checkpoint_and_held_out_reports(ns, tmp_path):
    from collections import defaultdict
    from pycocotools import mask as mu
    torch.set_num_threads(1)
    image_dir = tmp_path/'images'; image_dir.mkdir()
    mask = np.zeros((32, 32), np.uint8); mask[8:20, 10:14] = 1
    mask_path = tmp_path/'target.npy'; np.save(mask_path, mask)
    instance_path = tmp_path/'target.instances.npz'
    np.savez_compressed(instance_path, boxes=np.array([[8,10,20,14]]), mask_0=mask[8:20,10:14])
    drawings, annotations = defaultdict(list), defaultdict(list)
    rows = []; split = {}
    for part in ['train', 'tune', 'test']:
        names = [f'{part}_{i}.png' for i in range(2)]
        split[part] = names
        for name in names:
            image = np.full((32,32), 190, np.uint8); image[mask>0] = 30
            Image.fromarray(image).save(image_dir/name)
            drawings[name].append(dict(id=name, file_name=name, height=32, width=32))
            encoded = mu.encode(np.asfortranarray(mask)); encoded['counts'] = encoded['counts'].decode('ascii')
            annotations[name].append(dict(segmentation=encoded))
            rows.append(dict(split=part,file=name,drawing=name,y=0,x=0,reason='grid',
                             mask_path=str(mask_path),instances_path=str(instance_path)))
    ns.update(OUTPUT_DIR=tmp_path, IMAGE_DIR=image_dir, split=split,
              manifest=pd.DataFrame(rows), drawings=drawings, annotations=annotations,
              THRESHOLDS=[.3,.5], MIN_AREAS=[1,10], CLOSE_RADII=[0,2],
              display=lambda *args: None)
    history, cost = ns['train_comparison']()
    assert set(history.model) == set(ns['VARIANTS'])
    assert len(cost) == 2 and cost.parameters.nunique() == 1
    for variant in ns['VARIANTS']:
        checkpoint = torch.load(tmp_path/variant/'best_model.pth', weights_only=False)
        assert checkpoint['variant'] == variant
        loaded, _ = models.load_checkpoint(tmp_path/variant/'best_model.pth')
        assert not loaded.training
    results, scores, inference_cost, paired = ns['evaluate_comparison']()
    assert ns['OUTPUT_DIR'] == tmp_path  # scoped paths restored
    assert set(scores.model) == set(ns['VARIANTS'])
    assert np.isfinite(scores[['pq','sq','rq','pixel_iou','pixel_dice']]).all().all()
    assert list(paired.index) == ['pq','sq','rq']
    assert (tmp_path/'comparison_scores.csv').exists()
    assert (tmp_path/'paired_bootstrap_delta.csv').exists()
    for variant, result in results.items():
        assert set(result['per_drawing'].file) == set(split['test'])
        assert (tmp_path/variant/'test_instance_labels/0.npz').exists()
        assert (tmp_path/variant/'selected_postprocess.json').exists()
    # Both checkpoints use identical pixel-only crop schedules.
    grouped = inference_cost.groupby(['split','file'])
    assert (grouped.tiles.nunique() == 1).all()
    assert (grouped.added_tiles.nunique() == 1).all()
    ns['comparison'] = results
    exec(definitions(sources()[24]), ns)
    ns['plt'].switch_backend('Agg')
    ns['final_gallery']()
    ns['plt'].close('all')
    assert (tmp_path/'comparison_gallery.png').stat().st_size > 0


def original_composite(ns, heads, target, masks, regions, valid):
    """Pre-optimization formula, retaining the full per-head graphs for comparison."""
    target = target.float(); masks = masks.float(); regions = regions.float()
    smooth = ns['LOSS_SMOOTH']
    terms = []
    weights = [1.]+[ns['AUXILIARY_HEAD_WEIGHT']]*(len(heads)-1)
    for logits, weight in zip(heads, weights):
        if not weight: continue
        p = logits.float().sigmoid()
        bce = torch.nn.functional.binary_cross_entropy_with_logits(logits.float(), target)
        tp = (p*masks*regions).sum((-2,-1))
        fp = (p*(1-masks)*regions).sum((-2,-1))
        fn = ((1-p)*masks*regions).sum((-2,-1))
        score = (tp+smooth)/(tp+ns['TVERSKY_FP_WEIGHT']*fp+ns['TVERSKY_FN_WEIGHT']*fn+smooth)
        overlap = (((1-score)*valid).sum(1)/valid.sum(1).clamp_min(1)).mean()
        skeleton = ns['soft_skeleton'](p, ns['CLDICE_ITERATIONS'])
        with torch.no_grad(): target_skeleton = ns['soft_skeleton'](target, ns['CLDICE_ITERATIONS'])
        precision = ((skeleton*target).sum((1,2,3))+smooth)/(skeleton.sum((1,2,3))+smooth)
        recall = ((target_skeleton*p).sum((1,2,3))+smooth)/(target_skeleton.sum((1,2,3))+smooth)
        topology = 1-2*precision*recall/(precision+recall).clamp_min(smooth)
        topology = torch.where(target.sum((1,2,3))>0, topology, p.mean((1,2,3))).mean()
        terms.append(weight*(ns['BCE_WEIGHT']*bce+ns['INSTANCE_TVERSKY_WEIGHT']*overlap+
                             ns['CLDICE_WEIGHT']*topology))
    return torch.stack(terms).sum()/sum(weights)


@pytest.mark.parametrize('checkpointing,chunk,aux', [(True,1,1.), (True,3,.4), (False,2,1.), (True,2,0.)])
def test_memory_optimization_preserves_composite_value_and_gradients(ns, checkpointing, chunk, aux):
    torch.set_num_threads(1)
    ns.update(LOSS_CHECKPOINTING=checkpointing, INSTANCE_CHUNK_SIZE=chunk,
              AUXILIARY_HEAD_WEIGHT=aux, CLDICE_ITERATIONS=3)
    torch.manual_seed(17)
    heads = tuple(torch.randn(2,1,16,16,requires_grad=True) for _ in range(3))
    target = torch.zeros_like(heads[0]); target[0,:,4:12,6:9] = 1
    masks = torch.zeros(2,5,16,16,dtype=torch.uint8)
    masks[0,0,4:8,6:9] = 1; masks[0,1,8:12,6:9] = 1
    regions = torch.ones_like(masks)
    valid = torch.zeros(2,5,dtype=torch.bool); valid[0,:2] = True
    reference = original_composite(ns, heads, target, masks, regions, valid)
    actual = ns['UNet3PlusLoss']()(heads, target, masks, regions, valid)
    torch.testing.assert_close(actual, reference)
    expected_grads = torch.autograd.grad(reference, heads, allow_unused=True)
    actual_grads = torch.autograd.grad(actual, heads, allow_unused=True)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        if expected_grad is None: assert actual_grad is None
        else: torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-4, atol=1e-7)


def test_checkpointing_reduces_retained_loss_storage(ns):
    torch.set_num_threads(1)
    ns.update(CLDICE_ITERATIONS=5, INSTANCE_CHUNK_SIZE=2, LOSS_CHECKPOINTING=True)
    heads = tuple(torch.randn(2,1,32,32,requires_grad=True) for _ in range(5))
    target = (torch.rand_like(heads[0])>.8).float()
    masks = (torch.rand(2,8,32,32)>.9).to(torch.uint8)
    regions = torch.ones_like(masks); valid = torch.ones(2,8,dtype=torch.bool)
    def retained_bytes(function):
        storages = {}
        def pack(tensor):
            storage = tensor.untyped_storage()
            storages[storage.data_ptr()] = storage.nbytes()
            return tensor
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
            loss = function()
        return sum(storages.values())
    before = retained_bytes(lambda: original_composite(ns, heads, target, masks, regions, valid))
    criterion = ns['UNet3PlusLoss']()
    after = retained_bytes(lambda: criterion(heads, target, masks, regions, valid))
    assert after < before/4


def test_accumulation_matches_sample_mean_and_short_final_window(ns):
    """No BatchNorm here: isolate accumulation math from physical-batch statistics."""
    from torch.utils.data import TensorDataset, DataLoader
    torch.set_num_threads(1)
    torch.manual_seed(31)
    images = torch.randn(11,1,8,8); targets = (torch.rand(11,1,8,8)>.7).float()
    instances = torch.zeros(11,1,8,8,dtype=torch.uint8)
    valid = torch.zeros(11,1,dtype=torch.bool)
    dataset = TensorDataset(images,targets,instances,instances,valid)
    initial = torch.nn.Conv2d(1,1,1).state_dict()
    states = []
    ns.update(BATCH_SIZE=4, LOSS_VARIANT='baseline_bce_dice')
    for physical in [4,2]:
        ns['MICRO_BATCH_SIZE'] = physical
        model = torch.nn.Conv2d(1,1,1); model.load_state_dict(initial)
        optimizer = torch.optim.SGD(model.parameters(),lr=.03)
        scaler = torch.amp.GradScaler('cuda',enabled=False)
        metrics = ns['epoch_pass'](model,DataLoader(dataset,batch_size=physical),optimizer,scaler)
        assert metrics['optimizer_steps'] == 3
        assert metrics['tiles'] == 11
        states.append(model.state_dict())
    for key in initial: torch.testing.assert_close(states[0][key], states[1][key])
