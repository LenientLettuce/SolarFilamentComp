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
    actual, parts = ns['BaselineLossAdapter']()(heads, targets, True)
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


def test_three_arm_training_checkpoint_and_held_out_reports(ns, tmp_path):
    from collections import defaultdict
    from pycocotools import mask as mu
    torch.set_num_threads(1)
    image_dir = tmp_path/'images'; image_dir.mkdir()
    mask = np.zeros((32, 32), np.uint8); mask[8:20, 10:14] = 1
    mask_path = tmp_path/'target.npy'; np.save(mask_path, mask)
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
                             mask_path=str(mask_path)))
    ns.update(OUTPUT_DIR=tmp_path, IMAGE_DIR=image_dir, split=split,
              manifest=pd.DataFrame(rows), drawings=drawings, annotations=annotations,
              THRESHOLDS=[.3,.5], MIN_AREAS=[1,10], CLOSE_RADII=[0,2],
              display=lambda *args: None)
    manifest,_=ns['build_manifests']()
    assert 'weights_path' not in manifest
    assert not list(tmp_path.rglob('*.weights.npy'))
    ns['manifest']=manifest
    initial=[];make=ns['make_model']
    def capture_initial():
        m=make();initial.append({k:v.clone() for k,v in m.state_dict().items()});return m
    ns['make_model']=capture_initial
    history, cost = ns['train_comparison']()
    assert set(history.model) == set(ns['VARIANTS'])
    assert len(cost) == 3 and cost.parameters.nunique() == 1
    assert cost.optimizer_steps.nunique()==1
    for state in initial[1:]:
        for k in state:torch.testing.assert_close(state[k],initial[0][k],rtol=0,atol=0)
    for variant in ns['VARIANTS']:
        checkpoint = torch.load(tmp_path/variant/'best_model.pth', weights_only=False)
        assert checkpoint['variant'] == variant
        loaded, _ = models.load_checkpoint(tmp_path/variant/'best_model.pth')
        assert not loaded.training
    results, scores, inference_cost, paired = ns['evaluate_comparison']()
    assert ns['OUTPUT_DIR'] == tmp_path  # scoped paths restored
    assert set(scores.model) == set(ns['VARIANTS'])
    assert np.isfinite(scores[['pq','sq','rq','pixel_iou','pixel_dice']]).all().all()
    assert len(paired)==9 and set(paired.metric)=={'pq','sq','rq'}
    assert len(pd.read_csv(tmp_path/'fixed_postprocess_scores.csv'))==3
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


def test_accumulation_matches_sample_mean_and_short_final_window(ns):
    """No BatchNorm here: isolate accumulation math from physical-batch statistics."""
    from torch.utils.data import TensorDataset, DataLoader
    torch.set_num_threads(1)
    torch.manual_seed(31)
    images = torch.randn(11,1,8,8); targets = (torch.rand(11,1,8,8)>.7).float()
    dataset = TensorDataset(images,targets)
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


def scalar_lovasz_reference(logit,target):
    """Independent prefix-flip Jaccard calculation, including empty targets."""
    z=logit.flatten();t=target.flatten();margins=1-z*(2*t-1)
    order=torch.argsort(margins,descending=True)
    positives=int(t.sum());lost=added=0;previous=0.;result=z.sum()*0
    for index in order:
        if t[index]:lost+=1
        else:added+=1
        current=1-(positives-lost)/(positives+added)
        result=result+torch.relu(margins[index])*(current-previous)
        previous=current
    return result


@pytest.mark.parametrize('target_kind',['mixed','empty','full','one_pixel'])
def test_lovasz_matches_independent_jaccard_prefix_values_and_gradients(ns,target_kind):
    torch.manual_seed(39)
    z=torch.randn(2,1,4,4,requires_grad=True)
    target=(torch.rand_like(z)>.6).float()
    if target_kind=='empty':target.zero_()
    if target_kind=='full':target.fill_(1)
    if target_kind=='one_pixel':z=torch.randn(2,1,1,1,requires_grad=True);target=torch.tensor([0.,1.]).reshape_as(z)
    actual=ns['lovasz_hinge_per_tile'](z,target)
    expected=torch.stack([scalar_lovasz_reference(a,b) for a,b in zip(z,target)])
    torch.testing.assert_close(actual,expected)
    torch.testing.assert_close(torch.autograd.grad(actual.mean(),z,retain_graph=True)[0],
        torch.autograd.grad(expected.mean(),z)[0])


@pytest.mark.parametrize('variant',['baseline_bce_dice','bce_soft_iou','bce_lovasz_hinge'])
def test_each_arm_uses_selected_per_tile_overlap_and_equal_head_mean(ns,variant):
    torch.manual_seed(41)
    heads=tuple(torch.randn(2,1,8,8,requires_grad=True) for _ in range(3))
    target=(torch.rand_like(heads[0])>.8).float();target[1]=0
    actual,parts=ns['SegmentationLoss'](variant)(heads,target,True)
    overlap={'baseline_bce_dice':'dice_loss','bce_soft_iou':'soft_iou_loss','bce_lovasz_hinge':'lovasz_loss'}[variant]
    torch.testing.assert_close(actual,.5*parts['bce']+.5*parts[overlap])
    singles=[ns['SegmentationLoss'](variant)(h,target) for h in heads]
    torch.testing.assert_close(actual,torch.stack(singles).mean())
    grads=torch.autograd.grad(actual,heads)
    assert all(torch.isfinite(g).all() and g.abs().sum()>0 for g in grads)
    if variant!='bce_lovasz_hinge':assert parts['lovasz_loss']==0


def test_soft_iou_smoothing_matches_dice_jaccard_relationship(ns):
    torch.manual_seed(8)
    z=torch.randn(3,1,8,8,requires_grad=True);target=(torch.rand_like(z)>.75).float()
    p=z.sigmoid();a=(p*target).sum((1,2,3));b=(p+target).sum((1,2,3))
    expected=1-(a+.5)/(b-a+.5)
    _,parts=ns['SegmentationLoss']('bce_soft_iou')(z,target,True)
    torch.testing.assert_close(parts['soft_iou_loss'],expected.mean())
    dice=(2*a+1)/(b+1);iou=1-expected
    torch.testing.assert_close(dice,2*iou/(1+iou))


def test_reference_arms_do_not_sort_and_weight_cache_is_removed(ns):
    def forbidden(*a):raise AssertionError('Reference arm must not compute Lovasz sorting')
    ns['lovasz_hinge_per_tile']=forbidden
    z=torch.zeros(2,1,8,8,requires_grad=True);target=torch.zeros_like(z)
    for variant in ['baseline_bce_dice','bce_soft_iou']:
        ns['SegmentationLoss'](variant)(z,target).backward()
    all_source='\n'.join(sources())
    for token in ['instance_weighted_bce','weights_path','INSTANCE_WEIGHT_POWER','WEIGHT_CACHE_VERSION','InstanceWeightedBCEDiceLoss']:
        assert token not in all_source
    tree=ast.parse(sources()[11]);config=next(ast.literal_eval(n.value) for n in tree.body
        if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='CONFIG_SOURCE' for t in n.targets))
    assert config==sources()[1]


def test_perfect_binary_margins_have_zero_lovasz_loss(ns):
    target=torch.tensor([0.,1.,1.,0.]).reshape(1,1,2,2)
    z=((2*target-1)*2).requires_grad_()
    loss=ns['lovasz_hinge_per_tile'](z,target).mean()
    assert loss==0
    assert torch.autograd.grad(loss,z)[0].abs().sum()==0
