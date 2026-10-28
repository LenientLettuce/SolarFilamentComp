"""Synthetic-only checks for the depth comparison; never discover or read real data."""
import ast
import json
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd
import pytest
import torch

NOTEBOOK = Path(__file__).with_name('Filament_UNet3Plus_Depth_Comparison.ipynb')


@pytest.fixture
def ns(tmp_path):
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    namespace = {'__name__': 'depth_notebook_test'}
    exec(notebook.cells[1].source, namespace)
    # Only imports/functions from bootstrap; no snapshot extraction or data discovery.
    tree = ast.parse(notebook.cells[3].source)
    tree.body = [node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef))]
    exec(compile(tree, '<bootstrap-definitions>', 'exec'), namespace)
    namespace.update(DEVICE=torch.device('cpu'), OUTPUT_DIR=tmp_path,
                     BASE_CHANNELS=1, CAT_CHANNELS=1, DEEP_SUPERVISION=True,
                     TILE=64, BATCH_SIZE=2,
                     SEEDS=[42], DEPTHS=[1, 2, 6], TIME_LIMIT_MINUTES=.05,
                     TRAIN_BATCHES_PER_CHECK=1, PATIENCE=1, MIN_CHECKS=1,
                     MIN_DELTA=1., BENCHMARK_WARMUP=1, BENCHMARK_REPEATS=2,
                     INFERENCE_BATCH_SIZE=2, BOOTSTRAPS=20,
                     EXPERIMENT_ID='synthetic', SNAPSHOT_SHA256='synthetic',
                     policy_summary={'policy': 'none'}, display=lambda *args: None)
    for cell in notebook.cells[4:]:
        if cell.cell_type != 'code':
            continue
        tree = ast.parse(cell.source)
        tree.body = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef))]
        exec(compile(tree, '<notebook-definitions>', 'exec'), namespace)
    torch.set_num_threads(1)
    namespace['plt'].switch_backend('Agg')
    return namespace


def test_notebook_and_snapshot_are_valid():
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(notebook)
    for index, cell in enumerate(notebook.cells):
        if cell.cell_type == 'code':
            compile(cell.source, f'<cell-{index}>', 'exec')
            assert cell.execution_count is None and cell.outputs == []
    tree = ast.parse(notebook.cells[3].source)
    sources = ast.literal_eval(tree.body[0].value)
    for name, source in sources.items():
        compile(source, name, 'exec')
        assert source == (NOTEBOOK.parents[1]/'pipeline'/name).read_text(encoding='utf-8')


@pytest.mark.parametrize('depth', range(1, 7))
def test_depth_shapes_gradients_checkpoint(ns, tmp_path, depth):
    model = ns['make_model'](depth).train()
    image = torch.randn(2, 1, 64, 64)
    outputs = model(image)
    assert len(outputs) == depth
    assert all(head.shape == image.shape for head in outputs)
    loss = ns['UNet3PlusLoss']()(outputs, (image > 0).float())
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    model.eval()
    expected = model(image).detach()
    path = tmp_path/f'depth-{depth}.pth'
    torch.save(dict(architecture=dict(base_channels=1,cat_channels=1,deep_supervision=True,levels=depth),
                    model_state_dict=model.state_dict()),path)
    loaded, _ = ns['load_depth_checkpoint'](path)
    torch.testing.assert_close(loaded(image), expected)


@pytest.mark.parametrize('depth', range(2, 6))
def test_existing_depths_exactly_match_pipeline(ns, depth):
    from pipeline.models import UNet3Plus
    torch.manual_seed(17)
    reference = UNet3Plus(1, 1, True, depth, fusion_order='resize_first')
    torch.manual_seed(17)
    generalized = ns['make_model'](depth)
    assert reference.state_dict().keys() == generalized.state_dict().keys()
    for key, value in reference.state_dict().items():
        torch.testing.assert_close(value, generalized.state_dict()[key], rtol=0, atol=0)
    image = torch.randn(2,1,64,64)
    for a,b in zip(reference(image),generalized(image)):
        torch.testing.assert_close(a,b,rtol=0,atol=0)


def test_plateau_and_continuous_chunks(ns):
    stopper = ns['PlateauStopper'](patience=2,min_delta=.01,min_checks=2)
    assert not stopper.update(.5)
    assert not stopper.update(.505)
    assert stopper.update(.506)
    assert not stopper.update(.52)
    chunks = ns['ContinuousTrainingChunks']([1,2,3],2)
    assert list(chunks) == [1,2]
    assert list(chunks) == [3,1]
    assert chunks.traversals == 1


def synthetic_loaders(ns):
    from torch.utils.data import DataLoader, TensorDataset
    generator = torch.Generator().manual_seed(9)
    images = torch.rand(4,1,64,64,generator=generator)
    masks = (images>.6).float()
    loader = DataLoader(TensorDataset(images,masks),batch_size=2)
    return ns['ContinuousTrainingChunks'](loader,1),loader


def test_training_plateau_budget_reuse_and_efficiency(ns, tmp_path):
    ns['training_loaders'] = lambda seed: synthetic_loaders(ns)
    ns['TIME_LIMIT_MINUTES'] = .5
    status = ns['train_one'](2,42)
    assert status['status'] == 'completed' and status['stop_reason'] == 'validation_plateau'
    assert status['checks'] == 2
    assert ns['train_one'](2,42) == status
    ns['TIME_LIMIT_MINUTES'] = 1e-8
    status = ns['train_one'](1,42)
    assert status['stop_reason'] == 'time_limit' and status['checks'] == 1
    assert status['overrun_seconds'] > 0
    model,_ = ns['load_depth_checkpoint'](tmp_path/'depth_2/seed_42/best_model.pth')
    rows = ns['benchmark'](model)
    assert {r['batch_size'] for r in rows} == {1,2}
    assert all(r['conv_macs_per_tile'] > 0 and r['median_batch_ms'] > 0 for r in rows)


def test_bootstrap_empty_conventions_and_pooling(ns):
    pixels = np.array([[2,1,1,4],[0,0,0,8]],dtype=float)
    instances = np.array([[1,1,1,.75],[0,0,0,0]],dtype=float)
    estimates = ns['pooled_bootstrap_values'](pixels,instances,np.array([[0,1],[1,1]]))
    np.testing.assert_allclose(estimates['pixel_dice'],[2/3,1])
    np.testing.assert_allclose(estimates['instance_pq'],[.375,1])
    np.testing.assert_allclose(estimates['instance_sq'],[.75,0])


def test_synthetic_data_preparation_split_cache_and_provenance(ns, tmp_path):
    from PIL import Image
    dataset = tmp_path/'synthetic_data'
    image_dir = dataset/'train/train_images'
    image_dir.mkdir(parents=True)
    names = ['train_a.png','train_b.png','validation_a.png','validation_b.png',
             'validation_c.png','validation_d.png']
    coco = dict(images=[],annotations=[])
    for index,name in enumerate(names):
        Image.fromarray(np.full((64,64),150,np.uint8)).save(image_dir/name)
        coco['images'].append(dict(id=index,file_name=name,height=64,width=64))
        coco['annotations'].append(dict(id=index,image_id=index,
                                       segmentation=[[10,10,20,10,20,30,10,30]]))
    (dataset/'train/MAGFiLO_1.0_Annotations_kaggle2026_train.json').write_text(json.dumps(coco))
    saved = tmp_path/'synthetic_split.json'
    saved.write_text(json.dumps(dict(train=names[:2],val=names[2:])))
    ns.update(DATASET_ROOT=dataset,SPLIT_OVERRIDE=saved,ANNOTATION_POLICY='none',
              DATA_PERCENT=50.0)
    ns['prepare_data']()
    identifier = ns['EXPERIMENT_ID']
    assert all(len(ns['split'][part]) == 1 for part in ['train','tune','holdout'])
    assert all(ns['sample_ids'].values())
    assert Path(ns['cache_path']).is_file()
    ns['prepare_data']()
    assert ns['EXPERIMENT_ID'] == identifier


def test_synthetic_full_frame_evaluation_and_reports(ns, tmp_path, monkeypatch):
    from PIL import Image
    import pipeline.evaluate
    monkeypatch.setattr(pipeline.evaluate, 'IMAGE_SIZE', 64)
    ns['training_loaders'] = lambda seed: synthetic_loaders(ns)
    ns.update(DEPTHS=[1,2], TIME_LIMIT_MINUTES=1e-8,
              DATASET_ROOT=tmp_path, THRESHOLDS=[.3,.5], MIN_AREAS=[1,5],
              CLOSE_RADII=[0], INFERENCE_STRIDE=64, SEED_BUDGET=0,
              TTA=False, INFERENCE_MODE='grid', EXAMPLES_PER_GROUP=1)
    image_dir = tmp_path/'train/train_images'
    image_dir.mkdir(parents=True)
    names = ['tune.png','holdout_a.png','holdout_b.png']
    image = np.full((64,64),190,np.uint8)
    image[20:40,29:34] = 20
    annotations,drawings = [],[]
    for index,name in enumerate(names):
        Image.fromarray(image).save(image_dir/name)
        drawings.append(dict(id=index,file_name=name,height=64,width=64))
        annotations.append(dict(id=index,image_id=index,segmentation=[[29,20,34,20,34,40,29,40]]))
    ns.update(coco=dict(images=drawings,annotations=annotations),
              split=dict(tune=names[:1],holdout=names[1:]))
    # Synthetic holdout tiles, no real SQLite cache.
    from torch.utils.data import TensorDataset
    monkeypatch.setitem(ns,'CachedFilamentTileDataset',lambda *args,**kwargs:
                        TensorDataset(torch.rand(4,1,64,64),torch.zeros(4,1,64,64)))
    ns.update(cache_path=tmp_path/'unused.sqlite',sample_ids={'holdout':['synthetic']})
    ns['training_summary'] = ns['train_all']()
    scores,efficiency,costs = ns['evaluate_all']()
    assert len(scores) == 2 and np.isfinite(scores.instance_pq).all()
    ns.update(heldout_scores=scores,efficiency=efficiency,frame_costs=costs)
    report = ns['comparison_report']()
    assert set(report.depth) == {1,2}
    assert (tmp_path/'paired_bootstrap_deltas.csv').is_file()
    assert (tmp_path/'comparison.png').stat().st_size > 0
    assert (tmp_path/'REPORT.md').is_file()
    ns['plt'].close('all')
