"""Synthetic notebook workflow tests; no real dataset discovery or long training."""
import ast
import json
import sys
import types
from pathlib import Path
import nbformat
import numpy as np
import pytest
import torch
from PIL import Image

NOTEBOOK=Path(__file__).with_name('Filament_UNet3Plus_Projection_Comparison.ipynb')


@pytest.fixture
def ns(tmp_path,monkeypatch):
    notebook=nbformat.read(NOTEBOOK,as_version=4)
    module=types.ModuleType('projection_notebook_test')
    monkeypatch.setitem(sys.modules,module.__name__,module)
    namespace=module.__dict__
    exec(notebook.cells[1].source,namespace)
    for cell in notebook.cells[3:]:
        if cell.cell_type!='code':continue
        tree=ast.parse(cell.source)
        tree.body=[n for n in tree.body if isinstance(n,(ast.Import,ast.ImportFrom,ast.FunctionDef,ast.ClassDef))]
        exec(compile(tree,'<notebook-definitions>','exec'),namespace)
    namespace.update(DEVICE=torch.device('cpu'),PROJECT_ROOT=tmp_path,PIPELINE_SHA256='synthetic',
                     RUN_DIR=tmp_path/'run',BASE_CHANNELS=2,CAT_CHANNELS=2,LEVELS=2,TILE=64,
                     EPOCHS=2,BATCH_SIZE=2,SEEDS=[42],COMPILE_MODEL=False,FUSED_ADAM=False,
                     DATA_FRACTION=.5,BOOTSTRAPS=20,SEED_BUDGET=0,TTA=False,
                     display=lambda *args:None)
    torch.set_num_threads(1);namespace['plt'].switch_backend('Agg')
    return namespace


def synthetic_data(ns,tmp_path):
    root=tmp_path/'data';images=root/'train/train_images';images.mkdir(parents=True)
    names=['train_a.png','train_b.png','val_a.png','val_b.png']
    coco=dict(images=[],annotations=[])
    for i,name in enumerate(names):
        image=np.full((64,64),160,dtype=np.uint8);image[20:30,20:25]=20
        Image.fromarray(image).save(images/name)
        coco['images'].append(dict(id=i,file_name=name,height=64,width=64))
        coco['annotations'].append(dict(id=i,image_id=i,segmentation=[[20,20,25,20,25,30,20,30]]))
    (root/'train/MAGFiLO_1.0_Annotations_kaggle2026_train.json').write_text(json.dumps(coco))
    split=tmp_path/'split.json';split.write_text(json.dumps(dict(train=names[:2],val=names[2:])))
    ns.update(DATA_ROOT_OVERRIDE=root,SPLIT_PATH_OVERRIDE=split,ANNOTATION_POLICY='none')
    ns['data']=ns['prepare_data']()


def test_notebook_valid_and_snapshot_current():
    notebook=nbformat.read(NOTEBOOK,as_version=4);nbformat.validate(notebook)
    for i,cell in enumerate(notebook.cells):
        if cell.cell_type=='code':
            compile(cell.source,f'<cell-{i}>','exec')
            assert cell.execution_count is None and cell.outputs==[]
    sources=ast.literal_eval(ast.parse(notebook.cells[3].source).body[0].value)
    for name,source in sources.items():
        assert source==(NOTEBOOK.parents[1]/'pipeline'/name).read_text(encoding='utf-8')
    assert 'EPOCHS = 50' in notebook.cells[1].source
    assert 'DATA_FRACTION = 0.10' in notebook.cells[1].source


def test_same_initialization_shapes_and_experimental_checkpoint(ns,tmp_path):
    models=[]
    for variant in ns['VARIANTS']:
        torch.manual_seed(42)
        models.append(ns['build_comparison_model'](variant,ns['architecture_config']()))
    for key,value in models[0].state_dict().items():
        torch.testing.assert_close(value,models[1].state_dict()[key],rtol=0,atol=0)
    for model in models:
        x=torch.randn(2,1,64,64);outputs=model(x)
        assert len(outputs)==2 and all(o.shape==x.shape for o in outputs)
        ns['UNet3PlusLoss']()(outputs,(x>0).float()).backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    path=tmp_path/'experimental.pth'
    model=models[1].eval().to(memory_format=torch.channels_last);x=torch.randn(2,1,64,64)
    torch.save(dict(comparison_format=1,fusion_order='project_first',architecture=ns['architecture_config'](),
                    model_state_dict=model.state_dict()),path)
    restored,_=ns['load_comparison_checkpoint'](path)
    torch.testing.assert_close(model(x),restored(x),rtol=0,atol=0)


@pytest.mark.parametrize('levels', [2, 4, 5])
@pytest.mark.parametrize('variant', ['resize_first', 'project_first'])
def test_pipeline_matches_comparison_order_and_gradients(ns, levels, variant):
    from pipeline.models import build_model
    architecture = dict(ns['architecture_config'](), levels=levels)
    torch.manual_seed(17)
    reference = ns['build_comparison_model'](variant, architecture)
    torch.manual_seed(17)
    production = build_model(base_ch=2, cat_channels=2, levels=levels, fusion_order=variant)
    image = torch.randn(2, 1, 32, 64)
    target = (image > 0).float()
    for training in (True, False):
        reference.train(training); production.train(training)
        expected, actual = reference(image), production(image)
        if training:
            for a, b in zip(expected, actual):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            ns['UNet3PlusLoss']()(expected, target).backward()
            ns['UNet3PlusLoss']()(actual, target).backward()
            for a, b in zip(reference.parameters(), production.parameters()):
                torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)
                assert torch.isfinite(b.grad).all()
        else:
            torch.testing.assert_close(expected, actual, rtol=0, atol=0)


@pytest.mark.parametrize('variant', ['resize_first', 'project_first', None])
def test_pipeline_checkpoint_order_roundtrip(tmp_path, variant):
    from pipeline.models import build_model, load_checkpoint
    from pipeline.train import save_checkpoint, parse_args
    order = variant or 'resize_first'
    model = build_model(base_ch=2, cat_channels=2, levels=3, fusion_order=order).eval()
    path = tmp_path/'model.pth'
    save_checkpoint(path, model, 1, 2)
    if variant is None:
        checkpoint = torch.load(path, weights_only=False)
        checkpoint.pop('fusion_order')
        torch.save(checkpoint, path)
    restored, metadata = load_checkpoint(path)
    assert restored.fusion_order == order
    assert metadata.get('fusion_order', 'resize_first') == order
    image = torch.randn(2, 1, 32, 32)
    torch.testing.assert_close(model(image), restored(image), rtol=0, atol=0)
    assert parse_args([]).fusion_order == 'project_first'
    assert parse_args(['--fusion-order', 'resize_first']).fusion_order == 'resize_first'
    assert parse_args([]).out_dir != parse_args(['--fusion-order', 'resize_first']).out_dir


def test_fresh_cache_and_exact_epoch_resume(ns,tmp_path):
    synthetic_data(ns,tmp_path)
    original_signature=ns['data']['manifest']['signature']
    assert ns['data']['manifest']['cache_build']['skipped_sources']==0
    assert ns['prepare_data']()['manifest']['signature']==original_signature
    ns['EPOCHS']=1;ns['train_one']('project_first',42)
    ns['EPOCHS']=2;ns['train_one']('project_first',42)
    resumed=torch.load(ns['RUN_DIR']/'seed_42/project_first/last_training.pt',weights_only=False)
    ns['RUN_DIR']=tmp_path/'continuous';ns['data']=ns['prepare_data']()
    ns['train_one']('project_first',42)
    continuous=torch.load(ns['RUN_DIR']/'seed_42/project_first/last_training.pt',weights_only=False)
    assert len(resumed['history'])==len(continuous['history'])==2
    for key,value in resumed['model_state_dict'].items():
        torch.testing.assert_close(value,continuous['model_state_dict'][key],rtol=0,atol=0)
    assert resumed['history'][-1]['val_dice']==continuous['history'][-1]['val_dice']
    ns['LEARNING_RATE']=.1
    with pytest.raises(ValueError,match='settings differ'):
        ns['train_one']('project_first',42)


def test_synthetic_train_frames_and_reports(ns,tmp_path):
    synthetic_data(ns,tmp_path)
    summary=ns['train_all']()
    assert set(summary.variant)==set(ns['VARIANTS'])
    scores=ns['evaluate_all']()
    assert len(scores)==2 and np.isfinite(scores.instance_pq).all()
    assert np.isfinite(scores.pixel_dice).all()
    ns['comparison_report']()
    assert (ns['RUN_DIR']/'comparison.png').stat().st_size>0
    assert (ns['RUN_DIR']/'paired_file_bootstrap.csv').exists()
    assert (ns['RUN_DIR']/'REPORT.md').exists()
    # Both comparison orders are usable by the ordinary pipeline loader.
    from pipeline.models import load_checkpoint
    for variant in ns['VARIANTS']:
        checkpoint=ns['RUN_DIR']/f'seed_42/{variant}/best_model.pth'
        model,meta=load_checkpoint(checkpoint)
        assert meta['batch_norm_backend']=='native'
        assert model.batch_norm_backend=='native'
        assert model.fusion_order == variant
        comparison,_=ns['load_comparison_checkpoint'](checkpoint)
        image=torch.randn(2,1,64,64).contiguous(memory_format=torch.channels_last)
        model=model.to(memory_format=torch.channels_last)
        torch.testing.assert_close(model(image),comparison(image),rtol=0,atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')
def test_projection_first_compiled_cuda_step(ns):
    from pipeline.models import build_model
    model=build_model(base_ch=2,cat_channels=2,levels=2).cuda().to(memory_format=torch.channels_last)
    assert model.fusion_order == 'project_first'
    compiled=torch.compile(ns['ModelWithLoss'](model,ns['UNet3PlusLoss']()),fullgraph=True)
    image=torch.randn(2,1,16,16,device='cuda').contiguous(memory_format=torch.channels_last)
    with torch.autocast('cuda',dtype=torch.float16):loss,_=compiled(image,(image>0).float())
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
