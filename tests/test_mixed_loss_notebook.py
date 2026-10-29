"""Validate the exact requested mixture and standalone single-model workflow."""
import ast
import os
from collections import defaultdict
from pathlib import Path
import nbformat
import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from pycocotools import mask as mu
from pipeline.models import load_checkpoint

BOOK=Path(__file__).with_name('Filament_Mixed_IoU_Lovasz.ipynb')

def definitions(source):
    tree=ast.parse(source);tree.body=[x for x in tree.body if isinstance(x,(ast.FunctionDef,ast.ClassDef))]
    return compile(tree,'<mixed_notebook>','exec')

@pytest.fixture
def ns():
    torch.set_num_threads(1)
    cells=nbformat.read(BOOK,as_version=4).cells
    n={'__name__':'mixed_loss_test'};exec(cells[1].source,n)
    n.update(DEVICE=torch.device('cpu'),COMPILE_MODEL=False,FUSED_ADAM=False,USE_DDP=False,
        USE_AMP=False,BASE_CHANNELS=1,CAT_CHANNELS=1,LEVELS=2,TILE=32,EPOCHS=1,
        BATCH_SIZE=2,MICRO_BATCH_SIZE=2,BOOTSTRAPS=20,INFERENCE_BATCH_SIZE=2,
        INFERENCE_STRIDE=32,SEED_BUDGET=3)
    for i in [3,5]:exec(definitions(cells[i].source),n)
    for i in [9,10,11,15,17,19,21,22]:exec(cells[i].source,n)
    exec(definitions(cells[23].source),n)
    n['selected_selector']=dict(n['DEFAULT_COMPONENT_FILTER'])
    return n

def test_notebook_worker_compilation_and_coefficient_defaults():
    book=nbformat.read(BOOK,as_version=4);nbformat.validate(book)
    for cell in book.cells:
        if cell.cell_type!='code':continue
        tree=ast.parse(cell.source);compile(tree,'<cell>','exec')
        for node in tree.body:
            if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id.endswith('_SOURCE') for t in node.targets):
                compile(ast.literal_eval(node.value),'<embedded>','exec')
    n={};exec(book.cells[1].source,n)
    assert n['VARIANTS']==['bce_iou_lovasz']
    assert (n['BCE_WEIGHT'],n['SOFT_IOU_WEIGHT'],n['LOVASZ_WEIGHT'])==(.2,.5,.3)
    config=next(ast.literal_eval(x.value) for x in ast.parse(book.cells[11].source).body
        if isinstance(x,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='CONFIG_SOURCE' for t in x.targets))
    assert config==book.cells[1].source

def test_mixed_value_and_gradients_equal_separate_terms_on_all_heads(ns):
    torch.manual_seed(23)
    target=(torch.rand(2,1,8,8)>.7).float();target[1]=0
    heads=tuple(torch.randn_like(target,requires_grad=True) for _ in range(4))
    loss,parts=ns['SegmentationLoss']()(heads,target,True)
    terms=[]
    for z in heads:
        p=z.sigmoid();a=(p*target).sum((1,2,3));mass=p.sum((1,2,3))+target.sum((1,2,3))
        bce=torch.nn.functional.binary_cross_entropy_with_logits(z,target,reduction='none').mean((1,2,3))
        iou=1-(a+.5)/(mass-a+.5)
        lovasz=ns['lovasz_hinge_per_tile'](z,target)
        terms.append((.2*bce+.5*iou+.3*lovasz).mean())
    expected=torch.stack(terms).mean()
    torch.testing.assert_close(loss,expected)
    torch.testing.assert_close(loss,.2*parts['bce']+.5*parts['soft_iou_loss']+.3*parts['lovasz_loss'])
    ag=torch.autograd.grad(loss,heads,retain_graph=True);eg=torch.autograd.grad(expected,heads)
    for a,b in zip(ag,eg):
        torch.testing.assert_close(a,b)
        assert torch.isfinite(a).all() and a.abs().sum()>0

@pytest.mark.parametrize('weights',[(.2,.5,.4),(-.1,.8,.3),(float('nan'),.5,.3)])
def test_invalid_coefficients_fail_before_training(ns,weights):
    ns.update(BCE_WEIGHT=weights[0],SOFT_IOU_WEIGHT=weights[1],LOVASZ_WEIGHT=weights[2])
    with pytest.raises(ValueError):ns['SegmentationLoss']()

def test_single_model_training_and_heldout_reports(ns,tmp_path):
    image_dir=tmp_path/'images';image_dir.mkdir()
    mask=np.zeros((32,32),np.uint8);mask[8:20,10:14]=1
    drawings=defaultdict(list);annotations=defaultdict(list);split={}
    for part in ['train','tune','test']:
        split[part]=[f'{part}_{i}.png' for i in range(2)]
        for name in split[part]:
            image=np.full(mask.shape,190,np.uint8);image[mask>0]=30
            Image.fromarray(image).save(image_dir/name)
            drawings[name].append(dict(id=name,file_name=name,height=32,width=32))
            r=mu.encode(np.asfortranarray(mask));r['counts']=r['counts'].decode('ascii')
            annotations[name].append(dict(segmentation=r))
    ns.update(OUTPUT_DIR=tmp_path,IMAGE_DIR=image_dir,split=split,drawings=drawings,annotations=annotations,
        display=lambda *a:None,THRESHOLDS=[.3,.5],MIN_AREAS=[1,10],CLOSE_RADII=[0,2])
    manifest,_=ns['build_manifests']();ns['manifest']=manifest
    history,cost=ns['train_experiment']()
    assert len(history)==len(cost)==1 and history.model.iloc[0]=='bce_iou_lovasz'
    model,ck=load_checkpoint(tmp_path/'bce_iou_lovasz/best_model.pth')
    assert not model.training
    cfg=ck['loss_config'];assert (cfg['bce'],cfg['soft_iou'],cfg['lovasz'])==(.2,.5,.3)
    assert ck['lr_schedule']['min_lr']==1e-4 and ck['lr_schedule']['max_lr']==5e-3
    assert ck['lr_scheduler_state_dict']['last_epoch']==int(history.optimizer_steps.iloc[-1])
    lrs=pd.read_csv(tmp_path/'bce_iou_lovasz/learning_rate_history.csv')
    assert lrs.lr_used.iloc[0]==pytest.approx(1e-4)
    assert {'train_bce','train_soft_iou_loss','train_lovasz_loss'}<=set(history)
    evaluation,scores,inference=ns['evaluate_model']()
    assert len(scores)==1 and np.isfinite(scores[['pq','pixel_iou']]).all().all()
    assert set(evaluation['per_drawing'].file)==set(split['test'])
    assert (tmp_path/'heldout_scores.csv').exists() and (tmp_path/'fixed_postprocess_scores.csv').exists()
    assert (tmp_path/'heldout_bootstrap.csv').exists()
    assert ns['OUTPUT_DIR']==tmp_path
    ns['evaluation']=evaluation
    ns['plt'].switch_backend('Agg')
    exec(definitions(nbformat.read(BOOK,as_version=4).cells[24].source),ns)
    ns['final_gallery']();ns['plt'].close('all')
    assert (tmp_path/'prediction_gallery.png').stat().st_size>0


@pytest.mark.skipif(os.environ.get('FILAMENT_TEST_CUDA')!='1',reason='Opt-in physical-batch-16 GPU update')
def test_local_cuda_mixed_loss_optimizer_update(ns):
    assert torch.cuda.is_available()
    ns.update(DEVICE=torch.device('cuda'),BASE_CHANNELS=12,CAT_CHANNELS=12,LEVELS=4,TILE=256)
    model=ns['make_model']().train();before=model.output.weight.detach().clone()
    x=torch.rand(16,1,256,256,device='cuda');target=torch.zeros_like(x);target[:,:,40:210,100:105]=1
    optimizer=torch.optim.Adam(model.parameters(),lr=3e-4,fused=True)
    scaler=torch.amp.GradScaler('cuda',init_scale=1024)
    torch.cuda.reset_peak_memory_stats()
    with torch.autocast('cuda',dtype=torch.float16):outputs=model(x)
    loss=ns['SegmentationLoss']()(outputs,target)
    scaler.scale(loss).backward();scaler.step(optimizer);scaler.update()
    assert torch.isfinite(loss) and not torch.equal(before,model.output.weight)
    print('Mixed loss CUDA physical batch 16, peak allocated GiB:',round(torch.cuda.max_memory_allocated()/2**30,3))


def test_cyclical_lr_reaches_requested_bounds_and_does_not_change_adam_betas(ns):
    p=torch.nn.Parameter(torch.zeros(1))
    opt=torch.optim.Adam([p],lr=.1)
    ns.update(BATCH_SIZE=2,MICRO_BATCH_SIZE=2,CLR_HALF_CYCLE_EPOCHS=2.)
    scheduler,half=ns['make_lr_scheduler'](opt,[0])
    assert half==2
    initial_betas=opt.param_groups[0]['betas']
    rates=[]
    for _ in range(9):
        rates.append(opt.param_groups[0]['lr'])
        opt.zero_grad();p.sum().backward();opt.step();scheduler.step()
    np.testing.assert_allclose(rates,[1e-4,.00255,.005,.00255,1e-4,.00255,.005,.00255,1e-4])
    assert opt.param_groups[0]['betas']==initial_betas


def test_scheduler_advances_only_after_successful_accumulated_update(ns):
    from torch.utils.data import TensorDataset,DataLoader
    ns.update(BATCH_SIZE=2,MICRO_BATCH_SIZE=1)
    model=torch.nn.Conv2d(1,1,1)
    opt=torch.optim.SGD(model.parameters(),lr=1e-4)
    images=torch.randn(4,1,8,8);targets=(torch.rand_like(images)>.7).float()
    loader=DataLoader(TensorDataset(images,targets),batch_size=1)
    scheduler,_=ns['make_lr_scheduler'](opt,loader)
    class SkipFirst:
        def __init__(self):self.attempt=0;self.value=8.
        def scale(self,loss):return loss
        def get_scale(self):return self.value
        def step(self,optimizer):
            self.attempt+=1
            if self.attempt>1:optimizer.step()
        def update(self):
            if self.attempt==1:self.value/=2
    trace=[]
    metrics=ns['epoch_pass'](model,loader,opt,SkipFirst(),lr_scheduler=scheduler,lr_history=trace)
    assert metrics['optimizer_steps']==1 and metrics['amp_skipped_updates']==1
    assert scheduler.last_epoch==1 and len(trace)==1
    assert trace[0]['lr_used']==pytest.approx(1e-4)
    before=scheduler.last_epoch
    ns['epoch_pass'](model,loader)
    assert scheduler.last_epoch==before
