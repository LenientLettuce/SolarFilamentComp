"""Check loss semantics and the local three-arm notebook end to end on tiny data."""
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
from pipeline import models

BOOK=Path(__file__).with_name('Filament_Instance_Connectivity_Local.ipynb')

def definitions(source):
    tree=ast.parse(source)
    tree.body=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))]
    return compile(tree,'<notebook_definitions>','exec')

@pytest.fixture
def ns():
    torch.set_num_threads(1)
    cells=nbformat.read(BOOK,as_version=4).cells
    n={'__name__':'instance_loss_test'}
    exec(cells[1].source,n)
    n.update(DEVICE=torch.device('cpu'),COMPILE_MODEL=False,FUSED_ADAM=False,USE_DDP=False,
        USE_AMP=False,BASE_CHANNELS=1,CAT_CHANNELS=1,LEVELS=2,TILE=32,EPOCHS=1,
        BATCH_SIZE=2,MICRO_BATCH_SIZE=2,CLDICE_ITERATIONS=2,BOOTSTRAPS=20,
        INFERENCE_BATCH_SIZE=2,INFERENCE_STRIDE=32,SEED_BUDGET=3)
    for i in [3,5]: exec(definitions(cells[i].source),n)
    for i in [9,10,11,15,17,19,21,22]: exec(cells[i].source,n)
    exec(definitions(cells[23].source),n)
    n['selected_selector']=dict(n['DEFAULT_COMPONENT_FILTER'])
    return n

def test_standalone_cells_and_worker_sources_compile():
    book=nbformat.read(BOOK,as_version=4);nbformat.validate(book)
    for cell in book.cells:
        if cell.cell_type!='code':continue
        tree=ast.parse(cell.source);compile(tree,'<cell>','exec')
        for node in tree.body:
            if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id.endswith('_SOURCE') for t in node.targets):
                compile(ast.literal_eval(node.value),'<embedded>','exec')
    ns={};exec(book.cells[1].source,ns)
    assert ns['LEVELS']==4 and ns['BASE_CHANNELS']==ns['CAT_CHANNELS']==40
    assert ns['FUSION_ORDER']=='project_first' and ns['BATCH_NORM_BACKEND']=='native'
    assert ns['BATCH_SIZE']==64 and ns['MICRO_BATCH_SIZE']==8 and not ns['USE_DDP']
    assert len(ns['REFERENCE_SPLIT']['train'])==601 and len(ns['REFERENCE_SPLIT']['val'])==106

def test_baseline_loss_and_gradients_match_current_pipeline(ns):
    torch.manual_seed(7)
    heads=tuple(torch.randn(2,1,16,16,requires_grad=True) for _ in range(3))
    target=(torch.rand_like(heads[0])>.7).float()
    actual,parts=ns['BaselineLossAdapter']()(heads,target,None,None,None,True)
    expected=models.UNet3PlusLoss()(heads,target)
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    torch.testing.assert_close(actual,.3*parts['bce']+.7*parts['dice_loss'])
    for a,b in zip(torch.autograd.grad(actual,heads,retain_graph=True),torch.autograd.grad(expected,heads)):
        torch.testing.assert_close(a,b,rtol=0,atol=0)

def test_single_instance_full_region_matches_union_dice(ns):
    ns['LOSS_VARIANT']='instance_dice'
    z=torch.randn(2,1,16,16,requires_grad=True)
    target=(torch.rand_like(z)>.7).float()
    actual=ns['UNet3PlusLoss']()(z,target,target.to(torch.uint8),torch.ones_like(target,dtype=torch.uint8),torch.ones(2,1,dtype=torch.bool))
    expected=models.UNet3PlusLoss()(z,target)
    torch.testing.assert_close(actual,expected)
    torch.testing.assert_close(torch.autograd.grad(actual,z,retain_graph=True)[0],torch.autograd.grad(expected,z)[0])

def test_instance_average_gives_small_object_equal_weight_and_skips_topology(ns):
    ns['LOSS_VARIANT']='instance_dice'
    def forbidden(*args):raise AssertionError('Instance-only arm must not skeletonize')
    ns['soft_skeleton']=forbidden
    criterion=ns['UNet3PlusLoss']()
    p=torch.full((1,1,16,16),.2,requires_grad=True)
    masks=torch.zeros(1,2,16,16,dtype=torch.uint8)
    masks[0,0,2:10,2:10]=1;masks[0,1,12:14,12:14]=1
    regions=masks.clone();valid=torch.ones(1,2,dtype=torch.bool)
    expected=torch.stack([1-(.2*area+.5)/(.2*area+.5*.8*area+.5) for area in [torch.tensor(64.),torch.tensor(4.)]]).mean()
    actual=criterion.instance_overlap_loss(p,masks,regions,valid)
    torch.testing.assert_close(actual,expected)
    loss,parts=criterion(torch.logit(p),masks.amax(1,keepdim=True).float(),masks,regions,valid,True)
    assert parts['cldice_loss']==0 and criterion.instance_weight==pytest.approx(.7)
    loss.backward();assert torch.isfinite(p.grad).all()

@pytest.mark.parametrize('checkpointing',[False,True])
def test_connectivity_term_changes_gradient_and_handles_empty_targets(ns,checkpointing):
    ns.update(LOSS_VARIANT='instance_dice_cldice',LOSS_CHECKPOINTING=checkpointing)
    target=torch.zeros(2,1,16,16);target[0,:,3:13,7:9]=1
    z=torch.full_like(target,-2.,requires_grad=True)
    with torch.no_grad():z[0,:,3:7,7:9]=2;z[0,:,9:13,7:9]=2
    masks=target.to(torch.uint8);regions=torch.ones_like(masks);valid=torch.tensor([[True],[False]])
    actual,parts=ns['UNet3PlusLoss']()(z,target,masks,regions,valid,True)
    torch.testing.assert_close(actual,.3*parts['bce']+.6*parts['instance_overlap_loss']+.1*parts['cldice_loss'])
    grad=torch.autograd.grad(actual,z,retain_graph=True)[0]
    top_grad=torch.autograd.grad(parts['cldice_loss'],z)[0]
    assert torch.isfinite(grad).all() and top_grad.abs().sum()>0

def test_three_arm_training_checkpoint_reports_and_gallery(ns,tmp_path):
    image_dir=tmp_path/'images';image_dir.mkdir()
    mask=np.zeros((32,32),np.uint8);mask[8:20,10:14]=1
    mp=tmp_path/'target.npy';np.save(mp,mask)
    ip=tmp_path/'target.instances.npz'
    np.savez_compressed(ip,boxes=np.array([[8,10,20,14]]),mask_0=mask[8:20,10:14])
    drawings=defaultdict(list);annotations=defaultdict(list);rows=[];split={}
    for part in ['train','tune','test']:
        split[part]=[f'{part}_{i}.png' for i in range(2)]
        for name in split[part]:
            image=np.full((32,32),190,np.uint8);image[mask>0]=30;Image.fromarray(image).save(image_dir/name)
            drawings[name].append(dict(id=name,file_name=name,height=32,width=32))
            rle=mu.encode(np.asfortranarray(mask));rle['counts']=rle['counts'].decode('ascii')
            annotations[name].append(dict(segmentation=rle))
            rows.append(dict(split=part,file=name,drawing=name,y=0,x=0,reason='grid',mask_path=str(mp),instances_path=str(ip)))
    ns.update(OUTPUT_DIR=tmp_path,IMAGE_DIR=image_dir,split=split,manifest=pd.DataFrame(rows),drawings=drawings,
        annotations=annotations,THRESHOLDS=[.3,.5],MIN_AREAS=[1,10],CLOSE_RADII=[0,2],display=lambda *args:None)
    initial=[];make=ns['make_model']
    def capture():
        m=make();initial.append({k:v.clone() for k,v in m.state_dict().items()});return m
    ns['make_model']=capture
    h,c=ns['train_comparison']()
    assert len(c)==3 and c.parameters.nunique()==1 and c.optimizer_steps.nunique()==1
    for state in initial[1:]:
        for k in state:torch.testing.assert_close(state[k],initial[0][k],rtol=0,atol=0)
    assert {'train_tile_dice','tune_tile_dice','train_instance_overlap_loss'}<=set(h.columns)
    for variant in ns['VARIANTS']:
        loaded,ck=models.load_checkpoint(tmp_path/variant/'best_model.pth')
        assert ck['fusion_order']=='project_first' and ck['batch_norm_backend']=='native'
        assert not loaded.training
    results,scores,cost,paired=ns['evaluate_comparison']()
    assert len(scores)==3 and len(paired)==9
    assert np.isfinite(scores[['pq','sq','rq','pixel_dice']]).all().all()
    assert len(pd.read_csv(tmp_path/'fixed_postprocess_scores.csv'))==3
    assert (cost.groupby(['split','file']).tiles.nunique()==1).all()
    ns['comparison']=results
    ns['plt'].switch_backend('Agg')
    exec(definitions(nbformat.read(BOOK,as_version=4).cells[24].source),ns)
    ns['final_gallery']();ns['plt'].close('all')
    assert (tmp_path/'comparison_gallery.png').stat().st_size>0

def test_accumulation_weights_incomplete_window_by_actual_samples(ns):
    ns.update(LOSS_VARIANT='baseline_bce_dice',BATCH_SIZE=4,MICRO_BATCH_SIZE=2)
    torch.manual_seed(19)
    model=torch.nn.Conv2d(1,1,1)
    reference=torch.nn.Conv2d(1,1,1);reference.load_state_dict(model.state_dict())
    x=torch.randn(3,1,8,8);y=(torch.rand_like(x)>.7).float()
    batches=[]
    for a,b in [(0,2),(2,3)]:
        batches.append((x[a:b],y[a:b],torch.zeros(b-a,1,8,8,dtype=torch.uint8),
            torch.zeros(b-a,1,8,8,dtype=torch.uint8),torch.zeros(b-a,1,dtype=torch.bool)))
    class Loader:
        batch_size=2
        sampler=range(3)
        def __len__(self):return len(batches)
        def __iter__(self):return iter(batches)
    opt=torch.optim.SGD(model.parameters(),lr=.1)
    expected_opt=torch.optim.SGD(reference.parameters(),lr=.1)
    expected=models.UNet3PlusLoss()(reference(x),y);expected.backward();expected_opt.step()
    result=ns['epoch_pass'](model,Loader(),opt,torch.amp.GradScaler('cpu',enabled=False))
    assert result['optimizer_steps']==1 and result['tiles']==3
    for a,b in zip(model.parameters(),reference.parameters()):torch.testing.assert_close(a,b)

@pytest.mark.skipif(os.environ.get('FILAMENT_TEST_CUDA')!='1',reason='Opt-in full-size local GPU memory/update check')
def test_default_architecture_three_losses_fit_and_update_on_cuda(ns):
    assert torch.cuda.is_available()
    ns.update(DEVICE=torch.device('cuda'),BASE_CHANNELS=40,CAT_CHANNELS=40,LEVELS=4,
        CLDICE_ITERATIONS=20,LOSS_CHECKPOINTING=True,INSTANCE_CHUNK_SIZE=4)
    x=torch.rand(8,1,256,256,device='cuda')
    y=torch.zeros_like(x);y[:,:,40:210,100:105]=1
    masks=y.to(torch.uint8);regions=torch.ones_like(masks);valid=torch.ones(8,1,device='cuda',dtype=torch.bool)
    for variant in ns['VARIANTS']:
        ns['LOSS_VARIANT']=variant
        torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
        model=ns['make_model']().train()
        before=model.output.weight.detach().clone()
        opt=torch.optim.Adam(model.parameters(),lr=3e-4)
        scaler=torch.amp.GradScaler('cuda')
        with torch.autocast('cuda',dtype=torch.float16):outputs=model(x)
        criterion=ns['BaselineLossAdapter']() if variant=='baseline_bce_dice' else ns['UNet3PlusLoss']()
        loss=criterion(outputs,y,masks,regions,valid)
        scaler.scale(loss).backward();scaler.step(opt);scaler.update()
        assert torch.isfinite(loss) and not torch.equal(before,model.output.weight)
        print(variant,'peak allocated GiB',round(torch.cuda.max_memory_allocated()/2**30,3))
        del outputs,criterion,loss,opt,scaler,model,before
