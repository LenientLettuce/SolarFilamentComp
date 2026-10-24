"""Synthetic checks for the standalone dense-crop notebook; no real training run."""
import ast
import json
import os
from pathlib import Path

os.environ.setdefault('MPLBACKEND', 'Agg')
import numpy as np
import pytest
import torch
from PIL import Image

NOTEBOOK = Path(__file__).with_name('Filament_Dense_Stride64.ipynb')


def source(tag):
    notebook = json.loads(NOTEBOOK.read_text(encoding='utf-8'))
    return next(''.join(c['source']) for c in notebook['cells']
                if tag in c.get('metadata', {}).get('tags', []))


def run(ns, tag, definitions=False):
    tree = ast.parse(source(tag))
    if definitions:
        tree.body = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
    exec(compile(tree, str(NOTEBOOK)+':'+tag, 'exec'), ns)


def namespace():
    ns = {'__name__': '__smoke__'}
    run(ns, 'config')
    ns.update(TILE=32, SHIFT=8, DEVICE=torch.device('cpu'), FUSED_ADAM=False,
              COMPILE_MODEL=False, USE_AMP=False, USE_DDP=False, TTA=False,
              EPOCHS=1, BATCH_SIZE=2, BASE_CHANNELS=1, CAT_CHANNELS=1, LEVELS=5,
              RUN_FRACTION=1., BOOTSTRAPS=10, PRED_GROUP_RADIUS=1,
              MAX_EXTRA_TILES=16, THRESHOLDS=[.5], MIN_AREAS=[1], CLOSE_RADII=[0])
    torch.set_num_threads(1)
    for tag in ['data', 'tiling', 'crop_gallery']:
        run(ns, tag, True)
    for tag in ['model', 'training_functions', 'distributed_launch', 'components']:
        run(ns, tag)
    for tag in ['postprocess', 'inference', 'metrics', 'evaluation_functions', 'analytics']:
        run(ns, tag, True)
    ns['display'] = lambda *args: None
    return ns


def obj(mask):
    y, x = np.nonzero(mask)
    return dict(mask=mask.astype(np.uint8), area=int(mask.sum()),
                box=(int(y.min()), int(x.min()), int(y.max()+1), int(x.max()+1)))


def test_schema_standalone_sources_and_one_model():
    import nbformat
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(notebook)
    for cell in notebook.cells:
        if cell.cell_type == 'code':
            assert cell.execution_count is None and cell.outputs == []
            ast.parse(cell.source)
    ns = namespace()
    for name in ['MODEL_SOURCE', 'TRAINING_SOURCE', 'CONFIG_SOURCE', 'DDP_WORKER_SOURCE']:
        tree = ast.parse(ns[name])
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert not (node.module or '').startswith('pipeline')
    assert "variant='dense'" in ns['TRAINING_SOURCE']
    assert 'train_comparison' not in ns['TRAINING_SOURCE']
    assert "'fused':True" in ns['TRAINING_SOURCE']


def test_large_walk_retains_intermediate_views_and_reports_cap():
    ns = namespace()
    mask = np.zeros((128, 128), np.uint8)
    mask[21:24, 4:120] = 1
    item = obj(mask)
    coords, trace = ns['training_coords']([item], mask)
    path = ns['dense_walk'](item)
    assert len(path) == 6
    assert all(c in coords for c in path)
    assert len(trace) == 6 and all(r['large'] for r in trace)
    assert all(max(abs(a-b) for a,b in zip(p,q)) == 8 for p,q in zip(path,path[1:]))
    grid = [c for c in ns['grid_coords'](mask.shape)
            if mask[c[0]:c[0]+32,c[1]:c[1]+32].any()]
    assert all(c in coords and coords[c] == 'grid' for c in grid)
    assert path[1] in coords  # intermediate views are never discarded
    seen = np.zeros_like(mask, bool)
    for y,x in path: seen[y:y+32,x:x+32]=True
    assert mask[seen].sum() < mask.sum()  # cap is real, not a full-coverage claim


def test_small_thin_and_diagonal_crossings_fully_contained():
    ns = namespace()
    for box in [(8,24,10,48), (24,24,48,48), (63,90,64,116)]:
        mask = np.zeros((128,128), np.uint8)
        y,x,b,r=box; mask[y:b,x:r]=1
        item=obj(mask)
        coords,trace=ns['training_coords']([item],mask)
        assert ns['instance_coverage'](item,coords)[0]
        assert len(trace)<=2 and not any(t['large'] for t in trace)
        assert all(0<=yy<=96 and 0<=xx<=96 for yy,xx in coords)
    contained=np.zeros((64,64),np.uint8); contained[2:5,2:7]=1
    _,trace=ns['training_coords']([obj(contained)],contained)
    assert trace==[]


def test_selector_keeps_thin_evidence_and_grouping_does_not_paint_masks():
    ns=namespace()
    ns['largest_solar_disk']=lambda image:np.ones(image.shape,bool)
    image=np.full((128,128),180,np.uint8)
    image[40,10:60]=20; image[40,63:110]=20
    config=dict(clahe_clip_limit=3.5,weak_percentile=90.,strong_percentile=98.,
                bridge_radius=2,background_sigma=18.,min_seed_area=1)
    evidence,labels,stats=ns['candidate_regions'](image,config)
    assert evidence[40,10:60].all() and evidence[40,63:110].all()
    assert not evidence[40,61]
    assert labels[40,20] == labels[40,90] != 0
    assert (evidence & (labels>0)).sum()==evidence.sum()
    assert not ns['candidate_regions'](np.full((128,128),180,np.uint8),config)[0].any()
    mask=np.zeros_like(image);mask[40,10:110]=1
    metrics=ns['selector_diagnostics'](image,[obj(mask)],config)
    assert metrics['thin_coverage']==1 and metrics['instance_coverage']==1


def test_refinement_geometry_budget_and_probability_stitching():
    ns=namespace()
    evidence=np.zeros((128,128),bool); evidence[40,4:124]=True
    labels,stats=ns['group_evidence'](evidence,1)
    coords,events=ns['refinement_coords'](evidence,labels,stats,set(),100)
    assert 1<len(coords)<=6 and len(coords)==len(set(coords))
    assert len(events)==len(coords)
    assert all(0<=y<=96 and 0<=x<=96 for y,x in coords)
    assert max(ns['axis_starts'](126,128,128))<=96
    short=np.zeros_like(evidence); short[25,27:44]=True
    lab,st=ns['group_evidence'](short,0)
    coords,_=ns['refinement_coords'](short,lab,st,{(0,0),(0,32)},10)
    assert len(coords)==1  # small but grid-clipped group also gets a containing view
    ns['candidate_regions']=lambda image,selector=None:(evidence,labels,stats)
    class Bright(torch.nn.Module):
        def forward(self,x): return (x-.5)*20
    image=np.full((128,128),255,np.uint8)
    probability,cost,events=ns['infer'](Bright(),image)
    assert cost['added_tiles']>0 and cost['added_tiles']<=ns['MAX_EXTRA_TILES']
    assert cost['tiles']==cost['base_tiles']+cost['added_tiles']
    assert np.isfinite(probability).all() and probability.max()<=1
    # Output is a blend of model probabilities, not restricted to candidate pixels.
    assert probability[40,20]>.99 and probability[41,20]>.99
    ns['MAX_EXTRA_TILES']=1
    _,cost,_=ns['infer'](Bright(),image)
    assert cost['added_tiles']==1 and cost['extra_cap_reached']


def test_synthetic_end_to_end(tmp_path):
    ns=namespace()
    root=tmp_path/'dataset'; images=root/'train'/'train_images'; images.mkdir(parents=True)
    drawings=[]; annotations=[]
    for i in range(6):
        name=f'frame_{i}.png'
        image=np.full((128,128),170,np.uint8); image[20:24,4:120]=20
        Image.fromarray(image).save(images/name)
        for annotator in range(2 if i==5 else 1):
            ident=f'{i}_{annotator}'
            drawings.append(dict(id=ident,file_name=name,height=128,width=128))
            annotations.append(dict(id=ident,image_id=ident,segmentation=[[4,20,119,20,119,23,4,23]]))
    (root/'train'/'MAGFiLO_1.0_Annotations_kaggle2026_train.json').write_text(json.dumps(dict(images=drawings,annotations=annotations)))
    saved=tmp_path/'split.json'; saved.write_text(json.dumps(dict(
        train=['frame_0.png','frame_1.png'],val=[f'frame_{i}.png' for i in range(2,6)])))
    ns.update(DATASET_ROOT=root,SPLIT_PATH=saved,OUTPUT_DIR=tmp_path/'run',kaggle=False)
    ns['prepare_data']()
    manifest,coverage=ns['build_manifests']();ns.update(manifest=manifest,coverage=coverage)
    assert set(manifest.reason)<= {'grid','large_stride','small_checkpoint'}
    assert coverage[coverage.large].cap_shortfall.all()
    assert (coverage.walk_views<=6).all()
    ns['plot_training_views']()
    # Exercise notebook launcher selection and eager training, without full-size data.
    history,cost=ns['train_model']()
    assert cost.model.tolist()==['dense'] and cost.world_size.tolist()==[1]
    checkpoint=torch.load(ns['OUTPUT_DIR']/'dense_best.pth',map_location='cpu',weights_only=False)
    assert not any(k.startswith('_orig_mod.') for k in checkpoint['model_state_dict'])
    ns['SELECTOR_CONFIGS']=[ns['SELECTOR_CONFIGS'][0]]
    selected,table=ns['tune_selector']();ns['selected_selector']=selected
    tuning=__import__('pandas').read_csv(ns['OUTPUT_DIR']/'selector_tune_per_drawing.csv')
    assert set(tuning.file)==set(ns['split']['tune'])
    assert not set(tuning.file)&set(ns['split']['test'])
    paths,cost=ns['cache_probabilities']()
    scores,per_drawing,instances,post,sweep=ns['evaluate_experiment'](paths)
    assert len(scores)==1 and np.isfinite(scores.pq).all()
    assert set(per_drawing.file)==set(ns['split']['test'])
    assert set(instances.file)==set(ns['split']['test'])
    assert set(per_drawing[per_drawing.file=='frame_5.png'].drawing)=={'5_0','5_1'}
    ns['bootstrap_test'](per_drawing)
    ns.update(paths=paths,per_drawing=per_drawing,selected_post=post)
    ns['final_gallery']()
    for name in ['crop_manifest.csv','training_walks.csv','instance_coverage.csv',
                 'training_views.png','history.csv','training_cost.csv','selected_selector.json',
                 'test_scores.csv','test_per_instance.csv','test_gallery.png']:
        assert (ns['OUTPUT_DIR']/name).stat().st_size>0


def test_native_forward_backward_and_fused_adam_when_available():
    ns=namespace(); ns.update(TILE=256,SHIFT=64)
    if torch.cuda.is_available(): ns.update(DEVICE=torch.device('cuda:0'),FUSED_ADAM=True)
    model=ns['make_model']().train()
    image=torch.zeros(1,1,256,256,device=ns['DEVICE'])
    target=torch.zeros_like(image)
    optimizer=torch.optim.Adam(model.parameters(),lr=1e-3,
                               **({'fused':True} if ns['FUSED_ADAM'] else {}))
    output=model(image)
    assert len(output)==5 and all(p.shape==target.shape for p in output)
    loss=ns['UNet3PlusLoss']()(output,target)
    loss.backward();optimizer.step()
    assert torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_two_process_ddp_worker_with_uneven_validation(tmp_path):
    """Exercise the actual generated worker, collectives and unwrapped checkpoint."""
    import subprocess
    import sys
    import pandas as pd

    if not torch.distributed.is_available(): pytest.skip('PyTorch distributed unavailable')
    ns=namespace()
    image=np.full((64,64),150,np.uint8);image[8:12,8:45]=20
    Image.fromarray(image).save(tmp_path/'frame.png')
    mask=np.zeros_like(image);mask[8:12,8:45]=1
    np.save(tmp_path/'mask.npy',mask)
    records=[]
    for i in range(4):
        records.append(dict(split='train' if i<3 else 'tune',file='frame.png',drawing=str(i),
                            y=0,x=0,reason='grid',mask_path=str(tmp_path/'mask.npy'),foreground=100))
    pd.DataFrame(records).to_csv(tmp_path/'crop_manifest.csv',index=False)
    settings={k:v for k,v in ns.items() if k.isupper()
              and isinstance(v,(str,int,float,bool,list,dict,type(None)))
              and not k.endswith('_SOURCE')}
    settings.update(COMPILE_MODEL=False,FUSED_ADAM=False,USE_AMP=False)
    payload=dict(settings=settings,split=dict(train=['frame.png'],tune=['frame.png'],test=[]),
                 paths=dict(OUTPUT_DIR=str(tmp_path),IMAGE_DIR=str(tmp_path)),
                 config_source=ns['CONFIG_SOURCE'],model_source=ns['MODEL_SOURCE'],
                 training_source=ns['TRAINING_SOURCE'])
    payload_path=tmp_path/'payload.json';payload_path.write_text(json.dumps(payload))
    worker_path=tmp_path/'worker.py';worker_path.write_text(ns['DDP_WORKER_SOURCE'])
    args=['--standalone','--nnodes=1','--nproc-per-node=2',str(worker_path),str(payload_path)]
    command=[sys.executable,'-m','torch.distributed.run',*args]
    if os.name=='nt':
        bootstrap=("import torch.distributed as d; import torch.distributed.run as r; "
            "import torch.distributed.elastic.rendezvous.c10d_rendezvous_backend as b; "
            "import torch.distributed.elastic.rendezvous.api as a; original=d.TCPStore; "
            "store=lambda *args,**kwargs: original(*args,**dict(kwargs,use_libuv=False)); "
            "b.TCPStore=store; a.TCPStore=store; d.TCPStore=store; r.main()")
        command=[sys.executable,'-c',bootstrap,*args]
    result=subprocess.run(command,env={**os.environ,'CUDA_VISIBLE_DEVICES':'-1',
        'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','USE_LIBUV':'0','PYTHONIOENCODING':'utf-8'},
        capture_output=True,text=True,encoding='utf-8',timeout=90)
    assert result.returncode==0,result.stdout+'\n'+result.stderr
    history=pd.read_csv(tmp_path/'history.csv')
    assert history.tune_tiles.tolist()==[1]  # no duplicate padding of validation
    assert history.train_tiles.tolist()==[4]  # training sampler pads once across ranks
    cost=pd.read_csv(tmp_path/'training_cost.csv')
    assert cost.world_size.tolist()==[2] and cost.global_batch_size.tolist()==[2]
    checkpoint=torch.load(tmp_path/'dense_best.pth',map_location='cpu',weights_only=False)
    assert checkpoint['world_size']==2
    assert not any(k.startswith(('module.','_orig_mod.')) for k in checkpoint['model_state_dict'])
