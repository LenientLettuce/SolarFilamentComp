"""Tiny synthetic smoke checks; never runs the full experiment notebook.

Run: .venv/Scripts/python -m pytest tests/test_adaptive_tiling_notebook.py -q
"""
import ast
import json
import os
from pathlib import Path

os.environ.setdefault('MPLBACKEND', 'Agg')
import numpy as np
import pytest
import torch
from PIL import Image

NOTEBOOK = Path(__file__).with_name('Filament_Adaptive_Tiling_Comparison.ipynb')


def source(tag):
    nb = json.loads(NOTEBOOK.read_text(encoding='utf-8'))
    return next(''.join(c['source']) for c in nb['cells'] if tag in c.get('metadata', {}).get('tags', []))


def run(ns, tag, definitions_only=False):
    tree = ast.parse(source(tag))
    if definitions_only:
        tree.body = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
    exec(compile(tree, str(NOTEBOOK) + ':' + tag, 'exec'), ns)


def namespace():
    ns = {'__name__': '__smoke__'}
    run(ns, 'config')
    ns.update(TILE=32, SHIFT=8, MIN_RUN=2, MAX_HOPS=3, DEVICE=torch.device('cpu'),
              USE_AMP=False, COMPILE_MODEL=False, TTA=True, EPOCHS=1, BATCH_SIZE=2, BASE_CHANNELS=1,
              CAT_CHANNELS=1, LEVELS=5, BOOTSTRAPS=20,
              FIXED_POST=dict(threshold=.5, min_area=1, close_px=0),
              THRESHOLDS=[.5], MIN_AREAS=[1, 4], CLOSE_RADII=[0])
    torch.set_num_threads(1)
    for tag in ['data', 'tiling', 'tiling_plots', 'model', 'training_functions']:
        run(ns, tag, True)
    run(ns, 'components')
    for tag in ['postprocess', 'inference', 'metrics', 'evaluation_functions', 'analytics']:
        run(ns, tag, True)
    ns['display'] = lambda *a, **k: None
    return ns


def objects(*masks):
    result = []
    for mask in masks:
        y,x = np.nonzero(mask)
        result.append(dict(mask=mask.astype(np.uint8), box=(int(y.min()),int(x.min()),int(y.max()+1),int(x.max()+1)),area=int(mask.sum())))
    return result


def test_notebook_schema_and_no_repository_imports():
    import nbformat
    nb = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(nb)
    for cell in nb.cells:
        if cell.cell_type == 'code':
            # Existing user execution results may be present; preserve them when editing.
            tree = ast.parse(cell.source)
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom): assert not (node.module or '').startswith('pipeline')
    assert 'inference=adaptive' in source('evaluate')


def test_clipping_containment_and_hop_bounds():
    ns = namespace()
    mask = np.zeros((64,64),np.uint8); mask[8:20,24:48] = 1
    inst = objects(mask)
    coords, events = ns['adaptive_coords'](inst,mask)
    base = [c for c,h in coords.items() if h==0]
    assert set(base) == {(0,0),(0,32)}
    assert not ns['instance_coverage'](inst[0],base)[0]
    assert ns['instance_coverage'](inst[0],coords)[0]
    assert len(coords)<=2*len(base)
    # The search from x=0 visits x=8, then finishes at x=16. x=8 is not retained.
    assert (0,8) not in coords and (0,16) in coords
    assert all(0<=v<=3 for v in coords.values())
    assert all(0<=y<=32 and 0<=x<=32 for y,x in coords)
    assert any(e['direction']=='right' for e in events)
    # Diagonal crossing requests the corner view too.
    corner = np.zeros((64,64),np.uint8); corner[24:48,24:48] = 1
    wanted,_ = ns['annotation_requests'](objects(corner),(0,0),corner.shape)
    assert (8,8) in wanted
    corner_coords,_=ns['adaptive_coords'](objects(corner),corner)
    assert len(corner_coords)<=2*sum(hop==0 for hop in corner_coords.values())
    # A true image edge alone and a fully contained object never trigger shifts.
    edge = np.zeros((64,64),np.uint8); edge[0:10,0:10]=1
    c,e = ns['adaptive_coords'](objects(edge),edge)
    assert c == {(0,0):0} and e == []
    # Empty drawing, sub-threshold thin crossing and too-large instances.
    assert ns['adaptive_coords']([],np.zeros((64,64),np.uint8)) == ({},[])
    thin=np.zeros((64,64),np.uint8); thin[8,24:48]=1
    c,_=ns['adaptive_coords'](objects(thin),thin)
    assert set(c.values()) == {0}
    huge=np.ones((64,64),np.uint8)
    c,_=ns['adaptive_coords'](objects(huge),huge)
    assert not ns['instance_coverage'](objects(huge)[0],c)[0]
    ns['MAX_HOPS']=0
    c,_=ns['adaptive_coords'](inst,mask)
    assert set(c.values()) == {0}


def test_exact_instance_metrics_and_prediction_only_shifts():
    ns=namespace()
    a=np.zeros((64,64),bool); a[8:20,24:48]=True
    rle=ns['encode'](a)
    perfect=ns['score_drawing']([rle],[rle])
    assert perfect['tp']==1 and perfect['ious']==[1.]
    assert ns['quality'](1,0,0,1)==dict(pq=1,sq=1,rq=1)
    assert ns['quality'](0,1,1,0)==dict(pq=0,sq=0,rq=0)
    half=np.zeros_like(a); half[8:20,24:36]=1
    assert ns['score_drawing']([rle],[ns['encode'](half)])['tp']==0 # strict >.5
    prob=np.zeros((64,64),np.float32); prob[8:20,24:32]=.9
    wanted,events=ns['prediction_requests'](prob,[(0,0)],{(0,0)})
    assert (0,8) in wanted and events
    class IdentityModel(torch.nn.Module):
        def forward(self,x): return (x-.5)*20
    ns['TTA']=False
    image=(a*255).astype(np.uint8)
    candidate=np.zeros_like(a); candidate[9,25]=True
    p,cost,_=ns['infer'](IdentityModel(),image,True,candidate)
    assert cost['added_tiles']>0 and cost['tiles']==sum(cost['hop_counts'])
    assert len(cost['hop_counts'])<=4 and np.isfinite(p).all()
    assert p[12,40]>.9
    p,cost,_=ns['infer'](IdentityModel(),image,True,np.zeros_like(a))
    assert not p.any() and cost['tiles']==0


def test_native_model_backward():
    ns=namespace()
    model=ns['make_model']().train()
    image=torch.zeros(1,1,256,256); target=torch.zeros_like(image)
    output=model(image)
    assert len(output)==5 and all(x.shape==target.shape for x in output)
    loss=ns['UNet3PlusLoss']()(output,target); loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_native_2048_shift64_geometry():
    ns=namespace()
    ns.update(TILE=256,SHIFT=64,MIN_RUN=8)
    mask=np.zeros((2048,2048),np.uint8); mask[100:120,200:360]=1
    instances=objects(mask)
    coords,events=ns['adaptive_coords'](instances,mask)
    assert len(ns['grid_coords'](mask.shape))==64
    base=[c for c,hop in coords.items() if hop==0]
    assert base==[(0,0),(0,256)]
    assert not ns['instance_coverage'](instances[0],base)[0]
    assert ns['instance_coverage'](instances[0],coords)[0]
    assert events and all(y%64==0 and x%64==0 for y,x in coords)
    assert all(hop<=3 for hop in coords.values())


@pytest.mark.parametrize('compiled', [False, True])
def test_tiny_end_to_end_functions(tmp_path, compiled):
    ns=namespace()
    # Real AOTAutograd compilation covers forward/backward on CPU without a GPU toolchain.
    ns.update(COMPILE_MODEL=compiled, COMPILE_BACKEND='aot_eager', COMPILE_MODE='default')
    root=tmp_path/'dataset'; image_dir=root/'train'/'train_images'; image_dir.mkdir(parents=True)
    images=[]; annotations=[]
    for i in range(6):
        name=f'frame_{i}.png'
        frame=np.full((64,64),150,np.uint8); frame[8:20,24:48]=20
        Image.fromarray(frame).save(image_dir/name)
        for annotator in range(2 if i==5 else 1):
            ident=f'{i}_{annotator}'
            images.append(dict(id=ident,file_name=name,height=64,width=64))
            annotations.append(dict(id=ident,image_id=ident,segmentation=[[24,8,47,8,47,19,24,19]]))
    (root/'train'/'MAGFiLO_1.0_Annotations_kaggle2026_train.json').write_text(json.dumps(dict(images=images,annotations=annotations)))
    saved=tmp_path/'split.json'
    saved.write_text(json.dumps(dict(train=['frame_0.png','frame_1.png'],val=[f'frame_{i}.png' for i in range(2,6)])))
    ns.update(DATASET_ROOT=root,SPLIT_PATH=saved,OUTPUT_DIR=tmp_path/'run')
    ns['prepare_data']()
    manifest,coverage=ns['build_manifests'](); ns.update(manifest=manifest,containment=coverage)
    assert set(ns['split']['train']).isdisjoint(ns['split']['test'])
    for variant in ['grid','adaptive']:
        z=manifest.query('variant == @variant')
        assert not z.duplicated(['drawing','y','x']).any() and (z.foreground>0).all()
    grid=manifest.query('variant == "grid"'); adaptive=manifest.query('variant == "adaptive"')
    assert len(adaptive)>len(grid) and not (grid.hop>0).any()
    for drawing,g in adaptive.groupby('drawing'):
        assert len(g)<=2*len(grid[grid.drawing==drawing])
    assert not ((adaptive.x==8)&(adaptive.y==0)).any()
    # Execute only one tiny synthetic epoch per arm, never the full notebook.
    run(ns,'train')
    history,cost=ns['history'],ns['training_cost']
    assert set(cost.model)=={'grid','adaptive'}
    assert cost.compiled.tolist()==[compiled,compiled]
    for variant in ['grid','adaptive']:
        checkpoint=torch.load(ns['OUTPUT_DIR']/f'{variant}_best.pth',map_location='cpu',weights_only=False)
        assert not any(k.startswith('_orig_mod.') for k in checkpoint['model_state_dict'])
    assert cost.set_index('model').loc['adaptive','training_tiles_seen']>cost.set_index('model').loc['grid','training_tiles_seen']
    # Force image-only gate to cover the synthetic dark feature; actual selector separately tested below.
    gate=np.zeros((64,64),bool); gate[9,25]=True
    assert ns['select_component_mask'](np.zeros((64,64),np.uint8)).sum()==0
    ns['select_component_mask']=lambda image: gate.copy()
    paths,inference_cost=ns['cache_probabilities']()
    scores,per_drawing,matched,chosen=ns['evaluate_experiment'](paths)
    ns.update(paths=paths,scores=scores,per_drawing=per_drawing,matched_ious=matched,chosen=chosen,inference_cost=inference_cost)
    bootstrap=ns['paired_bootstrap'](per_drawing); ns['bootstrap']=bootstrap
    assert len(scores)==8 and len(bootstrap)==12
    assert np.isfinite(scores[['pq','sq','rq']].to_numpy()).all()
    assert scores[['pq','sq','rq']].ge(0).all().all() and scores[['pq','sq','rq']].le(1).all().all()
    assert set(per_drawing.file)==set(ns['split']['test'])
    assert not set(pd_name for pd_name in per_drawing.file) & set(ns['split']['tune'])
    assert set(per_drawing[per_drawing.file=='frame_5.png'].drawing)=={'5_0','5_1'}
    ns['plot_tiling'](); ns['final_analytics']()
    for name in ['test_scores.csv','paired_bootstrap.csv','test_diagnostics.png','tune_sensitivity.png','tiling_example.png','learning_curves.png',
                 'instance_containment.csv','grid_best.pth','adaptive_best.pth','gallery_best_delta.png']:
        assert (ns['OUTPUT_DIR']/name).stat().st_size>0
    import matplotlib.pyplot as plt
    plt.close('all')
