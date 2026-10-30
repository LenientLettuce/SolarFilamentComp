"""Leakage, pooled selection, and standalone notebook training/evaluation checks."""
import ast
import copy
import importlib.util
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys

import nbformat
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
NOTEBOOK=Path(__file__).with_name('Filament_Best_Drawing_Training.ipynb')
spec=importlib.util.spec_from_file_location('best_drawing_runtime_test',Path(__file__).with_name('best_drawing_experiment.py'))
runtime=importlib.util.module_from_spec(spec)
spec.loader.exec_module(runtime)


def dataset(root):
    images=root/'train/train_images'
    images.mkdir(parents=True)
    train=['train_a.png','train_b.png']
    val=['val_a.png','val_b.png','val_c.png','val_d.png']
    coco=dict(images=[],annotations=[],categories=[dict(id=1,name='filament')])
    for name in train+val:
        pixels=np.full((256,256),180,np.uint8)
        pixels[90:110,80:100]=20
        pixels[160:170,160:170]=30
        Image.fromarray(pixels).save(images/name)
        for d in range(3 if name in train else 2):
            did=f'{name}-{d}'
            coco['images'].append(dict(id=did,file_name=name,height=256,width=256))
            x=80 if d<2 else 79
            coco['annotations'].append(dict(id=did+'-body',image_id=did,category_id=1,iscrowd=0,
                segmentation=[[x,90,x+20,90,x+20,110,x,110]],area=400,bbox=[x,90,20,20]))
            if d==2:
                coco['annotations'].append(dict(id=did+'-small',image_id=did,category_id=1,iscrowd=0,
                    segmentation=[[160,160,170,160,170,170,160,170]],area=100,bbox=[160,160,10,10]))
    annotation=root/'train/MAGFiLO_1.0_Annotations_kaggle2026_train.json'
    annotation.write_text(json.dumps(coco),encoding='utf-8')
    return coco,dict(train=train,val=val,unit='file_name',seed=42)


def test_notebook_valid_snapshot_and_empty_outputs():
    book=nbformat.read(NOTEBOOK,as_version=4)
    nbformat.validate(book)
    for i,cell in enumerate(book.cells):
        if cell.cell_type=='code':
            compile(cell.source,f'<best-drawing-cell-{i}>','exec')
            assert cell.execution_count is None and not cell.outputs
    tree=ast.parse(book.cells[3].source)
    sources=ast.literal_eval(tree.body[0].value)
    for name,source in sources.items():
        assert source==(ROOT/'pipeline'/name).read_text(encoding='utf-8')
    assert ast.literal_eval(tree.body[1].value)==Path(__file__).with_name('best_drawing_experiment.py').read_text(encoding='utf-8')
    assert 'FILAMENT_ANNOTATION_PATH' in book.cells[4].source
    assert "Path('/kaggle/input')" in book.cells[4].source


def test_global_selection_matches_brute_force():
    candidates={'a':np.array([[2,0,0,2.],[3,1,0,2.4]]),
                'b':np.array([[0,50,50,0.]])}
    chosen,score=runtime.best_combination(candidates)
    brute=[]
    names=sorted(candidates)
    for indices in product(*(range(len(candidates[n])) for n in names)):
        total=sum((candidates[n][i] for n,i in zip(names,indices)),start=np.zeros(4))
        brute.append(runtime.pooled(total)['pq'])
    assert np.isclose(score['pq'],max(brute))
    assert chosen['a']==1  # Highest local PQ alone would have chosen candidate 0.


def test_training_selection_preserves_every_heldout_record(tmp_path):
    coco,split=dataset(tmp_path/'data')
    derived,selected,candidates,audit,_=runtime.select_training_drawings(coco,split['train'])
    assert all(did.endswith('-0') for did in selected.values())
    original_ids={str(d['id']) for d in coco['images'] if d['file_name'] in split['val']}
    assert [d for d in derived['images'] if str(d['id']) in original_ids]==[
        d for d in coco['images'] if str(d['id']) in original_ids]
    assert [a for a in derived['annotations'] if str(a['image_id']) in original_ids]==[
        a for a in coco['annotations'] if str(a['image_id']) in original_ids]
    altered=copy.deepcopy(coco)
    for a in altered['annotations']:
        if str(a['image_id']) in original_ids:
            a['segmentation']=[[1,1,250,1,250,250,1,250]]
    _,new_selected,*_=runtime.select_training_drawings(altered,split['train'])
    assert selected==new_selected
    assert int(candidates.selected.sum())==len(split['train'])
    assert audit.change_vs_mean_drawings.lt(0).all()  # The audit exposes lost rare annotations.


def test_standalone_notebook_real_training_and_full_frame_evaluation(tmp_path):
    _,split=dataset(tmp_path/'data')
    book=nbformat.read(NOTEBOOK,as_version=4)
    overrides=dict(DATA_ROOT_OVERRIDE=str(tmp_path/'data'),RUN_DIR_OVERRIDE=str(tmp_path/'run'),
                   DATA_FRACTION=1.,BASE_CHANNELS=2,CAT_CHANNELS=2,LEVELS=2,NUM_EPOCHS=1,
                   MAX_TRAINING_MINUTES=None,BATCH_SIZE=2,COMPILE_MODEL=False,COMPILE_LOSS=False,
                   FUSED_ADAM=False,USE_DDP=False,THRESHOLDS=[.5],MIN_AREAS=[0,250],
                   CLOSE_RADII=[0],FINE_SEARCH=False,BOOTSTRAPS=20,EXAMPLES=1,
                   RUN_PIPELINE_BASELINE=False)
    book.cells[1].source+='\n'+ '\n'.join(f'{key} = {value!r}' for key,value in overrides.items())
    book.cells[3].source+='\nREFERENCE_SPLIT = '+repr(split)
    notebook=tmp_path/'standalone.ipynb'
    nbformat.write(book,notebook)
    runner=tmp_path/'execute.py'
    runner.write_text('''import json,os,sys
from pathlib import Path
os.environ['MPLBACKEND']='Agg'
book=json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
namespace={'__name__':'__main__'}
for i,cell in enumerate(book['cells']):
    if cell['cell_type']=='code':
        print('Executing notebook cell',i,flush=True)
        exec(compile(''.join(cell['source']),f'<cell-{i}>','exec'),namespace)
assert Path(namespace['experiment'].__file__).resolve().is_relative_to(Path(namespace['RUN_DIR']).resolve())
assert Path(sys.modules['pipeline'].__file__).resolve().is_relative_to(Path(namespace['RUN_DIR']).resolve())
''',encoding='utf-8')
    env=os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES='',MPLBACKEND='Agg',PYTHONPATH='',PYTHONIOENCODING='utf-8')
    result=subprocess.run([sys.executable,str(runner),str(notebook)],cwd=tmp_path,env=env,
                          capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=180)
    assert result.returncode==0,result.stdout[-6000:]+'\n'+result.stderr[-4000:]
    root=tmp_path/'run'
    manifest=json.loads((root/'experiment_manifest.json').read_text())
    assert set(manifest['scope']['train'])==set(split['train'])
    assert set(manifest['scope']['tune']).isdisjoint(manifest['scope']['holdout'])
    assert set(manifest['scope']['tune']+manifest['scope']['holdout'])==set(split['val'])
    import pandas as pd
    history=pd.read_csv(root/'best_drawing/training_history.csv')
    assert history.train_optimizer_steps.sum()>=1 and np.isfinite(history.train_loss).all()
    evaluation=root/'best_drawing/evaluation'
    report=json.loads((evaluation/'evaluation_manifest.json').read_text())
    assert set(report['final_evaluation_on'])==set(manifest['scope']['holdout'])
    assert (root/'best_drawing/best_model.pth').exists()
    assert (evaluation/'holdout_tuned/holdout_size_diagnostics.png').exists()
    assert (root/'performance_comparison.csv').exists()
    for figure in [root/'small_filament_retention.png',evaluation/'holdout_tuned/holdout_size_diagnostics.png']:
        Image.open(figure).verify()
