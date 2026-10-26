"""Dense crop parity, policy ordering, cache integrity, and notebook isolation."""
import ast
import copy
import json
import sqlite3
import zlib
from pathlib import Path

import nbformat
import numpy as np
from PIL import Image
from pycocotools import mask as mu

from pipeline import cache
from pipeline.annotation_policy import apply_policy, prepare_training_annotations
from pipeline.crops import CROP_POLICY, DenseCropPlanner

ROOT = Path(__file__).resolve().parents[1]
BOOK = ROOT/'tests/Filament_Loss_Functions.ipynb'


def instance(mask):
    ys, xs = np.nonzero(mask)
    return dict(mask=mask, area=int(mask.sum()),
                box=(int(ys.min()),int(xs.min()),int(ys.max()+1),int(xs.max()+1)))


def notebook_namespace():
    book = nbformat.read(BOOK, as_version=4)
    source = next(c.source for c in book.cells if 'def training_coords(' in c.source)
    functions = ast.Module(body=[n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef)],
                           type_ignores=[])
    namespace = dict(np=np,TILE=256,SHIFT=128,MAX_VIEWS=3,SMALL_EXTRA_VIEWS=2)
    exec(compile(functions,str(BOOK),'exec'),namespace)
    return namespace


def test_walk_and_small_containment_match_notebook():
    ns = notebook_namespace()
    planner = DenseCropPlanner()
    masks = []
    for box in [(200,20,220,850),(20,200,850,220),(240,240,280,280),
                (0,900,40,1024),(900,0,1024,40),(220,80,390,250)]:
        mask = np.zeros((1024,1024),np.uint8)
        y,x,b,r = box; mask[y:b,x:r] = 1; masks.append(mask)
    yy,xx=np.indices((1024,1024))
    masks.append(((abs(yy-xx)<4)&(yy>50)&(yy<950)).astype(np.uint8))
    objects = [instance(m) for m in masks]
    union = np.maximum.reduce(masks)
    coords, trace = planner.training_coords(objects,union)
    expected, expected_trace = ns['training_coords'](objects,union)
    assert coords == expected and trace == expected_trace
    assert len(planner.dense_walk(objects[0])) == 3
    assert planner.dense_walk(objects[0])[1][1]-planner.dense_walk(objects[0])[0][1] == 128
    assert all(c in coords for c in planner.grid_coords(union.shape)
               if union[c[0]:c[0]+256,c[1]:c[1]+256].any())
    for obj in objects:
        t,l,b,r=obj['box']
        if max(b-t,r-l)<=256:
            assert planner.instance_coverage(obj,coords)[0]
    assert all(0<=y<=768 and 0<=x<=768 for y,x in coords)


def annotation(mask, did, aid):
    rr = mu.encode(np.asfortranarray(mask))
    rr['counts'] = rr['counts'].decode('ascii')
    return dict(id=aid,image_id=did,segmentation=rr,area=int(mask.sum()),
                bbox=mu.toBbox(rr).tolist(),category_id=1,iscrowd=0)


def test_dense_cache_policy_order_scope_payloads_and_resume(tmp_path):
    whole=np.zeros((512,512),np.uint8); whole[240:270,40:480]=1
    left=np.zeros_like(whole); left[240:270,40:100]=1
    right=np.zeros_like(whole); right[240:270,420:480]=1
    images=tmp_path/'images'; images.mkdir()
    pixels=(np.indices(whole.shape).sum(0)%256).astype(np.uint8)
    for name in ['train.png','val.png']: Image.fromarray(pixels).save(images/name)
    coco=dict(images=[dict(id=i,file_name=f,width=512,height=512)
                      for i,f in [('w','train.png'),('f','train.png'),('v','val.png')]],
              annotations=[annotation(whole,'w','whole'),annotation(left,'f','left'),
                           annotation(right,'f','right'),annotation(whole,'v','val')])
    source=tmp_path/'original.json'; source.write_text(json.dumps(coco))
    prepared,_=prepare_training_annotations(source,['train.png'],tmp_path/'cache')
    ids=['w','f']
    path=cache.default_cache_path(tmp_path/'cache',prepared,dense_image_ids=ids)
    assert path!=cache.default_cache_path(tmp_path/'cache',prepared)
    assert path!=cache.default_cache_path(tmp_path/'cache',prepared,dense_image_ids=['w'])
    assert path==cache.default_cache_path(tmp_path/'cache',prepared,dense_image_ids=['f','w','w'])
    result=cache.build_cache(prepared,images,path,dense_image_ids=ids)
    assert result['built_sources']==3
    with sqlite3.connect(path) as db:
        for did in ids+['v']:
            rows=db.execute('SELECT y,x,image_blob,mask_blob FROM samples WHERE source_image_id=?',(did,)).fetchall()
            target=whole if did=='v' else left|right
            if did=='v': assert {(y,x) for y,x,*_ in rows}=={(0,0),(0,256),(256,0),(256,256)}
            else: assert len(rows)>4
            for y,x,ib,mb in rows:
                assert np.array_equal(np.frombuffer(zlib.decompress(ib),np.uint8).reshape(256,256),pixels[y:y+256,x:x+256])
                assert np.array_equal(np.frombuffer(zlib.decompress(mb),np.uint8).reshape(256,256),target[y:y+256,x:x+256])
    repeat=cache.build_cache(prepared,images,path,dense_image_ids=ids)
    assert repeat['skipped_sources']==3 and repeat['built_samples']==0
    # Missing payload must rebuild the entire drawing even with variable counts.
    with sqlite3.connect(path) as db:
        db.execute("DELETE FROM samples WHERE sample_id=(SELECT sample_id FROM samples WHERE source_image_id='w' LIMIT 1)")
    repair=cache.build_cache(prepared,images,path,dense_image_ids=ids)
    assert repair['built_sources']==1 and repair['skipped_sources']==2


def test_renamed_notebook_policy_and_worker_config():
    book=nbformat.read(BOOK,as_version=4); nbformat.validate(book)
    for cell in book.cells:
        if cell.cell_type=='code': ast.parse(cell.source)
    config=next(c.source for c in book.cells if 'SHIFT = 128' in c.source and 'CONFIG_SOURCE =' not in c.source)
    assert 'MAX_VIEWS = 3' in config
    worker=next(c.source for c in book.cells if 'CONFIG_SOURCE =' in c.source)
    embedded_config=ast.literal_eval(ast.parse(worker).body[0].value)
    assert embedded_config==config
    policy_cell=next(c.source for c in book.cells if 'def apply_policy(' in c.source)
    tree=ast.parse(policy_cell)
    embedded=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='apply_policy')
    import inspect
    assert ast.dump(embedded)==ast.dump(ast.parse(inspect.getsource(apply_policy)).body[0])
    namespace=dict(np=np,json=json,hashlib=__import__('hashlib'),defaultdict=__import__('collections').defaultdict)
    policy_nodes=[n for n in tree.body if isinstance(n,(ast.Import,ast.ImportFrom))
                  or isinstance(n,ast.FunctionDef) and n.name in ('rle','apply_policy')]
    exec(compile(ast.Module(body=policy_nodes,type_ignores=[]),'<policy>','exec'),namespace)
    namespace['VERSION']='ratio2-canonical-v1'
    from test_annotation_policy import sample
    train,_,_=sample(); val,_,_=sample(filename='val.jpeg',prefix='v-')
    train['images']+=val['images']; train['annotations']+=val['annotations']
    result,_=namespace['apply_policy'](copy.deepcopy(train),['train.jpeg'])
    assert result==apply_policy(train,['train.jpeg'])[0]
    assert all(a in result['annotations'] for a in val['annotations'])
    prepare=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='prepare_data')
    assert 'coco, policy_audit = apply_policy(coco, split[\'train\'])' in ast.get_source_segment(policy_cell,prepare)
    assert not BOOK.with_name('Filament_Dense_Stride64.ipynb').exists()
    pipeline=nbformat.read(ROOT/'Pipeline.ipynb',as_version=4)
    nbformat.validate(pipeline)
    for cell in pipeline.cells:
        if cell.cell_type=='code': ast.parse(cell.source)
    assert any('checkpoint_meta.get("training_crops") != CROP_POLICY' in c.source for c in pipeline.cells)
