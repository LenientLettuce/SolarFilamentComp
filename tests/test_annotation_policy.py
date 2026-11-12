"""Production policy integration checks; no model training or notebook execution."""
import ast
import copy
import json
from pathlib import Path
import sqlite3
import nbformat
import numpy as np
import pytest
from PIL import Image
from pycocotools import mask as mu
from pipeline import annotation_policy as policy
from pipeline import cache, train


def ann(mask, did, aid):
    rr=mu.encode(np.asfortranarray(mask.astype('uint8')))
    rr['counts']=rr['counts'].decode('ascii')
    return dict(id=aid,image_id=did,segmentation=rr,area=int(mask.sum()),category_id=1,
                bbox=mu.toBbox(rr).tolist(),iscrowd=0)


def sample(fragment_width=5,filename='train.jpeg',prefix=''):
    whole=np.zeros((64,64),bool);whole[10:20,5:45]=1
    left=np.zeros_like(whole);right=left.copy()
    left[10:20,5:5+fragment_width]=1;right[10:20,45-fragment_width:45]=1
    ds=[dict(id=prefix+'w',file_name=filename,width=64,height=64),
        dict(id=prefix+'f',file_name=filename,width=64,height=64)]
    aa=[ann(whole,prefix+'w',prefix+'whole'),ann(left,prefix+'f',prefix+'left'),ann(right,prefix+'f',prefix+'right')]
    return dict(images=ds,annotations=aa,categories=[dict(id=1,name='filament')]),whole,left|right


def union(coco,did):
    return mu.decode(mu.merge([policy.rle(a,64,64) for a in coco['annotations'] if a['image_id']==did])).astype(bool)


@pytest.mark.parametrize('width,expected',[(5,'fragments'),(10,'fragments'),(15,'single')])
def test_boundary_and_discarded_geometry(width,expected):
    coco,whole,fragments=sample(width)
    original=copy.deepcopy(coco)
    result,audit=policy.apply_policy(coco,['train.jpeg'])
    assert coco==original and audit[0]['decision']==expected
    for did in ['w','f']:
        assert np.array_equal(union(result,did),fragments if expected=='fragments' else whole)
        assert len([a for a in result['annotations'] if a['image_id']==did])==(2 if expected=='fragments' else 1)
    if expected=='fragments':
        assert 'whole' not in {a['id'] for a in result['annotations']}
        assert not union(result,'w')[12,25]


def fixture_files(tmp_path):
    coco,_,_=sample()
    val,_,_=sample(filename='val.jpeg',prefix='val-')
    coco['images']+=val['images'];coco['annotations']+=val['annotations']
    path=tmp_path/'original.json';path.write_text(json.dumps(coco))
    images=tmp_path/'images';images.mkdir()
    for name in ['train.jpeg','val.jpeg']:
        Image.fromarray(np.full((64,64),120,np.uint8)).save(images/name)
    return path,images,coco,val


def test_prepared_cache_training_only_scope_invalidation_and_reuse(tmp_path):
    original,images,coco,val=fixture_files(tmp_path)
    before=original.read_bytes()
    prepared,summary=policy.prepare_training_annotations(original,['train.jpeg'],tmp_path/'cache')
    derived=json.loads(prepared.read_text())
    assert all(a in derived['annotations'] for a in val['annotations'])
    assert original.read_bytes()==before
    repeat,again=policy.prepare_training_annotations(original,['train.jpeg'],tmp_path/'cache')
    assert repeat==prepared and again==summary
    other,_=policy.prepare_training_annotations(original,['val.jpeg'],tmp_path/'cache')
    assert other!=prepared
    original_cache=cache.default_cache_path(tmp_path/'cache',original,16)
    changed_cache=cache.default_cache_path(tmp_path/'cache',prepared,16)
    assert changed_cache!=original_cache
    cache.build_cache(prepared,images,changed_cache,tile_size=16)
    with sqlite3.connect(changed_cache) as db:
        for did in ['w','f','val-w','val-f']:
            restored=np.zeros((64,64),np.uint8)
            for y,x,h,w,blob in db.execute('SELECT y,x,height,width,mask_blob FROM samples WHERE source_image_id=?',(did,)):
                restored[y:y+h,x:x+w]=mu.decode({'size':[h,w],'counts':blob})
            assert np.array_equal(restored,union(derived,did))
        assert not union(derived,'w')[12,25] and union(derived,'val-w')[12,25]
    assert Path(summary['audit_path']).exists()
    prepared.write_text('{}')
    with pytest.raises(ValueError,match='changed'):
        policy.prepare_training_annotations(original,['train.jpeg'],tmp_path/'cache')


def test_original_opt_out_and_unknown_scope(tmp_path):
    original,_,_,_=fixture_files(tmp_path)
    path,meta=policy.prepare_training_annotations(original,['train.jpeg'],tmp_path/'cache','none')
    assert path==original and meta['version'] is None
    assert not (tmp_path/'cache').exists()
    with pytest.raises(ValueError,match='unknown'):
        policy.prepare_training_annotations(original,['missing.jpeg'],tmp_path/'cache')


def test_three_drawings_conflict_preserved():
    coco,_,_=sample(15)
    third,_,_=sample(5,prefix='third-')
    coco['images'].append(third['images'][1]);coco['annotations']+=third['annotations'][1:]
    result,audit=policy.apply_policy(coco,['train.jpeg'])
    assert result['annotations']==coco['annotations']
    assert audit[0]['decision']=='conflict_unchanged'


def test_rle_stays_compatible_with_comparison_algorithm():
    path=Path(__file__).with_name('Filament_Cache_Policy_2x_Comparison.ipynb')
    book=nbformat.read(path,as_version=4)
    source=next(c.source for c in book.cells if 'embedded_sources' in c.metadata.get('tags',[]))
    embedded=ast.literal_eval(ast.parse(source).body[0].value)['policy.py']
    original=ast.parse(embedded)
    production=ast.parse(Path(policy.__file__).read_text())
    for name in ['rle']:
        a=next(n for n in original.body if isinstance(n,ast.FunctionDef) and n.name==name)
        b=next(n for n in production.body if isinstance(n,ast.FunctionDef) and n.name==name)
        assert ast.dump(a)==ast.dump(b)


def one_to_one_sample():
    small = np.zeros((64,64), bool); small[25:30, 5:30] = True
    large = np.zeros_like(small); large[5:55, 5:55] = True
    third = np.zeros_like(small); third[24:31, 5:30] = True
    coco = dict(images=[dict(id=d, file_name='train.jpeg', width=64, height=64)
                        for d in ['small', 'large']],
                annotations=[ann(small,'small','s'), ann(large,'large','l')])
    return coco, small, large, third


def test_one_to_one_low_agreement_replaces_larger_and_preserves_source():
    coco, small, large, _ = one_to_one_sample()
    original = copy.deepcopy(coco)
    assert policy.foreground_agreement_3px(*[policy.rle(a,64,64) for a in coco['annotations']]) < .5
    result, audit = policy.apply_policy(coco, ['train.jpeg'])
    assert coco == original
    assert audit[0]['decision'] == 'one_to_one_smaller'
    assert audit[0]['changed_drawings'] == 1
    assert len(result['annotations']) == 2
    assert np.array_equal(union(result,'small'), small)
    assert np.array_equal(union(result,'large'), small)
    assert 'l' not in {a['id'] for a in result['annotations']}
    untouched, audit = policy.apply_policy(coco, ['other.jpeg'])
    assert untouched['annotations'] == original['annotations'] and not audit


@pytest.mark.parametrize('score,changed',[(.499999,True),(.5,False),(.500001,False)])
def test_one_to_one_strict_threshold(score, changed, monkeypatch):
    coco, small, large, _ = one_to_one_sample()
    monkeypatch.setattr(policy,'foreground_agreement_3px',lambda *args:score)
    result, _ = policy.apply_policy(coco,['train.jpeg'])
    assert np.array_equal(union(result,'large'), small if changed else large)


def test_one_to_one_three_drawings_keeps_good_third_drawing():
    coco, small, _, third = one_to_one_sample()
    coco['images'].append(dict(id='third',file_name='train.jpeg',width=64,height=64))
    coco['annotations'].append(ann(third,'third','t'))
    result, audit = policy.apply_policy(coco,['train.jpeg'])
    assert len(audit) == 1 and audit[0]['changed_drawings'] == 1
    assert np.array_equal(union(result,'large'), small)
    assert np.array_equal(union(result,'third'), third)


def test_one_to_one_excludes_unmatched_and_even_tiny_splits():
    coco, _, _, _ = one_to_one_sample()
    # One shared pixel is sufficient to reject this component as a 1:1 match,
    # even though it does not qualify for the legacy split/merge rule.
    fragment = np.zeros((64,64),bool); fragment[50,50] = True
    coco['annotations'].append(ann(fragment,'small','fragment'))
    result, audit = policy.apply_policy(coco,['train.jpeg'])
    assert result['annotations'] == coco['annotations'] and not audit
    coco['annotations'] = coco['annotations'][:2]
    disjoint = np.zeros((64,64),bool); disjoint[0:3,0:3] = True
    coco['annotations'][0] = ann(disjoint,'small','s')
    result, audit = policy.apply_policy(coco,['train.jpeg'])
    assert result['annotations'] == coco['annotations'] and not audit


def test_foreground_metric_euclidean_tolerance():
    a = np.zeros((64,64),bool); a[10:20,10:20] = True
    b = np.zeros_like(a); b[10:20,13:23] = True
    encode = lambda x: mu.encode(np.asfortranarray(x.astype('uint8')))
    assert policy.foreground_agreement_3px(encode(a),encode(b)) == 1
    b = np.zeros_like(a); b[10:20,14:24] = True
    assert policy.foreground_agreement_3px(encode(a),encode(b)) == pytest.approx(.9)


def test_one_to_one_equal_area_and_three_drawing_replacement_chain(monkeypatch):
    coco, small, _, third = one_to_one_sample()
    monkeypatch.setattr(policy,'foreground_agreement_3px',lambda *args:.1)
    coco['annotations'][1] = ann(small,'large','l')
    result, audit = policy.apply_policy(coco,['train.jpeg'])
    assert result['annotations'] == coco['annotations'] and not audit
    coco, small, _, third = one_to_one_sample()
    coco['images'].append(dict(id='third',file_name='train.jpeg',width=64,height=64))
    coco['annotations'].append(ann(third,'third','t'))
    result, audit = policy.apply_policy(coco,['train.jpeg'])
    assert audit[0]['changed_drawings'] == 2
    assert all(np.array_equal(union(result,d),small) for d in ['small','large','third'])


def test_train_prepares_policy_before_model_without_training(tmp_path,monkeypatch):
    original,images,coco,_=fixture_files(tmp_path)
    split=tmp_path/'split.json';split.write_text(json.dumps(dict(train=['train.jpeg'],val=['val.jpeg'])))
    args=train.parse_args(['--out-dir',str(tmp_path/'run'),'--cache-dir',str(tmp_path/'cache'),
                           '--split-path',str(split),'--batch-size','1'])
    monkeypatch.setattr(train,'ANNOTATION_PATH',original)
    monkeypatch.setattr(train,'TRAIN_IMAGES',images)
    monkeypatch.setattr(train,'TILE_SIZE',16)
    monkeypatch.setattr(train,'load_coco',lambda: copy.deepcopy(coco))
    class StopBeforeModel(Exception):pass
    def stop(*args,**kwargs):raise StopBeforeModel
    monkeypatch.setattr(train,'build_model',stop)
    import torch
    with pytest.raises(StopBeforeModel):
        train.train_run(args,torch.device('cpu'))
    saved=json.loads((tmp_path/'run'/'annotation_policy.json').read_text())
    assert saved['policy']=='ratio2' and saved['changed_pixel_events']>0
    prepared=Path(saved['annotation_path'])
    assert cache.default_cache_path(tmp_path/'cache',prepared,16,dense_image_ids=['w','f']).exists()


def test_notebook_wires_policy_packaging_run_names_and_checkpoint_guard():
    path=Path(__file__).resolve().parents[1]/'Pipeline.ipynb'
    book=nbformat.read(path,as_version=4);nbformat.validate(book)
    for cell in book.cells:
        if cell.cell_type=='code':ast.parse(cell.source)
    setup=book.cells[1].source;training=book.cells[5].source
    assert 'ANNOTATION_POLICY = "ratio2"' in setup
    assert '"--annotation-policy", ANNOTATION_POLICY' in training
    assert 'checkpoint_meta.get("annotation_policy", "none")' in training
    assert 'training_files_sha256' in training and 'original_annotation_sha256' in training
    # Both ZIP discovery and unpacked directory discovery require the new module.
    tree=ast.parse(setup)
    relevant=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ['pipeline_sources','discover_pipeline_code']]
    assert len(relevant)==2
    assert all('REQUIRED_PACKAGE_FILES' in ast.unparse(n) for n in relevant)
    required = next(n for n in tree.body if isinstance(n, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == 'REQUIRED_PACKAGE_FILES' for t in n.targets))
    assert {'annotation_policy.py', 'bce_targets.py'} <= set(ast.literal_eval(required.value))
    assert 'ANNOTATION_POLICY_VERSION if ANNOTATION_POLICY' in setup
    assert train.parse_args([]).annotation_policy=='ratio2'
    assert train.parse_args([]).out_dir!=train.parse_args(['--annotation-policy','none']).out_dir


def test_cache_cli_applies_training_scope_without_training(tmp_path,monkeypatch):
    import build_cache as cli
    original,images,coco,_=fixture_files(tmp_path)
    root=tmp_path/'dataset';train_dir=root/'train';train_dir.mkdir(parents=True)
    target=train_dir/'MAGFiLO_1.0_Annotations_kaggle2026_train.json'
    target.write_bytes(original.read_bytes())
    split=tmp_path/'split.json';split.write_text(json.dumps(dict(train=['train.jpeg'],val=['val.jpeg'])))
    import sys
    monkeypatch.setattr(sys,'argv',['build_cache.py','--dataset-root',str(root),
        '--cache-dir',str(tmp_path/'cache'),'--split-path',str(split)])
    captured=[]
    def fake_build(annotation_path,*args,**kwargs):
        derived=json.loads(Path(annotation_path).read_text())
        assert not union(derived,'w')[12,25] and union(derived,'val-w')[12,25]
        captured.append(annotation_path)
        return {}
    monkeypatch.setattr(cli,'build_cache',fake_build)
    cli.main()
    assert len(captured)==1 and Path(captured[0])!=target
