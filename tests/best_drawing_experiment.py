"""Runtime bundled into Filament_Best_Drawing_Training.ipynb.

Uses the production pipeline trainer in isolated subprocesses. Only training
drawings are selected; original tuning/holdout annotations remain byte-equivalent.
"""
from __future__ import annotations
from collections import defaultdict
from itertools import combinations
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd


VERSION='best-existing-drawing-pooled-pq-v1'


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def write_json(path,value):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2),encoding='utf-8')


def inventory(coco):
    drawings,anns=defaultdict(list),defaultdict(list)
    for d in coco['images']:
        drawings[d['file_name']].append(d)
    for a in coco['annotations']:
        anns[str(a['image_id'])].append(a)
    for name in drawings:
        drawings[name].sort(key=lambda d:str(d['id']))
    return drawings,anns


def truth(coco,files):
    from pipeline.annotation_policy import rle
    drawings,anns=inventory(coco)
    return {name:[[rle(a,d['height'],d['width']) for a in anns[str(d['id'])]]
                  for d in drawings[name]] for name in files}


def pooled(values):
    tp,fp,fn,ious=map(float,values)
    denominator=tp+.5*fp+.5*fn
    return dict(pq=ious/denominator if denominator else 1.,tp=tp,fp=fp,fn=fn,
                sum_iou=ious,sq=ious/tp if tp else 0.,rq=tp/denominator if denominator else 1.)


def best_combination(candidates):
    """One drawing per file maximizing GLOBAL pooled PQ against all drawings.

    Dinkelbach optimization; ties use sorted drawing ID / candidate order.
    Candidate columns are TP, FP, FN, sum matched IoU.
    """
    q=0.
    for _ in range(100):
        selected={}
        totals=np.zeros(4)
        for name,values in sorted(candidates.items()):
            values=np.asarray(values,dtype=float)
            denominators=values[:,0]+.5*values[:,1]+.5*values[:,2]
            index=int(np.argmax(values[:,3]-q*denominators))
            selected[name]=index
            totals+=values[index]
        new_q=pooled(totals)['pq']
        if abs(new_q-q)<1e-13:
            return selected,pooled(totals)
        q=new_q
    raise RuntimeError('Drawing selection did not converge')


def select_training_drawings(coco,train_files):
    from pipeline.evaluate import score_drawing
    from pipeline.annotation_policy import rle
    from pycocotools import mask as mu
    train_files=sorted(set(train_files))
    drawings,anns=inventory(coco)
    candidates,rows,small_stats={ },[],[]
    for index,name in enumerate(train_files):
        ds=drawings[name]
        rr=[[rle(a,d['height'],d['width']) for a in anns[str(d['id'])]] for d in ds]
        pair_cache={}
        for a,b in combinations(range(len(ds)),2):
            result=score_drawing(rr[b],rr[a])
            pair_cache[a,b]=np.array([result['tp'],result['fp'],result['fn'],sum(result['ious'])],float)
        values=[]
        sizes=[]
        for a,d in enumerate(ds):
            total=np.array([len(rr[a]),0,0,len(rr[a])],float)
            for b in range(len(ds)):
                if a==b:
                    continue
                v=pair_cache[min(a,b),max(a,b)].copy()
                if a>b:
                    v[[1,2]]=v[[2,1]]
                total+=v
            values.append(total)
            areas=np.asarray(mu.area(rr[a]),dtype=float) if rr[a] else np.zeros(0)
            sizes.append(int(((areas>=100)&(areas<=499)).sum()))
            rows.append(dict(file_name=name,drawing_id=str(d['id']),candidate_index=a,
                             n_drawings=len(ds),small_100_499=int(sizes[-1]),
                             **pooled(total)))
        candidates[name]=np.asarray(values)
        small_stats.append(dict(file_name=name,original_drawings=len(ds),
                                original_small_appearances=sum(sizes),
                                mean_small_per_drawing=float(np.mean(sizes)),
                                min_small_per_drawing=min(sizes),max_small_per_drawing=max(sizes)))
        if (index+1)%100==0:
            print(f'Training-only drawing selection: {index+1}/{len(train_files)} files',flush=True)
    chosen,reference=best_combination(candidates)
    selected_ids={name:str(drawings[name][chosen[name]]['id']) for name in train_files}
    candidates_table=pd.DataFrame(rows)
    candidates_table['selected']=[str(r.drawing_id)==selected_ids[r.file_name]
                                  for r in candidates_table.itertuples()]
    audit=pd.DataFrame(small_stats).merge(
        candidates_table[candidates_table.selected][['file_name','drawing_id','small_100_499']],on='file_name')
    audit['change_vs_mean_drawings']=audit.small_100_499-audit.mean_small_per_drawing
    # Only discard nonselected training drawings. All other records remain original.
    image_file={str(d['id']):d['file_name'] for d in coco['images']}
    kept={str(d['id']) for d in coco['images']
          if d['file_name'] not in selected_ids or str(d['id'])==selected_ids[d['file_name']]}
    derived=copy.deepcopy(coco)
    derived['images']=[d for d in derived['images'] if str(d['id']) in kept]
    derived['annotations']=[a for a in derived['annotations'] if str(a['image_id']) in kept]
    outside=lambda data:([d for d in data['images'] if d['file_name'] not in selected_ids],
                         [a for a in data['annotations'] if image_file[str(a['image_id'])] not in selected_ids])
    assert outside(derived)==outside(coco)
    derived_drawings,_=inventory(derived)
    assert all(len(derived_drawings[name])==1 for name in train_files)
    return derived,selected_ids,candidates_table,audit,reference


def prepare_experiment(config):
    config=copy.deepcopy(config)
    root=Path(config['run_dir'])
    root.mkdir(parents=True,exist_ok=True)
    original_path=Path(config['annotation_path'])
    original_bytes=original_path.read_bytes()
    original=json.loads(original_bytes)
    split=config['original_split']
    assert set(split['train']).isdisjoint(split['val'])
    known=set(inventory(original)[0])
    assert set(split['train']+split['val'])<=known
    from pipeline.data import fraction_subset
    training=fraction_subset(split['train'],config['data_fraction'],config['seed'])
    validation=fraction_subset(split['val'],config['data_fraction'],config['seed'])
    if not training or len(validation)<2:
        raise ValueError('Need training files and at least two held-out files; increase DATA_FRACTION.')
    ordered=np.random.default_rng(config['seed']+1).permutation(sorted(validation)).tolist()
    count=max(1,min(len(ordered)-1,int(round(len(ordered)*config['tune_fraction']))))
    tune,holdout=sorted(ordered[:count]),sorted(ordered[count:])
    assert set(training).isdisjoint(tune+holdout) and set(tune).isdisjoint(holdout)
    scope=dict(train=training,tune=tune,holdout=holdout)
    signature=digest(dict(version=VERSION,config=config,original_sha256=hashlib.sha256(original_bytes).hexdigest(),scope=scope))
    manifest_path=root/'experiment_manifest.json'
    if manifest_path.exists():
        previous=json.loads(manifest_path.read_text())
        if previous['signature']!=signature:
            raise ValueError('Run configuration or data changed. Choose a fresh RUN_DIR_OVERRIDE.')
        if hashlib.sha256(Path(previous['derived_annotation_path']).read_bytes()).hexdigest()!=previous['derived_sha256']:
            raise ValueError('Derived training annotation artifact changed; use a fresh run directory.')
        return previous
    derived,selected,candidates,audit,reference=select_training_drawings(original,training)
    data_dir=root/'data'
    derived_path=data_dir/'best_drawing_annotations.json'
    write_json(derived_path,derived)
    write_json(data_dir/'selected_training_drawings.json',selected)
    candidates.to_csv(data_dir/'drawing_candidates.csv',index=False)
    audit.to_csv(data_dir/'small_filament_retention.csv',index=False)
    write_json(data_dir/'experiment_split.json',scope)
    trainer_split=dict(train=training,val=tune,unit='file_name',seed=config['seed'],note='Validation here is TUNING only; holdout excluded from training/checkpoint selection.')
    write_json(data_dir/'trainer_split.json',trainer_split)
    manifest=dict(version=VERSION,signature=signature,config=config,scope=scope,
                  original_annotation_path=str(original_path),original_sha256=hashlib.sha256(original_bytes).hexdigest(),
                  derived_annotation_path=str(derived_path),derived_sha256=hashlib.sha256(derived_path.read_bytes()).hexdigest(),
                  trainer_split_path=str(data_dir/'trainer_split.json'),selection_reference=reference,
                  selected_training_files=len(selected),small_original_mean_drawings=float(audit.mean_small_per_drawing.sum()),
                  small_selected_drawings=int(audit.small_100_499.sum()),
                  selection='Global pooled strict PQ, including self comparisons, using ORIGINAL TRAINING drawings only. No ratio2 replacements, fragment unions or validation labels in selection.')
    write_json(manifest_path,manifest)
    return manifest


def training_arguments(manifest,variant):
    c=manifest['config']
    folder=Path(c['run_dir'])/variant
    args=['--out-dir',str(folder),'--cache-dir',str(Path(c['cache_dir'])/variant),
          '--split-path',manifest['trainer_split_path'],'--epochs',str(c['epochs']),
          '--batch-size',str(c['batch_size']),'--model','unet3plus',
          '--base-ch',str(c['base_channels']),'--cat-ch',str(c['cat_channels']),
          '--levels',str(c['levels']),'--fusion-order','project_first','--batch-norm-backend','native',
          '--deep-supervision','--loss',c['loss'],'--lr',str(c['learning_rate']),
          '--lr-schedule',c['lr_schedule'],'--clr-min-lr',str(c['clr_min_lr']),
          '--clr-max-lr',str(c['clr_max_lr']),'--clr-half-cycle-epochs',str(c['clr_half_cycle_epochs']),
          '--neg-ratio',str(c['neg_ratio']),'--annotation-policy','none' if variant=='best_drawing' else 'ratio2',
          '--compile' if c['compile_model'] else '--no-compile','--compile-mode',c['compile_mode'],
          '--compile-loss' if c['compile_loss'] else '--no-compile-loss',
          '--fused-adam' if c['fused_adam'] else '--no-fused-adam',
          '--ddp' if c['ddp'] else '--no-ddp','--num-workers',str(c['num_workers']),
          '--seed',str(c['seed']),'--deadline-check-steps','16','--data-fraction','1']
    if c['max_training_minutes'] is not None:
        args+=['--max-training-minutes',str(c['max_training_minutes'])]
    for key,flag in [('max_batches','--max-batches'),('max_train_tiles','--max-train-tiles'),('max_val_tiles','--max-val-tiles')]:
        if c.get(key) is not None:
            args += [flag,str(c[key])]
    return args


def run_training(manifest,variant='best_drawing'):
    if variant not in ('best_drawing','pipeline_baseline'):
        raise ValueError(variant)
    import torch
    c=manifest['config']
    folder=Path(c['run_dir'])/variant
    folder.mkdir(exist_ok=True)
    complete=folder/'training_complete.json'
    checkpoint=folder/'best_model.pth'
    if complete.exists():
        state=json.loads(complete.read_text())
        if state['signature']!=manifest['signature'] or not checkpoint.exists():
            raise ValueError('Training artifact/configuration mismatch; use a new run directory.')
        return checkpoint
    if checkpoint.exists() or (folder/'last_model.pth').exists():
        raise RuntimeError('Incomplete training run exists. Pipeline trainer does not resume optimizer state; choose a fresh run directory.')
    env=os.environ.copy()
    annotation=manifest['derived_annotation_path'] if variant=='best_drawing' else manifest['original_annotation_path']
    env.update(FILAMENT_DATA_ROOT=c['data_root'],FILAMENT_ANNOTATION_PATH=annotation,
               FILAMENT_OUTPUT_ROOT=c['run_dir'],FILAMENT_CACHE_DIR=str(Path(c['cache_dir'])/variant),
               FILAMENT_SPLIT_PATH=manifest['trainer_split_path'],PYTHONUNBUFFERED='1',PYTHONIOENCODING='utf-8')
    env['PYTHONPATH']=c['runtime_dir']+os.pathsep+env.get('PYTHONPATH','')
    command=[sys.executable,str(Path(__file__).resolve()),'train-worker',str(Path(c['run_dir'])/'experiment_manifest.json'),variant]
    with (folder/'training.log').open('w',encoding='utf-8') as log:
        process=subprocess.Popen(command,cwd=c['runtime_dir'],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                 text=True,encoding='utf-8',errors='replace')
        try:
            for line in process.stdout:
                log.write(line);log.flush();print(line,end='',flush=True)
            code=process.wait()
            if code:
                raise RuntimeError(f'Training exited {code}; inspect {folder / "training.log"}')
        except BaseException:
            process.terminate()
            process.wait(timeout=30)
            raise
    saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
    assert set(saved['split']['train'])==set(manifest['scope']['train'])
    assert set(saved['split']['val'])==set(manifest['scope']['tune'])
    assert not set(saved['split']['val'])&set(manifest['scope']['holdout'])
    assert saved['base_ch']==c['base_channels'] and saved['levels']==c['levels']
    for path in [checkpoint,folder/'last_model.pth']:
        ck=torch.load(path,map_location='cpu',weights_only=False)
        ck['best_drawing_experiment']=dict(version=VERSION,variant=variant,manifest_signature=manifest['signature'],
                                           original_annotation_sha256=manifest['original_sha256'],
                                           training_labels='selected original drawing' if variant=='best_drawing' else 'pipeline ratio2 policy',
                                           holdout_files=manifest['scope']['holdout'])
        torch.save(ck,path)
    write_json(complete,dict(signature=manifest['signature'],checkpoint=str(checkpoint),epoch=saved['epoch']))
    return checkpoint


def probability_maps(manifest,variant):
    import torch
    from pipeline.models import load_checkpoint
    from pipeline.predict import predict_probability
    from pipeline.data import load_gray
    c=manifest['config']
    root=Path(c['run_dir'])/variant/'evaluation'
    (root/'probabilities').mkdir(parents=True,exist_ok=True)
    checkpoint=Path(c['run_dir'])/variant/'best_model.pth'
    checkpoint_sha=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    inference=dict(checkpoint_sha256=checkpoint_sha,manifest=manifest['signature'],tta=c['tta'],
                   seed_budget=c['seed_budget'],mode='seeded',stride=256,batch_size=c['inference_batch_size'])
    metadata=root/'inference.json'
    if metadata.exists() and json.loads(metadata.read_text())!=inference:
        raise ValueError('Inference cache settings/checkpoint differ. Choose a new run directory.')
    write_json(metadata,inference)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    model,_=load_checkpoint(checkpoint,device)
    names=manifest['scope']['tune']+manifest['scope']['holdout']
    for i,name in enumerate(names):
        path=root/'probabilities'/f'{name}.npy'
        image=load_gray(Path(c['data_root'])/'train/train_images'/name)
        if path.exists():
            cached=np.load(path,mmap_mode='r')
            assert cached.shape==image.shape and np.isfinite(cached).all()
        else:
            probability=predict_probability(model,image,device,batch_size=c['inference_batch_size'],tta=c['tta'],
                                            inference_mode='seeded',seed_budget=c['seed_budget'],component_selection={'enabled':False})
            temporary=path.with_suffix('.tmp.npy')
            np.save(temporary,probability)
            temporary.replace(path)
        print(f'{variant} full-frame inference {i+1}/{len(names)}: {name}',flush=True)
    del model
    if device=='cuda':
        torch.cuda.empty_cache()
    return root


def score_files(prob_root,gt,post):
    from pipeline.predict import probability_to_labels
    from pycocotools import mask as mask_utils
    pixels={name:[[np.flatnonzero(mask_utils.decode(rle).ravel()) for rle in drawing]
                  for drawing in drawings] for name,drawings in gt.items()}
    per_drawing,per_gt,per_prediction=[],[],[]
    for name,drawings in pixels.items():
        probability=np.load(Path(prob_root)/'probabilities'/f'{name}.npy',mmap_mode='r')
        labels,all_areas=probability_to_labels(probability,post['threshold'],1,post['close_px'])
        keep=all_areas>=max(1,post['min_area'])
        areas=all_areas[keep]
        flat=labels.ravel()
        best=np.zeros(len(areas))
        union=np.zeros(probability.size,dtype=bool)
        for d,drawing in enumerate(drawings):
            gt_areas=np.array([len(indices) for indices in drawing])
            for indices in drawing:
                union[indices]=True
            if drawing and len(areas):
                inter=np.stack([np.bincount(flat[indices],minlength=len(all_areas)+1)[1:][keep] for indices in drawing],axis=1)
                ious=inter/(areas[:,None]+gt_areas[None,:]-inter)
                best=np.maximum(best,ious.max(axis=1))
            else:
                inter=np.zeros((len(areas),len(drawing)),dtype=int)
                ious=np.zeros_like(inter,dtype=float)
            used_p,used_g=set(),set()
            matched=[]
            for p,g in sorted(zip(*np.nonzero(ious>.5)),key=lambda pg:-ious[pg]):
                if p not in used_p and g not in used_g:
                    used_p.add(p);used_g.add(g);matched.append(float(ious[p,g]))
            tp=len(matched)
            per_drawing.append(dict(file_name=name,drawing_index=d,tp=tp,fp=len(areas)-tp,
                                    fn=len(drawing)-tp,sum_iou=sum(matched)))
            for g,area in enumerate(gt_areas):
                per_gt.append(dict(file_name=name,drawing_index=d,gt_instance_index=g,area_pixels=int(area),
                                   pq_matched=g in used_g,best_iou=float(ious[:,g].max()) if len(areas) else 0.,
                                   gt_coverage=float(inter[:,g].sum()/area)))
        overlap=np.bincount(flat[union],minlength=len(all_areas)+1)[1:][keep]
        for p,area in enumerate(areas):
            per_prediction.append(dict(file_name=name,area_pixels=int(area),best_iou=float(best[p]),
                                       containment_correct=bool(overlap[p]*2>=area)))
    dt=pd.DataFrame(per_drawing,columns=['file_name','drawing_index','tp','fp','fn','sum_iou'])
    gt_table=pd.DataFrame(per_gt,columns=['file_name','drawing_index','gt_instance_index','area_pixels','pq_matched','best_iou','gt_coverage'])
    pred_table=pd.DataFrame(per_prediction,columns=['file_name','area_pixels','best_iou','containment_correct'])
    result=pooled([dt.tp.sum(),dt.fp.sum(),dt.fn.sum(),dt.sum_iou.sum()])
    small=gt_table[gt_table.area_pixels.between(100,499)]
    result.update(files=len(gt),drawings=len(dt),predictions=len(pred_table),
                  small_100_499_total=len(small),small_100_499_matched=int(small.pq_matched.sum()),
                  small_100_499_recall=float(small.pq_matched.mean()) if len(small) else None,
                  mean_prediction_iou=float(pred_table.best_iou.mean()) if len(pred_table) else None)
    return result,dt,gt_table,pred_table


def bootstrap_pq(drawings,repetitions=2000,seed=42):
    counts=drawings.groupby('file_name')[['tp','fp','fn','sum_iou']].sum().to_numpy()
    rng=np.random.default_rng(seed)
    sampled=counts[rng.integers(0,len(counts),size=(repetitions,len(counts)))].sum(axis=1)
    denom=sampled[:,0]+.5*sampled[:,1]+.5*sampled[:,2]
    values=np.divide(sampled[:,3],denom,out=np.ones(len(denom)),where=denom>0)
    return np.quantile(values,[.025,.975]).tolist()


def evaluate(manifest,variant='best_drawing'):
    from pipeline.evaluate import sweep,score,encode
    def sorted_scores(table):
        return table.sort_values(['pq','close_px','min_area','threshold'],
                                 ascending=[False,True,True,True],ignore_index=True)
    from pipeline.predict import probability_to_instances
    c=manifest['config']
    root=probability_maps(manifest,variant)
    original=json.loads(Path(manifest['original_annotation_path']).read_text())
    tune_gt=truth(original,manifest['scope']['tune'])
    holdout_gt=truth(original,manifest['scope']['holdout'])
    tune_maps={name:np.load(root/'probabilities'/f'{name}.npy',mmap_mode='r') for name in tune_gt}
    sweep_path=root/'coarse_sweep.csv'
    if sweep_path.exists():
        table=pd.read_csv(sweep_path)
    else:
        table=sorted_scores(sweep(tune_maps,tune_gt,c['thresholds'],c['min_areas'],c['close_radii']))
        table.to_csv(sweep_path,index=False)
    if c['fine_search']:
        fine_path=root/'fine_sweep.csv'
        if fine_path.exists():
            fine=pd.read_csv(fine_path)
        else:
            row=table.iloc[0]
            centers=sorted(set(table.head(3).threshold))
            thresholds=sorted(set(round(float(v)+delta,4) for v in centers for delta in [-.05,-.025,0,.025,.05] if 0<float(v)+delta<1))
            areas=sorted(set(max(0,int(row.min_area)+delta) for delta in [-100,-75,-50,-25,0,25,50,75,100]))
            if row.min_area==0:
                areas=sorted(set(areas+[2,5,10]))
            fine=sorted_scores(sweep(tune_maps,tune_gt,thresholds,areas,c['close_radii']))
            fine.to_csv(fine_path,index=False)
        table=sorted_scores(pd.concat([table,fine],ignore_index=True).drop_duplicates(['threshold','min_area','close_px']))
    table.to_csv(root/'sweep.csv',index=False)
    best=table.iloc[0]
    post=dict(threshold=float(best.threshold),min_area=int(best.min_area),close_px=int(best.close_px))
    tune_score,*_=score_files(root,tune_gt,post)
    assert np.isclose(tune_score['pq'],float(best.pq),atol=1e-12)
    from pipeline.components import DEFAULT_COMPONENT_FILTER
    settings=dict(**post,val_pq=tune_score['pq'],val_files=len(tune_gt),stride=256,tta=c['tta'],tile_size=256,
              component_filter=DEFAULT_COMPONENT_FILTER,inference_mode='seeded',seed_budget=c['seed_budget'],
              component_selection=dict(enabled=False,min_area=100,neighbor_gap=12),bridge=dict(enabled=False),
              batch_size=c['inference_batch_size'],inference_schema_version=2,
              note='Selected on tuning files only; holdout not used to choose postprocessing.')
    write_json(root/'best_postprocess.json',settings)
    result_rows=[]
    for label,chosen in [('raw',dict(threshold=.5,min_area=0,close_px=0)),
                         ('fixed_250',dict(threshold=.65,min_area=250,close_px=0)),('tuned',post)]:
        folder=root/('holdout_'+label)
        folder.mkdir(exist_ok=True)
        result,dt,gt_table,pred_table=score_files(root,holdout_gt,chosen)
        dt.to_csv(folder/'per_drawing.csv',index=False)
        gt_table.to_csv(folder/'per_gt_instance.csv',index=False)
        pred_table.to_csv(folder/'per_prediction.csv',index=False)
        result['pq_bootstrap_95_ci']=bootstrap_pq(dt,c['bootstraps'],c['seed'])
        result.update(variant=variant,postprocessing=label,**chosen)
        write_json(folder/'metrics.json',result)
        result_rows.append(result)
        if label=='tuned':
            # Independent canonical verification of the final holdout score.
            predictions={name:[encode(mask) for mask in probability_to_instances(
                np.load(root/'probabilities'/f'{name}.npy',mmap_mode='r'),**chosen)] for name in holdout_gt}
            expected=score(predictions,holdout_gt)
            assert np.isclose(expected['pq'],result['pq'],atol=1e-12)
            assert all(expected[k]==result[k] for k in ('tp','fp','fn'))
            plot_evaluation(folder,gt_table,pred_table,dt)
            gallery(root,folder,holdout_gt,dt,chosen,Path(c['data_root'])/'train/train_images',c['examples'])
    results=pd.DataFrame(result_rows)
    results.to_csv(root/'holdout_summary.csv',index=False)
    write_json(root/'evaluation_manifest.json',dict(manifest_signature=manifest['signature'],
               postprocess_selected_on=manifest['scope']['tune'],final_evaluation_on=manifest['scope']['holdout'],
               verified_against='pipeline.evaluate.score'))
    return results


def plot_evaluation(folder,gt,pred,drawings):
    import matplotlib.pyplot as plt
    edges=[1,100,200,300,400,500,800,1600,3200,6400,12800,np.inf]
    rows=[]
    for lower,upper in zip(edges[:-1],edges[1:]):
        g=gt[(gt.area_pixels>=lower)&(gt.area_pixels<upper)]
        p=pred[(pred.area_pixels>=lower)&(pred.area_pixels<upper)]
        rows.append(dict(size_bin=f'{lower:,}–{int(upper)-1:,}' if np.isfinite(upper) else f'{lower:,}+',
                         annotated=len(g),matched=int(g.pq_matched.sum()),missed=int((~g.pq_matched).sum()),
                         recall=float(g.pq_matched.mean()) if len(g) else np.nan,
                         predictions=len(p),mean_prediction_iou=float(p.best_iou.mean()) if len(p) else np.nan))
    table=pd.DataFrame(rows)
    table.to_csv(folder/'size_metrics.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(16,5))
    x=np.arange(len(table))
    axes[0].bar(x,table.missed,color='#d65a55',label='Missed')
    axes[0].bar(x,table.matched,bottom=table.missed,color='#24956a',label='PQ matched')
    axes[0].set(title='Held-out annotated filaments by size',ylabel='Annotated instances')
    axes[0].legend()
    axes[1].bar(x,table.predictions,color='#287fa5')
    for i,row in enumerate(table.itertuples()):
        if row.predictions:
            axes[1].annotate(f'{row.mean_prediction_iou:.3f}',(i,row.predictions),xytext=(0,4),textcoords='offset points',ha='center',fontsize=8)
    axes[1].set(title='Prediction counts; labels = mean best IoU including zeros',ylabel='Predicted instances')
    for ax in axes:
        ax.set_xticks(x,table.size_bin,rotation=45,ha='right')
        ax.set_xlabel('Area in native pixels')
    fig.tight_layout()
    fig.savefig(Path(folder)/'holdout_size_diagnostics.png',dpi=150)
    plt.close(fig)


def gallery(root,folder,gt,drawings,post,image_dir,examples):
    if examples<=0:
        return
    import matplotlib.pyplot as plt
    from pipeline.data import load_gray
    from pipeline.predict import probability_to_instances
    from pipeline.report import union_rles
    file_counts=drawings.groupby('file_name')[['tp','fp','fn','sum_iou']].sum()
    file_counts['pq']=file_counts.apply(lambda r:pooled(r.to_numpy())['pq'],axis=1)
    selected=file_counts.sort_values(['pq']).head(examples).index
    for name in selected:
        image=load_gray(image_dir/name)
        prob=np.load(root/'probabilities'/f'{name}.npy',mmap_mode='r')
        masks=probability_to_instances(prob,**post)
        predicted=np.logical_or.reduce(masks) if masks else np.zeros(image.shape,dtype=bool)
        for d,drawing in enumerate(gt[name]):
            target=union_rles(drawing,image.shape)
            rgb=np.repeat(image[...,None],3,axis=2).astype(float)/255
            for mask,color in [(predicted&target,(0,1,0)),(predicted&~target,(1,0,0)),(~predicted&target,(0,.8,1))]:
                rgb[mask]=.25*rgb[mask]+.75*np.asarray(color)
            fig,axes=plt.subplots(1,4,figsize=(16,4.5))
            for ax,panel,title in zip(axes,[image,target,predicted,rgb],['Input',f'Original GT drawing {d}','Prediction','TP green / FP red / FN cyan']):
                ax.imshow(panel,cmap='gray');ax.set_title(title);ax.axis('off')
            fig.suptitle(f'{name}: pooled image PQ {file_counts.loc[name,"pq"]:.4f}')
            fig.tight_layout()
            fig.savefig(Path(folder)/f'worst_{Path(name).stem}_drawing{d}.png',dpi=130)
            plt.close(fig)


def train_worker(manifest_path,variant):
    # Called in a fresh process; path overrides were set before any pipeline import.
    import torch
    torch.set_num_threads(4)
    manifest=json.loads(Path(manifest_path).read_text())
    from pipeline import train
    train.main(training_arguments(manifest,variant))


if __name__=='__main__':
    if len(sys.argv)==4 and sys.argv[1]=='train-worker':
        train_worker(sys.argv[2],sys.argv[3])
    else:
        raise SystemExit('This runtime is launched by the notebook; expected train-worker MANIFEST VARIANT.')
