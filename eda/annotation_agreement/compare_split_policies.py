"""Annotation-candidate PQ diagnostic; does not train or modify pipeline/cache.

Compare candidate masks from two source drawings against source drawings and,
when available, related instances from the third drawing. No model predictions.
"""
from pathlib import Path
from collections import defaultdict
import json, sys
import numpy as np
import pandas as pd
from pycocotools import mask as mu

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
sys.path.insert(0,str(ROOT))
from pipeline.evaluate import score_drawing
coco=json.loads((ROOT/'MAGFiLO_1.0_Kaggle_2026/train/MAGFiLO_1.0_Annotations_kaggle2026_train.json').read_text())
anns={a['id']:a for a in coco['annotations']}
drawings=defaultdict(list);bydrawing=defaultdict(list)
for d in coco['images']: drawings[d['file_name']].append(str(d['id']))
for a in coco['annotations']: bydrawing[str(a['image_id'])].append(a['id'])
split_table=pd.read_csv(ROOT/'dense_run/temporal_split_audit.csv')
splitmap=dict(zip(split_table.file,split_table.split))
groups=pd.read_csv(OUT/'split_extent_diagnostics.csv')
Q2_CUTOFF=float(groups.whole_to_frag_area.quantile(.5))
cache={}
def masks(ids):
    for aid in ids:
        if aid not in cache:
            cache[aid]=mu.merge(mu.frPyObjects(anns[aid]['segmentation'],2048,2048))
    return [cache[aid] for aid in ids]

def score(pred,gt):
    result=score_drawing(gt,pred)
    return dict(tp=result['tp'],fp=result['fp'],fn=result['fn'],sum_iou=sum(result['ious']))

def pq(frame):
    denom=frame.tp.sum()+.5*(frame.fp.sum()+frame.fn.sum())
    return frame.sum_iou.sum()/denom if denom else float('nan')

rows=[];availability=[]
for _,g in groups.iterrows():
    ia,ib=json.loads(g.annotation_ids_a),json.loads(g.annotation_ids_b)
    single,fragments=(ia,ib) if g.n_a==1 else (ib,ia)
    source_a,source_b=masks(ia),masks(ib)
    references=[('source_drawings',g.drawing_a,source_a),('source_drawings',g.drawing_b,source_b)]
    other=[d for d in drawings[g.file] if d not in [g.drawing_a,g.drawing_b]]
    for did in other:
        # Limit the third drawing to instances spatially related to either candidate.
        rr=masks(bydrawing[did]);candidate=source_a+source_b
        iou=np.asarray(mu.iou(candidate,rr,[0]*len(rr)))
        ac=np.asarray(mu.area(candidate),float);ar=np.asarray(mu.area(rr),float)
        inter=iou*(ac[:,None]+ar[None,:])/(1+iou)
        related=((inter>=20)&(inter>=.25*np.minimum(ac[:,None],ar[None,:]))).any(axis=0)
        relevant=[r for r,k in zip(rr,related) if k]
        availability.append(dict(file=g.file,group=g.group,drawing_a=g.drawing_a,drawing_b=g.drawing_b,
            split=splitmap.get(g.file,'train'),third_drawing=did,related_instances=len(relevant),ratio=g.whole_to_frag_area))
        # No third-rater support gives no evidence about how this filament should be split.
        if relevant: references.append(('third_drawing',did,relevant))
    for policy,ids in [('always_fragments',fragments),('always_single',single),
                       ('ratio2',single if g.whole_to_frag_area<2 else fragments),
                       ('through_q2',single if g.whole_to_frag_area<=Q2_CUTOFF else fragments)]:
        pred=masks(ids)
        for reference,did,target in references:
            rows.append(dict(file=g.file,group=g.group,drawing_a=g.drawing_a,drawing_b=g.drawing_b,
                split=splitmap.get(g.file,'train'),ratio_bin='<2' if g.whole_to_frag_area<2 else '>=2',
                ratio=g.whole_to_frag_area,policy=policy,reference=reference,target_drawing=did,
                predicted_instances=len(pred),target_instances=len(target),**score(pred,target)))

detail=pd.DataFrame(rows)
detail.to_csv(OUT/'split_policy_pq_detail.csv',index=False)
pd.DataFrame(availability).to_csv(OUT/'split_policy_third_drawing_availability.csv',index=False)
summary=[]
for scope,data in [('all',detail)]+[(s,detail[detail.split==s]) for s in ['train','tune','test']]:
    for reference,dd in data.groupby('reference'):
        for ratio_bin,rr in [('all',dd),('<2',dd[dd.ratio_bin=='<2']),('>=2',dd[dd.ratio_bin=='>=2'])]:
            for policy,d in rr.groupby('policy'):
                summary.append(dict(scope=scope,reference=reference,ratio_bin=ratio_bin,policy=policy,
                    files=d.file.nunique(),comparison_groups=len(d.drop_duplicates(['file','drawing_a','drawing_b','group'])),
                    reference_events=len(d),pq=pq(d),tp=int(d.tp.sum()),fp=int(d.fp.sum()),fn=int(d.fn.sum()),sum_iou=d.sum_iou.sum()))
summary=pd.DataFrame(summary)
summary.to_csv(OUT/'split_policy_pq_summary.csv',index=False)

# Paired bootstrap whole files; correlated groups / three-rater comparisons stay together.
rng=np.random.default_rng(42);boots=[]
for scope,data in [('all',detail)]+[(s,detail[detail.split==s]) for s in ['train','tune','test']]:
    for reference,dd in data.groupby('reference'):
        for chosen,comparison in [('ratio2','always_single'),('ratio2','always_fragments'),
                                  ('through_q2','always_fragments'),('through_q2','ratio2')]:
            arrays=[]
            files=sorted(dd.file.unique())
            if len(files)<2: continue
            for policy in [chosen,comparison]:
                a=dd[dd.policy==policy].groupby('file')[['tp','fp','fn','sum_iou']].sum().reindex(files).to_numpy()
                arrays.append(a)
            picks=rng.integers(0,len(files),(10000,len(files)))
            values=[]
            for a in arrays:
                z=a[picks].sum(axis=1)
                values.append(z[:,3]/(z[:,0]+.5*(z[:,1]+z[:,2])))
            delta=values[0]-values[1]
            boots.append(dict(scope=scope,reference=reference,comparison=chosen+' minus '+comparison,files=len(files),
                delta=pq(dd[dd.policy==chosen])-pq(dd[dd.policy==comparison]),
                low=float(np.quantile(delta,.025)),high=float(np.quantile(delta,.975))))
pd.DataFrame(boots).to_csv(OUT/'split_policy_bootstrap.csv',index=False)

# Pairwise mask relation and self-match scorer sanity checks.
rr=masks([next(iter(anns))]);assert score(rr,rr)==dict(tp=1,fp=0,fn=0,sum_iou=1.0)
for reference,dd in detail.groupby('reference'):
    counts=dd.groupby('policy').size();assert counts.nunique()==1
for b in ['<2','>=2']:
    a=detail[(detail.policy=='ratio2')&(detail.ratio_bin==b)].reset_index(drop=True)
    c=detail[(detail.policy==('always_single' if b=='<2' else 'always_fragments'))&(detail.ratio_bin==b)].reset_index(drop=True)
    assert a[['tp','fp','fn','sum_iou']].equals(c[['tp','fp','fn','sum_iou']])
for low in [True,False]:
    subset=detail[detail.ratio.le(Q2_CUTOFF)==low]
    a=subset[subset.policy=='through_q2'].reset_index(drop=True)
    c=subset[subset.policy==('always_single' if low else 'always_fragments')].reset_index(drop=True)
    assert a[['tp','fp','fn','sum_iou']].equals(c[['tp','fp','fn','sum_iou']])
print(summary[(summary.ratio_bin=='all')&summary.scope.isin(['all','test','tune'])].to_string(index=False))
print('Ratio breakdown against third drawings:\n'+summary[(summary.scope=='all')&(summary.reference=='third_drawing')].to_string(index=False))
print('Bootstrap:\n'+pd.DataFrame(boots).to_string(index=False))
print('Third-drawing availability:\n'+pd.DataFrame(availability).groupby('split').related_instances.agg(['size',lambda x:(x>0).sum()]).to_string())
print('Q2 cutoff:',Q2_CUTOFF)
