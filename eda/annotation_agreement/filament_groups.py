"""Compare filament correspondence groups, allowing split/merge annotations.

Run: .venv/Scripts/python.exe eda/annotation_agreement/filament_groups.py
An overlap edge requires >=20 pixels and >=fraction of the smaller mask.
Bipartite connected components define groups; compare unions within each side.
No category constraint: chirality disagreement must not prevent spatial matching.
"""
from pathlib import Path
from collections import defaultdict, Counter
from itertools import combinations
import json
import numpy as np
import pandas as pd
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pycocotools import mask as mu

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
SOURCE=ROOT/'MAGFiLO_1.0_Kaggle_2026/train/MAGFiLO_1.0_Annotations_kaggle2026_train.json'
coco=json.loads(SOURCE.read_text())
drawings, anns=defaultdict(list),defaultdict(list)
for d in coco['images']: drawings[d['file_name']].append(d)
for a in coco['annotations']: anns[str(a['image_id'])].append(a)

def raster(d):
    aa=anns[str(d['id'])]
    return aa,[mu.merge(mu.frPyObjects(a['segmentation'],d['height'],d['width'])) for a in aa]

def components(edges):
    na,nb=edges.shape
    seen=set()
    for start in range(na+nb):
        if start in seen: continue
        todo=[start]; left=[]; right=[]; seen.add(start)
        while todo:
            k=todo.pop()
            if k<na:
                left.append(k); neighbors=na+np.flatnonzero(edges[k])
            else:
                right.append(k-na); neighbors=np.flatnonzero(edges[:,k-na])
            for j in neighbors:
                j=int(j)
                if j not in seen: seen.add(j);todo.append(j)
        yield sorted(left),sorted(right)

rows=[]
for name,ds in sorted(drawings.items()):
    if len(ds)<2: continue
    rasters=[raster(d) for d in ds]
    for ai,bi in combinations(range(len(ds)),2):
        aa,ra=rasters[ai];ab,rb=rasters[bi]
        area_a=np.asarray(mu.area(ra),dtype=float);area_b=np.asarray(mu.area(rb),dtype=float)
        iou=np.asarray(mu.iou(ra,rb,[0]*len(rb)))
        ints=iou*(area_a[:,None]+area_b[None,:])/(1+iou)
        for threshold in [.1,.25,.5]:
            edges=(ints>=20)&(ints>=threshold*np.minimum(area_a[:,None],area_b[None,:]))
            for gi,(la,lb) in enumerate(components(edges)):
                ua=mu.merge([ra[k] for k in la]) if la else None
                ub=mu.merge([rb[k] for k in lb]) if lb else None
                sa=int(mu.area(ua)) if ua else 0;sb=int(mu.area(ub)) if ub else 0
                intersection=int(mu.area(mu.merge([ua,ub],intersect=True))) if ua and ub else 0
                score=intersection/(sa+sb-intersection)
                kind=('unmatched_a' if not lb else 'unmatched_b') if not la or not lb else (
                    'one_to_one' if len(la)==len(lb)==1 else ('many_to_many' if len(la)>1 and len(lb)>1 else 'split_merge'))
                best=float(iou[np.ix_(la,lb)].max()) if la and lb else 0
                rows.append(dict(file=name,drawing_a=ds[ai]['id'],drawing_b=ds[bi]['id'],
                    threshold=threshold,group=gi,type=kind,n_a=len(la),n_b=len(lb),
                    annotation_ids_a=json.dumps([aa[k]['id'] for k in la]),annotation_ids_b=json.dumps([ab[k]['id'] for k in lb]),
                    area_a=sa,area_b=sb,intersection=intersection,union=sa+sb-intersection,
                    group_iou=score,best_single_iou=best,gain_over_best_single=score-best))

all_groups=pd.DataFrame(rows)
all_groups.to_csv(OUT/'filament_groups_sensitivity.csv',index=False)
groups=all_groups[all_groups.threshold==.25].copy()
groups.to_csv(OUT/'filament_groups.csv',index=False)
groups.sort_values(['group_iou','type']).to_csv(OUT/'filament_review_queue.csv',index=False)
summary=[]
for threshold,tg in all_groups.groupby('threshold'):
    for kind,g in [('all',tg),('matched',tg[tg.n_a.gt(0)&tg.n_b.gt(0)])]+list(tg.groupby('type')):
        summary.append(dict(threshold=threshold,type=kind,groups=len(g),annotation_appearances=int((g.n_a+g.n_b).sum()),
            mean_iou=g.group_iou.mean(),median_iou=g.group_iou.median(),q25=g.group_iou.quantile(.25),q75=g.group_iou.quantile(.75),
            fraction_gt05=g.group_iou.gt(.5).mean(),mean_best_single=g.best_single_iou.mean(),median_best_single=g.best_single_iou.median()))
stats=pd.DataFrame(summary);stats.to_csv(OUT/'filament_group_summary.csv',index=False)

# Validate every annotation appears exactly once per drawing pair, at each threshold.
expected={tuple([name,str(a['id']),str(b['id'])]):(len(anns[str(a['id'])]),len(anns[str(b['id'])]))
          for name,ds in drawings.items() if len(ds)>1 for a,b in combinations(ds,2)}
for key,g in all_groups.groupby(['file','drawing_a','drawing_b','threshold']):
    assert (g.n_a.sum(),g.n_b.sum())==expected[key[:3]]
    for side in ['a','b']:
        ids=[i for s in g[f'annotation_ids_{side}'] for i in json.loads(s)]
        assert len(ids)==len(set(ids))
assert np.allclose(groups.group_iou,groups.intersection/groups.union)
assert groups.loc[groups.type.str.startswith('unmatched'),'group_iou'].eq(0).all()
old=pd.read_csv(OUT/'instances.csv')
assert (groups.n_a+groups.n_b).sum()==len(old)

fig,axs=plt.subplots(1,3,figsize=(14,4))
colors={'one_to_one':'#367bab','split_merge':'#e58a35','many_to_many':'#9467bd'}
for kind,color in colors.items():
    g=groups[groups.type==kind]
    axs[0].hist(g.group_iou,bins=np.linspace(0,1,21),histtype='step',lw=2,label=f'{kind} (n={len(g)})',color=color)
axs[0].set(xlabel='Filament / grouped-fragment IoU',ylabel='Correspondence groups',title='Matched groups; unmatched shown separately');axs[0].legend(fontsize=8)
counts=groups.type.value_counts();axs[1].bar(range(len(counts)),counts,color='#367bab')
axs[1].set(xticks=range(len(counts)),xticklabels=[x.replace('_','\n') for x in counts.index],ylabel='Groups',title='Group types (25% overlap criterion)')
split=groups[groups.type=='split_merge']
axs[2].scatter(split.best_single_iou,split.group_iou,s=13,alpha=.5,color='#e58a35')
axs[2].plot([0,1],[0,1],color='gray',ls='--');axs[2].set(xlabel='Best individual-fragment IoU',ylabel='Combined-fragment IoU',xlim=(0,1),ylim=(0,1),title='Does allowing fragments recover agreement?')
fig.tight_layout();fig.savefig(OUT/'filament_agreement.png',dpi=160);plt.close(fig)

def gallery(selected,filename):
    fig,axes=plt.subplots(len(selected),3,figsize=(12,4*len(selected)),squeeze=False)
    lookup={a['id']:a for a in coco['annotations']}
    for axrow,(_,r) in zip(axes,selected.iterrows()):
        masks=[]
        for side in ['a','b']:
            rr=[mu.merge(mu.frPyObjects(lookup[aid]['segmentation'],2048,2048)) for aid in json.loads(r[f'annotation_ids_{side}'])]
            masks.append(mu.decode(mu.merge(rr)).astype(bool))
        a,b=masks; y,x=np.nonzero(a|b)
        side=min(2048,max(180,int(max(x.max()-x.min(),y.max()-y.min()))+80))
        x0=max(0,min(2048-side,int((x.min()+x.max()-side)/2)));y0=max(0,min(2048-side,int((y.min()+y.max()-side)/2)))
        sl=np.s_[y0:y0+side,x0:x0+side]
        gray=cv2.imread(str(SOURCE.parent/'train_images'/r.file),cv2.IMREAD_GRAYSCALE)[sl]
        for ax in axrow:ax.imshow(gray,cmap='gray',vmin=0,vmax=255);ax.axis('off')
        for ax,side_key,color in [(axrow[0],'a','cyan'),(axrow[1],'b','#ff4bd0')]:
            for aid in json.loads(r[f'annotation_ids_{side_key}']):
                m=mu.decode(mu.merge(mu.frPyObjects(lookup[aid]['segmentation'],2048,2048)))[sl]
                for contour in cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
                    q=contour[:,0,:];ax.plot(q[:,0],q[:,1],color=color,lw=1.2)
        a,b=a[sl],b[sl];overlay=np.zeros((*a.shape,4))
        overlay[a&~b]=[0,.85,1,.75];overlay[b&~a]=[1,.2,.75,.75];overlay[a&b]=[1,.85,0,.8]
        axrow[2].imshow(overlay)
        axrow[0].set_title(f'A: {r.n_a} annotation(s)');axrow[1].set_title(f'B: {r.n_b} annotation(s)')
        axrow[2].set_title(f'Grouped IoU {r.group_iou:.3f}\nBest single pair {r.best_single_iou:.3f}')
        axrow[0].text(0,-.05,r.file,transform=axrow[0].transAxes,fontsize=8)
    fig.tight_layout();fig.savefig(OUT/filename,dpi=150);plt.close(fig)

gallery(split.sort_values('gain_over_best_single',ascending=False).drop_duplicates('file').head(3),'filament_split_merge_examples.png')
# Representative 1:1 examples at low, middle and high matched-IoU quantiles.
one=groups[groups.type=='one_to_one'].sort_values('group_iou').reset_index(drop=True)
gallery(one.iloc[[int((len(one)-1)*q) for q in [.1,.5,.9]]],'filament_one_to_one_examples.png')
print(stats[stats.threshold==.25].to_string(index=False))
print('Sensitivity (matched groups):\n'+stats[stats.type=='matched'].to_string(index=False))
print('Directional best-single IoU (permits re-use, includes zeros):',old.best_iou.describe().to_dict())
print('Validation passed: each annotation used once per drawing comparison; IoU identities correct.')
