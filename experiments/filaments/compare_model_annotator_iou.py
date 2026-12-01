"""Raw validation-model IoU versus original training-annotator grouped IoU.

Reproduces eda/annotation_agreement/filament_groups.py correspondence rules:
>=20 intersecting pixels and >=25% of the smaller annotation; bipartite
components; union all fragments separately on each annotator side.
No training annotation-policy replacements are applied.
"""
import argparse
from collections import defaultdict
import hashlib
from itertools import combinations
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from pycocotools import mask as mu

from pipeline.annotation_policy import rle
from pipeline.data import ANNOTATION_PATH
from experiments.filaments.plot_size_iou_cutoffs import EDGES


def connected_groups(edges):
    """Every annotation belongs to exactly one component per drawing pair."""
    na,nb=edges.shape
    seen=set()
    for start in range(na+nb):
        if start in seen:
            continue
        todo=[start]
        left,right=[],[]
        seen.add(start)
        while todo:
            k=todo.pop()
            if k<na:
                left.append(k)
                neighbors=na+np.flatnonzero(edges[k])
            else:
                right.append(k-na)
                neighbors=np.flatnonzero(edges[:,k-na])
            for j in neighbors:
                j=int(j)
                if j not in seen:
                    seen.add(j)
                    todo.append(j)
        yield sorted(left),sorted(right)


def pair_groups(name,a,b,ann_a,ann_b,rr_a,rr_b):
    areas_a=np.asarray(mu.area(rr_a),dtype=float) if rr_a else np.zeros(0)
    areas_b=np.asarray(mu.area(rr_b),dtype=float) if rr_b else np.zeros(0)
    iou=np.asarray(mu.iou(rr_a,rr_b,[0]*len(rr_b))).reshape(len(rr_a),len(rr_b))
    intersections=iou*(areas_a[:,None]+areas_b[None,:])/(1+iou)
    edges=(intersections>=20)&(intersections>=.25*np.minimum(areas_a[:,None],areas_b[None,:]))
    rows=[]
    used_a,used_b=[],[]
    for index,(la,lb) in enumerate(connected_groups(edges)):
        used_a.extend(la); used_b.extend(lb)
        ua=mu.merge([rr_a[k] for k in la]) if la else None
        ub=mu.merge([rr_b[k] for k in lb]) if lb else None
        sa=int(mu.area(ua)) if la else 0
        sb=int(mu.area(ub)) if lb else 0
        intersection=int(mu.area(mu.merge([ua,ub],intersect=True))) if la and lb else 0
        union=sa+sb-intersection
        kind=('unmatched_a' if not lb else 'unmatched_b') if not la or not lb else (
            'one_to_one' if len(la)==len(lb)==1 else 'many_to_many' if len(la)>1 and len(lb)>1 else 'split_merge')
        rows.append(dict(file=name,drawing_a=str(a['id']),drawing_b=str(b['id']),group=index,
                         type=kind,n_a=len(la),n_b=len(lb),
                         annotation_ids_a=json.dumps([str(ann_a[k]['id']) for k in la]),
                         annotation_ids_b=json.dumps([str(ann_b[k]['id']) for k in lb]),
                         area_a=sa,area_b=sb,intersection=intersection,union=union,
                         group_iou=intersection/union if union else 1.,
                         size_pixels=(sa+sb)/2 if la and lb else max(sa,sb),
                         size_min_pixels=min(sa,sb) if la and lb else max(sa,sb),
                         size_max_pixels=max(sa,sb)))
    assert sorted(used_a)==list(range(len(rr_a))) and sorted(used_b)==list(range(len(rr_b)))
    return rows


def bin_statistics(table,size_column,iou_column,file_column,seed):
    assigned=np.searchsorted(EDGES,table[size_column].to_numpy(),side='right')-1
    assert ((assigned>=0)&(assigned<len(EDGES)-1)).all()
    work=table.assign(bin_index=assigned)
    filenames=sorted(table[file_column].unique())
    counts=np.zeros((len(filenames),len(EDGES)-1))
    sums=np.zeros_like(counts)
    file_index={name:i for i,name in enumerate(filenames)}
    for (name,index),g in work.groupby([file_column,'bin_index']):
        counts[file_index[name],index]=len(g)
        sums[file_index[name],index]=g[iou_column].sum()
    rng=np.random.default_rng(seed)
    weights=rng.multinomial(len(filenames),np.full(len(filenames),1/len(filenames)),size=2000)
    boot_counts=weights@counts
    boot_sums=weights@sums
    bootstrap=np.divide(boot_sums,boot_counts,out=np.full_like(boot_sums,np.nan),where=boot_counts>0)
    rows=[]
    for i,(lower,upper) in enumerate(zip(EDGES[:-1],EDGES[1:])):
        g=work[work.bin_index==i]
        valid=bootstrap[:,i][np.isfinite(bootstrap[:,i])]
        lo,hi=np.quantile(valid,[.025,.975]) if len(valid) else (np.nan,np.nan)
        rows.append(dict(size_bin=f'{int(lower):,}–{int(upper)-1:,}' if np.isfinite(upper) else f'{int(lower):,}+',
                         count=len(g),images=g[file_column].nunique(),
                         mean_iou=float(g[iou_column].mean()) if len(g) else np.nan,
                         median_iou=float(g[iou_column].median()) if len(g) else np.nan,
                         fraction_iou_gt05=float(g[iou_column].gt(.5).mean()) if len(g) else np.nan,
                         ci95_low=lo,ci95_high=hi))
    return pd.DataFrame(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,required=True)
    parser.add_argument('--include-unmatched',action='store_true',
                        help='Include annotator groups without a counterpart as zero IoU')
    args=parser.parse_args()
    root=args.results
    out=root/('annotator_size_comparison_including_misses' if args.include_unmatched else 'annotator_size_comparison')
    out.mkdir(exist_ok=True)
    repo=Path(__file__).resolve().parents[1]
    meta=json.loads((repo/'Current_Best_Model/audit/checkpoint_metadata.json').read_text())
    train=set(meta['split']['train'])
    val=set(meta['split']['val'])
    assert train.isdisjoint(val)
    original=ANNOTATION_PATH.read_bytes()
    source_sha=hashlib.sha256(original).hexdigest()
    assert source_sha==meta['annotation_policy_metadata']['original_annotation_sha256']
    coco=json.loads(original)
    drawings,annotations=defaultdict(list),defaultdict(list)
    for d in coco['images']:
        if d['file_name'] in train:
            drawings[d['file_name']].append(d)
    for a in coco['annotations']:
        annotations[str(a['image_id'])].append(a)
    assert set(drawings)==train
    rows=[]
    pair_count=0
    for i,(name,ds) in enumerate(sorted(drawings.items())):
        if len(ds)>1:
            rasters={str(d['id']):[rle(a,d['height'],d['width']) for a in annotations[str(d['id'])]] for d in ds}
            for a,b in combinations(ds,2):
                rows.extend(pair_groups(name,a,b,annotations[str(a['id'])],annotations[str(b['id'])],
                                        rasters[str(a['id'])],rasters[str(b['id'])]))
                pair_count+=1
        if (i+1)%100==0:
            print(f'Annotator grouping: {i+1}/{len(drawings)} training images',flush=True)
    groups=pd.DataFrame(rows)
    assert np.allclose(groups.group_iou,groups.intersection/groups.union)
    groups.to_csv(out/'training_annotator_groups.csv',index=False)
    # Cross-check the original EDA results; recomputation stays independent.
    prior=pd.read_csv(repo/'eda/annotation_agreement/filament_groups.csv')
    prior=prior[prior.file.isin(train)]
    assert len(prior)==len(groups)
    for kind,g in groups.groupby('type'):
        p=prior[prior.type==kind]
        assert len(g)==len(p) and np.isclose(g.group_iou.sum(),p.group_iou.sum(),atol=1e-9)
    matched=groups[groups.n_a.gt(0)&groups.n_b.gt(0)&groups.group_iou.gt(0)].copy()
    source=root/'postprocessing_tuning/size_iou_cutoff_comparison'
    predictions=pd.read_csv(source/'per_prediction_iou.csv')
    raw_all=predictions[predictions.variant=='raw'].copy()
    assert set(raw_all.file_name)<=val
    raw=raw_all[raw_all.best_iou>0].copy()
    model=bin_statistics(raw,'area_pixels','best_iou','file_name',42)
    human_groups=groups if args.include_unmatched else matched
    unmatched=groups[groups.n_a.eq(0)|groups.n_b.eq(0)]
    assert unmatched.group_iou.eq(0).all()
    human=bin_statistics(human_groups,'size_pixels','group_iou','file',43)
    model.to_csv(out/'raw_model_nonzero_iou_by_size.csv',index=False)
    human.to_csv(out/('training_annotator_including_misses_iou_by_size.csv' if args.include_unmatched
                      else 'training_annotator_matched_iou_by_size.csv'),index=False)
    # Keep an inclusive zero-IoU human table for auditing selection effects.
    bin_statistics(groups,'size_pixels','group_iou','file',44).to_csv(out/'training_annotator_all_groups_by_size.csv',index=False)
    for size in ['size_min_pixels','size_max_pixels']:
        bin_statistics(matched,size,'group_iou','file',45).to_csv(out/f'annotator_{size}_sensitivity.csv',index=False)
    summary=dict(training_files=len(train),multiply_annotated_training_files=int(groups.file.nunique()),
                 drawing_pairs=pair_count,all_groups=len(groups),matched_groups=len(matched),
                 unmatched_groups=len(groups)-len(matched),split_merge_groups=int(matched.type.eq('split_merge').sum()),
                 annotator_group_mean_iou=float(human_groups.group_iou.mean()),
                 annotator_matched_only_mean_iou=float(matched.group_iou.mean()),
                 include_unmatched_as_zero=args.include_unmatched,
                 validation_images=len(val),raw_predictions=len(raw_all),overlapping_raw_predictions=len(raw),
                 model_nonzero_mean_iou=float(raw.best_iou.mean()),
                 annotation_source_sha256=source_sha,
                 pairing='Every pair of drawings of a training image; one group per overlap component',
                 group_rule='Intersection >=20 px and >=25% of smaller annotation; union fragments independently per side',
                 human_size='Matched: mean of the two union areas. Unmatched: area of the present annotation. One sample per group/pair.',
                 model_size='Predicted instance area, threshold 0.5, no minimum area, no closing, production three-view TTA',
                 conditioning=('Model: zero overlaps excluded. Human: all correspondence groups, unmatched scored zero.'
                               if args.include_unmatched else 'Model: nonzero best single-instance GT IoU. Human: matched positive-IoU correspondence groups.'),
                 uncertainty='95% bootstrap intervals, 2000 resamples clustered by image',
                 limitation='Different image splits, best-of-annotator model matches versus pairwise grouped human matches, and different size definitions; descriptive reference, not a performance ceiling')
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    comparison=model[['size_bin','count','mean_iou']].merge(human[['size_bin','count','mean_iou']],on='size_bin',suffixes=('_model','_annotator'))
    comparison.to_csv(out/'model_vs_annotator_by_size.csv',index=False)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11})
    fig,axes=plt.subplots(2,1,figsize=(16,12),facecolor='#f8fafc')
    x=np.arange(len(model))
    raw_bins=pd.read_csv(source/'raw_size_bins.csv')
    ax=axes[0]
    ax.set_facecolor('#f8fafc')
    bars=ax.bar(x,raw_bins.total,width=.78,color=['#24956a' if b else '#d65a55' for b in raw_bins.green])
    for bar,row in zip(bars,model.itertuples()):
        label=f'{row.mean_iou:.3f}' if row.count else '—'
        ax.annotate(label,(bar.get_x()+bar.get_width()/2,bar.get_height()),xytext=(0,5),textcoords='offset points',ha='center',fontsize=10)
    ax.set(ylabel='Number of raw predictions',ylim=(0,raw_bins.total.max()*1.2))
    ax.set_title(f'Raw model predictions: {len(raw_all):,} total; {len(raw):,} overlap GT\n'
                 'Labels = mean IoU after excluding zero overlap. Threshold 0.5; no size cutoff or closing.',loc='left',fontsize=13,pad=15)
    ax.legend(handles=[Patch(color='#24956a',label='Majority meet 50% containment rule'),
                       Patch(color='#d65a55',label='Majority fail containment rule / tied')],frameon=False,loc='upper right')
    ax=axes[1]
    ax.set_facecolor('#f8fafc')
    human_label=('Annotator vs annotator: unmatched scored IoU 0' if args.include_unmatched
                 else 'Annotator vs annotator: matched fragment-union groups')
    for table,offset,color,label in [(model,-.2,'#287fa5','Model vs GT: nonzero-overlap raw predictions'),
                                      (human,.2,'#dd9235',human_label)]:
        values=table.mean_iou.to_numpy()
        valid=np.isfinite(values)
        bars=ax.bar(x[valid]+offset,values[valid],width=.37,color=color,label=label)
        lower=np.maximum(0,values[valid]-table.ci95_low.to_numpy()[valid])
        upper=np.maximum(0,table.ci95_high.to_numpy()[valid]-values[valid])
        ax.errorbar(x[valid]+offset,values[valid],yerr=[lower,upper],fmt='none',ecolor='#394e64',capsize=2,linewidth=.8)
        for bar,row in zip(bars,table[valid].itertuples()):
            y=max(row.mean_iou,row.ci95_high)+.018
            ax.text(bar.get_x()+bar.get_width()/2,y,f'{row.mean_iou:.3f}\nn={row.count:,}',ha='center',va='bottom',fontsize=8)
    ax.axhline(.5,color='#718096',ls='--',lw=1)
    ax.set(ylabel='Mean filament IoU',ylim=(0,1.01))
    human_title=(f'{len(groups):,} groups, including {len(unmatched):,} unmatched groups scored zero'
                 if args.include_unmatched else f'{len(matched):,} matched groups, {summary["split_merge_groups"]} split/merge groups')
    ax.set_title(f'Human agreement on original training annotations: {human_title}\n'
                 f'{summary["multiply_annotated_training_files"]} images with multiple drawings; '
                 f'{pair_count} drawing pairs. Error bars: image-bootstrap 95% CI.',loc='left',fontsize=12,pad=15)
    ax.legend(frameon=False,loc='upper left',fontsize=10)
    for ax in axes:
        ax.set_xticks(x,model.size_bin,rotation=35,ha='right')
        ax.set_xlabel('Filament area (pixels)')
        ax.grid(axis='y',color='#dbe3ea',alpha=.75)
        ax.set_axisbelow(True)
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Raw prediction IoU versus annotator agreement by filament size',
                 x=.075,y=.98,ha='left',fontsize=21,fontweight='bold',color='#16324f')
    unmatched_note=('Human unmatched groups score zero; model zero-overlap predictions remain excluded from mean IoU.' if args.include_unmatched
                    else 'Unmatched human groups are excluded.')
    fig.text(.075,.018,'Human groups combine many-to-one fragments before IoU. '+unmatched_note+'\n'
             'Size: model = predicted area; annotators = mean union area when matched, present-mask area when unmatched. Samples are pairwise comparison events.\n'
             'Model: 106 validation images. Human: training split only. Different matching/size conventions mean this is a descriptive comparison, not a strict model ceiling.',
             fontsize=9,color='#516478')
    fig.tight_layout(rect=(.02,.07,.99,.95),h_pad=3)
    fig.savefig(out/'raw_model_vs_training_annotator_iou.png',dpi=180)
    fig.savefig(out/'raw_model_vs_training_annotator_iou.svg')
    plt.close(fig)
    lines=['# Raw model versus training annotator agreement','',json.dumps(summary,indent=2),'',
           '## By size ('+summary['conditioning']+')','',comparison.to_string(index=False)]
    (out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps(summary,indent=2),flush=True)
    print(comparison.to_string(index=False),flush=True)


if __name__=='__main__':
    main()
