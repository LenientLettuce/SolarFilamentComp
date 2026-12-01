"""Sizes of tuned-model PQ false negatives, scored separately per annotator."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pipeline.data import load_coco
from pipeline.evaluate import ground_truth
from experiments.filaments.tune_tta_postprocessing import components, drawing_tables


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,required=True)
    args=parser.parse_args()
    root=args.results
    post=json.loads((root/'best_postprocess.json').read_text())
    config=json.loads((root/'configuration.json').read_text())
    expected=json.loads((root/'postprocessing_tuning'/'comparison.json').read_text())['tuned']
    assert np.isclose(post['val_pq'],expected['pq'])
    files=config['files']
    drawings=drawing_tables(ground_truth(load_coco(),files))
    out=root/'postprocessing_tuning'/'missed_filaments'
    out.mkdir(exist_ok=True)
    rows=[]
    for name in files:
        prob=np.load(root/'probabilities'/f'{name}.npy',mmap_mode='r')
        labels,all_areas=components(prob,post['threshold'],post['close_px'])
        keep=all_areas>=max(1,post['min_area'])
        areas=all_areas[keep]
        flat=labels.ravel()
        for d,drawing in enumerate(drawings[name]):
            gt_areas=np.array([len(pixels) for pixels in drawing])
            if len(areas) and drawing:
                intersections=np.stack([np.bincount(flat[pixels],minlength=len(all_areas)+1)[1:][keep]
                                        for pixels in drawing],axis=1)
                ious=intersections/(areas[:,None]+gt_areas[None,:]-intersections)
            else:
                intersections=np.zeros((len(areas),len(drawing)),dtype=int)
                ious=np.zeros_like(intersections,dtype=float)
            used_p,used_g=set(),set()
            for p,g in sorted(zip(*np.nonzero(ious>.5)),key=lambda pg:-ious[pg]):
                if p not in used_p and g not in used_g:
                    used_p.add(p)
                    used_g.add(g)
            for g,area in enumerate(gt_areas):
                # Predicted components are disjoint, so intersections sum exactly.
                overlap=int(intersections[:,g].sum())
                rows.append(dict(file_name=name,drawing_index=d,gt_instance_index=g,
                                 area_pixels=int(area),pq_matched=g in used_g,
                                 best_prediction_iou=float(ious[:,g].max()) if len(areas) else 0.,
                                 covered_gt_pixels=overlap,gt_coverage_fraction=overlap/int(area),
                                 no_prediction_overlap=overlap==0))
    table=pd.DataFrame(rows)
    missed=table[~table.pq_matched].copy()
    assert len(missed)==expected['fn'],(len(missed),expected['fn'])
    assert int(table.pq_matched.sum())==expected['tp']
    table.to_csv(out/'all_gt_instances.csv',index=False)
    missed.sort_values(['area_pixels','file_name']).to_csv(out/'missed_gt_instances.csv',index=False)
    edges=[1,25,50,100,200,400,800,1600,3200,6400,12800,np.inf]
    bins=[]
    for lower,upper in zip(edges[:-1],edges[1:]):
        group=table[(table.area_pixels>=lower)&(table.area_pixels<upper)]
        nmiss=int((~group.pq_matched).sum())
        bins.append(dict(size_bin=f'{int(lower):,}–{int(upper)-1:,}' if np.isfinite(upper) else f'{int(lower):,}+',
                         annotated=len(group),matched=len(group)-nmiss,missed=nmiss,
                         miss_fraction=nmiss/len(group) if len(group) else None))
    bt=pd.DataFrame(bins)
    bt.to_csv(out/'missed_by_size_bin.csv',index=False)
    a=missed.area_pixels
    summary=dict(annotated_instances=len(table),matched_instances=int(table.pq_matched.sum()),
                 missed_instances=len(missed),miss_fraction=len(missed)/len(table),
                 zero_overlap_misses=int(missed.no_prediction_overlap.sum()),
                 partial_overlap_misses=int((~missed.no_prediction_overlap).sum()),
                 missed_with_at_least_half_gt_pixels_covered=int((missed.gt_coverage_fraction>=.5).sum()),
                 missed_area_pixels=dict(min=int(a.min()),median=float(a.median()),mean=float(a.mean()),
                                         max=int(a.max()),q25=float(a.quantile(.25)),q75=float(a.quantile(.75))),
                 images_with_misses=int(missed.file_name.nunique()),
                 counting='Annotation instances across all drawings; annotators scored separately, not unique physical objects',
                 miss_definition='No one-to-one prediction match with IoU > 0.5, matching PQ false negatives',
                 postprocessing=post,size_bins=bins)
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    fig,ax=plt.subplots(figsize=(13,6.8),facecolor='#f8fafc')
    ax.set_facecolor('#f8fafc')
    x=np.arange(len(bt))
    ax.bar(x,bt.missed,color='#d65a55',label='Missed (PQ false negative)')
    ax.bar(x,bt.matched,bottom=bt.missed,color='#24956a',label='Matched (PQ true positive)')
    for i,row in enumerate(bt.itertuples()):
        if row.annotated:
            ax.annotate(f'{row.miss_fraction:.0%}',(i,row.annotated),xytext=(0,5),
                        textcoords='offset points',ha='center',fontsize=10)
    ax.set_xticks(x,bt.size_bin,rotation=35,ha='right')
    ax.set(xlabel='Ground-truth filament area (pixels)',ylabel='Annotated filament instances',
           ylim=(0,max(bt.annotated)*1.2))
    ax.grid(axis='y',color='#dbe3ea',alpha=.7)
    ax.set_axisbelow(True)
    ax.spines[['top','right']].set_visible(False)
    ax.legend(frameon=False)
    fig.suptitle('Which filament sizes does the tuned pipeline miss?',x=.08,y=.96,
                 ha='left',fontsize=21,fontweight='bold',color='#16324f')
    fig.text(.08,.89,f'{len(missed):,} of {len(table):,} annotated instances missed ({len(missed)/len(table):.1%}) · '
             f'Median missed area: {a.median():,.0f} pixels',color='#516478',fontsize=12)
    fig.text(.08,.845,'Labels above bars = percentage missed in that ground-truth size bin.',
             color='#516478',fontsize=10)
    fig.text(.08,.025,'Miss = no prediction match above IoU 0.5. Partial overlap / fragmented predictions can still count as a PQ miss.\n'
             '106 validation images, 174 annotator drawings; each annotator’s instances counted separately. Actual seeded pipeline + TTA + tuned postprocessing.',
             fontsize=9,color='#516478')
    fig.subplots_adjust(left=.08,right=.98,top=.79,bottom=.24)
    fig.savefig(out/'missed_filaments_by_size.png',dpi=180)
    fig.savefig(out/'missed_filaments_by_size.svg')
    plt.close(fig)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
