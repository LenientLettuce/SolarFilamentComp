"""Original size/count chart at threshold 0.65 with annotator-IoU overlay.

No area cutoff/closing. Model averages include zero-overlap predictions;
training annotator averages include unmatched groups scored zero.
"""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from experiments.filaments.compare_model_annotator_iou import bin_statistics
from pipeline.data import ANNOTATION_PATH
from pipeline.evaluate import ground_truth
from experiments.filaments.plot_size_iou_cutoffs import EDGES
from experiments.filaments.tune_tta_postprocessing import components,drawing_tables


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,required=True)
    args=parser.parse_args()
    root=args.results
    out=root/'annotator_overlay_threshold065_no_cutoff'
    out.mkdir(exist_ok=True)
    cfg=json.loads((root/'configuration.json').read_text())
    human_source=root/'annotator_size_comparison_including_misses'
    human_summary=json.loads((human_source/'summary.json').read_text())
    original=ANNOTATION_PATH.read_bytes()
    assert hashlib.sha256(original).hexdigest()==human_summary['annotation_source_sha256']
    cv2.setNumThreads(4)
    cache=out/'per_prediction_iou.csv'
    if cache.exists():
        predictions=pd.read_csv(cache)
    else:
        gt=drawing_tables(ground_truth(json.loads(original),cfg['files']))
        rows=[]
        for i,name in enumerate(cfg['files']):
            probability=np.load(root/'probabilities'/f'{name}.npy',mmap_mode='r')
            labels,areas=components(probability,.65,0)
            flat=labels.ravel()
            targets=[pixels for drawing in gt[name] for pixels in drawing]
            gt_areas=np.array([len(pixels) for pixels in targets])
            union=np.zeros(probability.size,dtype=bool)
            for pixels in targets:
                union[pixels]=True
            overlap=np.bincount(flat[union],minlength=len(areas)+1)[1:]
            if targets and len(areas):
                intersections=np.stack([np.bincount(flat[pixels],minlength=len(areas)+1)[1:]
                                        for pixels in targets],axis=1)
                best=(intersections/(areas[:,None]+gt_areas[None,:]-intersections)).max(axis=1)
            else:
                best=np.zeros(len(areas))
            for j,area in enumerate(areas):
                rows.append(dict(file_name=name,instance_id=j+1,area_pixels=int(area),
                                 best_iou=float(best[j]),overlap_pixels=int(overlap[j]),
                                 correct=bool(overlap[j]*2>=area)))
            if (i+1)%25==0:
                print(f'Threshold 0.65: {i+1}/{len(cfg["files"])} images',flush=True)
        predictions=pd.DataFrame(rows)
        predictions.to_csv(cache,index=False)
    assert predictions.best_iou.between(0,1).all()
    # Components surviving a 250px filter must equal the validated earlier run.
    old=pd.read_csv(root/'postprocessing_tuning/size_iou_cutoff_comparison/per_prediction_iou.csv')
    old=old[old.variant=='cutoff_250'].sort_values(['file_name','instance_id'])
    surviving=predictions[predictions.area_pixels>=250].sort_values(['file_name','instance_id'])
    assert len(surviving)==len(old)
    assert list(zip(surviving.file_name,surviving.instance_id))==list(zip(old.file_name,old.instance_id))
    assert np.array_equal(surviving.area_pixels.to_numpy(),old.area_pixels.to_numpy())
    assert np.allclose(surviving.best_iou.to_numpy(),old.best_iou.to_numpy(),atol=1e-12)
    model=bin_statistics(predictions,'area_pixels','best_iou','file_name',42)
    groups=pd.read_csv(human_source/'training_annotator_groups.csv')
    assert groups.loc[groups.n_a.eq(0)|groups.n_b.eq(0),'group_iou'].eq(0).all()
    human=bin_statistics(groups,'size_pixels','group_iou','file',43)
    counts=[]
    for lower,upper in zip(EDGES[:-1],EDGES[1:]):
        g=predictions[(predictions.area_pixels>=lower)&(predictions.area_pixels<upper)]
        counts.append(dict(total=len(g),correct=int(g.correct.sum()),green=int(g.correct.sum())*2>len(g)))
    counts=pd.DataFrame(counts)
    assert counts.total.sum()==len(predictions)
    model['containment_correct']=counts.correct
    model.to_csv(out/'model_threshold065_by_size.csv',index=False)
    human.to_csv(out/'annotator_including_misses_by_size.csv',index=False)
    comparison=model[['size_bin','count','mean_iou']].merge(human[['size_bin','count','mean_iou']],on='size_bin',suffixes=('_model','_annotator'))
    comparison.to_csv(out/'comparison_by_size.csv',index=False)
    summary=dict(threshold=.65,min_area=0,close_px=0,tta=True,inference_mode='seeded',seed_budget=32,
                 validation_images=len(cfg['files']),predictions=len(predictions),
                 model_zero_overlap_predictions=int(predictions.best_iou.eq(0).sum()),
                 model_mean_best_iou=float(predictions.best_iou.mean()),
                 model_containment_correct_fraction=float(predictions.correct.mean()),
                 annotator_groups=len(groups),annotator_unmatched_scored_zero=human_summary['unmatched_groups'],
                 annotator_mean_group_iou=float(groups.group_iou.mean()),
                 means='Both include zero overlap / unmatched groups',
                 grouping=human_summary['group_rule'],
                 size='Model: predicted area. Annotators: mean union area when matched; present mask area when unmatched.',
                 note='Different training/validation populations and matching conventions; descriptive comparison, not a strict ceiling')
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11})
    fig,ax=plt.subplots(figsize=(16,7.5),facecolor='#f8fafc')
    ax.set_facecolor('#f8fafc')
    x=np.arange(len(model))
    bars=ax.bar(x,counts.total,width=.76,color=['#24956a' if b else '#d65a55' for b in counts.green],alpha=.86)
    for bar,row in zip(bars,model.itertuples()):
        if row.count:
            ax.annotate(f'{row.mean_iou:.3f}',(bar.get_x()+bar.get_width()/2,bar.get_height()),
                        xytext=(0,6),textcoords='offset points',ha='center',fontsize=10,color='#16324f')
    ax.set(ylabel='Number of predicted instances',ylim=(0,counts.total.max()*1.28))
    ax.set_xticks(x,model.size_bin,rotation=35,ha='right')
    ax.set_xlabel('Filament area (pixels)')
    ax.grid(axis='y',color='#dbe3ea',alpha=.75)
    ax.set_axisbelow(True)
    ax.spines[['top']].set_visible(False)
    other=ax.twinx()
    other.set(ylabel='Mean IoU',ylim=(0,1))
    other.spines[['top']].set_visible(False)
    model_line,=other.plot(x,model.mean_iou,color='#193d72',marker='o',ms=4,lw=2,label='Model mean IoU')
    human_line,=other.plot(x,human.mean_iou,color='#d97d13',marker='D',ms=5,lw=2.3,
                          label='Annotator mean IoU (misses = 0)')
    for i,row in enumerate(human.itertuples()):
        if row.count:
            other.annotate(f'{row.mean_iou:.3f}',(i,row.mean_iou),xytext=(0,9 if row.mean_iou<.06 else -18),
                           textcoords='offset points',ha='center',color='#a65300',fontsize=9,
                           bbox=dict(facecolor='#f8fafc',edgecolor='none',pad=.7,alpha=.85))
    legend=[Patch(color='#24956a',label='Majority meet 50% overlap rule'),
            Patch(color='#d65a55',label='Majority fail overlap rule / tied'),model_line,human_line]
    fig.legend(handles=legend,loc='upper center',bbox_to_anchor=(.5,.845),ncol=2,frameon=False,fontsize=10)
    fig.suptitle('Prediction sizes at threshold 0.65 versus annotator IoU',x=.075,y=.97,
                 ha='left',fontsize=22,fontweight='bold',color='#16324f')
    fig.text(.075,.90,f'{len(predictions):,} predictions across 106 validation images · No size cutoff · No closing · Actual pipeline three-view TTA',
             color='#516478',fontsize=12)
    fig.text(.075,.025,'Bars = prediction counts (left axis); labels above bars = model IoU. Lines = mean IoU (right axis); orange labels = annotator IoU. Both means include zeros.\n'
             'Human: 3,875 training comparison groups, including 1,204 unmatched groups scored zero. Many-to-one fragments are combined before IoU.\n'
             'Sizes: predicted area for model; mean annotator union areas for matched groups, present-mask area for unmatched groups. Different populations/matching; not a strict ceiling.',
             fontsize=9,color='#516478')
    fig.subplots_adjust(left=.075,right=.925,top=.74,bottom=.25)
    fig.savefig(out/'prediction_sizes_threshold065_annotator_overlay.png',dpi=180)
    fig.savefig(out/'prediction_sizes_threshold065_annotator_overlay.svg')
    plt.close(fig)
    print(json.dumps(summary,indent=2),flush=True)
    print(comparison.to_string(index=False),flush=True)


if __name__=='__main__':
    main()
