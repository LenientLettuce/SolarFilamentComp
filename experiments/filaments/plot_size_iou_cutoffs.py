"""Size-bin counts, mean best-instance IoU, and containment colors for cutoffs.

IoU for each prediction is its maximum IoU with any single annotated filament
from any annotator. Bin labels average this across ALL predictions, including
zeros; this diagnostic does not enforce PQ's one-to-one matching.
"""
import argparse
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from pipeline.data import load_coco
from pipeline.evaluate import ground_truth
from experiments.filaments.tune_tta_postprocessing import components,drawing_tables

EDGES=[1,10,25,50,100,200,300,400,800,1600,3200,6400,12800,np.inf]


def render(tables,summaries,out,variants,filename,iou_note=None):
    fig,axes=plt.subplots(len(variants),1,figsize=(16,6.2*len(variants)),
                          squeeze=False,facecolor='#f8fafc')
    ymax=max(float(tables[v].total.max()) for v in variants)*1.22
    for ax,variant in zip(axes[:,0],variants):
        table=tables[variant]
        info=summaries[variant]
        ax.set_facecolor('#f8fafc')
        bars=ax.bar(np.arange(len(table)),table.total,width=.78,
                    color=['#24956a' if green else '#d65a55' for green in table.green])
        for bar,row in zip(bars,table.itertuples()):
            if row.total:
                label=f'{row.mean_best_iou:.3f}' if pd.notna(row.mean_best_iou) else '—'
                ax.annotate(label,
                            (bar.get_x()+bar.get_width()/2,bar.get_height()),
                            xytext=(0,6),textcoords='offset points',ha='center',fontsize=10)
            else:
                ax.annotate('—',(bar.get_x()+bar.get_width()/2,0),
                            xytext=(0,5),textcoords='offset points',ha='center',fontsize=10,color='#718096')
        ax.set_xticks(np.arange(len(table)),table.size_bin,rotation=35,ha='right')
        ax.set(xlabel='Predicted instance area (foreground pixels)',ylabel='Number of predictions',ylim=(0,ymax))
        ax.grid(axis='y',color='#dbe3ea',alpha=.75)
        ax.set_axisbelow(True)
        ax.spines[['top','right']].set_visible(False)
        ax.set_title(f'{info["label"]}: {info["predictions"]:,} predictions · '
                     f'{info["correct_fraction"]:.1%} meet overlap rule\n'
                     f'Threshold {info["threshold"]:g}, minimum area {info["min_area"]:,} pixels, no closing',
                     loc='left',fontsize=13,pad=18)
        ax.legend(handles=[Patch(color='#24956a',label='Majority meet overlap rule'),
                           Patch(color='#d65a55',label='Majority fail overlap rule / tied')],
                  loc='upper right',frameon=False,fontsize=10)
    fig.suptitle('Prediction sizes with actual pipeline TTA',x=.075,y=.985,ha='left',
                 fontsize=23,fontweight='bold',color='#16324f')
    fig.text(.075,.025,(iou_note or 'Bar labels = mean best-match IoU across every prediction in the bin, including zero-overlap predictions; — = no predictions.')+'\n'
             'Colors use the original rule: ≥50% of predicted pixels overlap the union of annotator filament masks. '
             'IoU uses individual GT instances, with the best annotator match.\n'
             '106 validation images; component selection + 32 seed-centered crops; three-view TTA; Hann blending. '
             'These IoU means are not PQ.',fontsize=9,color='#516478')
    fig.tight_layout(rect=(.02,.09 if len(variants)==1 else .05,.99,.93 if len(variants)==1 else .96),h_pad=3.5)
    fig.savefig(out/f'{filename}.png',dpi=180)
    fig.savefig(out/f'{filename}.svg')
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,required=True)
    args=parser.parse_args()
    root=args.results
    out=root/'postprocessing_tuning'/'size_iou_cutoff_comparison'
    out.mkdir(exist_ok=True)
    cv2.setNumThreads(4)
    cfg=json.loads((root/'configuration.json').read_text())
    post=json.loads((root/'best_postprocess.json').read_text())
    assert post['threshold']==.65 and post['close_px']==0 and post['min_area']==475
    variants=[('raw',.5,0,'Before postprocessing'),
              ('cutoff_475',.65,475,'475-pixel cutoff'),
              ('cutoff_250',.65,250,'250-pixel cutoff')]
    cache=out/'per_prediction_iou.csv'
    if cache.exists():
        instances=pd.read_csv(cache)
    else:
        gt=drawing_tables(ground_truth(load_coco(),cfg['files']))
        rows=[]
        for i,name in enumerate(cfg['files']):
            prob=np.load(root/'probabilities'/f'{name}.npy',mmap_mode='r')
            targets=[pixels for drawing in gt[name] for pixels in drawing]
            gt_areas=np.array([len(pixels) for pixels in targets])
            union=np.zeros(prob.size,dtype=bool)
            for pixels in targets:
                union[pixels]=True
            for threshold in (.5,.65):
                labels,areas=components(prob,threshold,0)
                flat=labels.ravel()
                overlap=np.bincount(flat[union],minlength=len(areas)+1)[1:]
                if targets and len(areas):
                    intersections=np.stack([np.bincount(flat[pixels],minlength=len(areas)+1)[1:]
                                            for pixels in targets],axis=1)
                    ious=intersections/(areas[:,None]+gt_areas[None,:]-intersections)
                    best=ious.max(axis=1)
                else:
                    best=np.zeros(len(areas))
                for variant,t,min_area,_ in variants:
                    if t!=threshold:
                        continue
                    for index,area in enumerate(areas):
                        if area>=max(1,min_area):
                            rows.append(dict(variant=variant,file_name=name,instance_id=index+1,
                                             area_pixels=int(area),best_iou=float(best[index]),
                                             overlap_pixels=int(overlap[index]),
                                             correct=bool(overlap[index]*2>=area)))
            if (i+1)%25==0:
                print(f'IoU calculated for {i+1}/{len(cfg["files"])} images',flush=True)
        instances=pd.DataFrame(rows)
        instances.to_csv(cache,index=False)
    assert instances.best_iou.between(0,1).all()
    tables,summaries={},{}
    for variant,threshold,area,label in variants:
        selected=instances[instances.variant==variant]
        rows=[]
        for lower,upper in zip(EDGES[:-1],EDGES[1:]):
            group=selected[(selected.area_pixels>=lower)&(selected.area_pixels<upper)]
            correct=int(group.correct.sum())
            total=len(group)
            rows.append(dict(size_bin=f'{int(lower):,}–{int(upper)-1:,}' if np.isfinite(upper) else f'{int(lower):,}+',
                             total=total,correct=correct,incorrect=total-correct,
                             correct_fraction=correct/total if total else None,
                             mean_best_iou=float(group.best_iou.mean()) if total else None,
                             green=correct*2>total))
        tables[variant]=pd.DataFrame(rows)
        assert sum(r['total'] for r in rows)==len(selected)
        tables[variant].to_csv(out/f'{variant}_size_bins.csv',index=False)
        summaries[variant]=dict(label=label,threshold=threshold,min_area=area,
                                predictions=len(selected),correct=int(selected.correct.sum()),
                                correct_fraction=float(selected.correct.mean()),
                                mean_best_iou=float(selected.best_iou.mean()))
    # Verify the revised plots preserve the previously validated predictions.
    original=json.loads((root/'summary.json').read_text())
    tuned=json.loads((root/'postprocessing_tuning'/'comparison.json').read_text())
    assert summaries['raw']['predictions']==original['predictions']
    assert summaries['raw']['correct']==original['correct']
    assert summaries['cutoff_475']['predictions']==tuned['tuned_predictions']
    assert np.isclose(summaries['cutoff_475']['correct_fraction'],tuned['tuned_containment_correct_fraction'])
    (out/'summary.json').write_text(json.dumps(summaries,indent=2))
    details=dict(iou='Mean, across all predictions in a bin, of each prediction\'s best IoU with any individual annotated filament; includes zeros',
                 colors='Majority containment correctness, ≥50% of predicted pixels overlap the union of GT filament masks',
                 bins='100–199, 200–299, 300–399 replace the old 100–199 and 200–399 bins',
                 cutoff_250='Only area cutoff changed from 475 to 250; threshold 0.65 and closing 0 retained')
    (out/'definitions.json').write_text(json.dumps(details,indent=2))
    render(tables,summaries,out,['raw','cutoff_475'],'raw_vs_475_iou')
    render(tables,summaries,out,['cutoff_250'],'cutoff_250_iou')
    render(tables,summaries,out,['raw','cutoff_475','cutoff_250'],'all_cutoffs_iou')
    print(json.dumps(summaries,indent=2),flush=True)


if __name__=='__main__':
    main()
