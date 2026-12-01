"""Compare 250px filtering with current postprocessing, including small-GT recall."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.data import load_coco
from pipeline.evaluate import ground_truth
from experiments.filaments.tune_tta_postprocessing import components,drawing_tables


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,required=True)
    args=parser.parse_args()
    root=args.results
    post=json.loads((root/'best_postprocess.json').read_text())
    cfg=json.loads((root/'configuration.json').read_text())
    sweep=pd.read_csv(root/'postprocessing_tuning'/'sweep.csv')
    best250=sweep[sweep.min_area==250].sort_values('pq',ascending=False).iloc[0]
    variants=[('current_475',post['threshold'],475,post['close_px']),
              ('lower_only_250',post['threshold'],250,post['close_px']),
              ('best_previously_tested_250',float(best250.threshold),250,int(best250.close_px))]
    drawings=drawing_tables(ground_truth(load_coco(),cfg['files']))
    totals={v[0]:np.zeros(4) for v in variants}
    rows=[]
    for i,(name,annotations) in enumerate(drawings.items()):
        prob=np.load(root/'probabilities'/f'{name}.npy',mmap_mode='r')
        for variant,threshold,min_area,close in variants:
            labels,all_areas=components(prob,threshold,close)
            keep=all_areas>=min_area
            areas=all_areas[keep]
            for d,drawing in enumerate(annotations):
                gt_areas=np.array([len(p) for p in drawing])
                if drawing and len(areas):
                    inter=np.stack([np.bincount(labels.ravel()[p],minlength=len(all_areas)+1)[1:][keep]
                                    for p in drawing],axis=1)
                    ious=inter/(areas[:,None]+gt_areas[None,:]-inter)
                else:
                    ious=np.zeros((len(areas),len(drawing)))
                used_p,used_g=set(),set()
                matched=[]
                for p,g in sorted(zip(*np.nonzero(ious>.5)),key=lambda pg:-ious[pg]):
                    if p not in used_p and g not in used_g:
                        used_p.add(p); used_g.add(g); matched.append(float(ious[p,g]))
                tp=len(matched)
                totals[variant]+=(tp,len(areas)-tp,len(drawing)-tp,sum(matched))
                for g,area in enumerate(gt_areas):
                    rows.append(dict(variant=variant,file_name=name,drawing_index=d,gt_instance_index=g,
                                     area_pixels=int(area),pq_matched=g in used_g))
        if (i+1)%25==0:
            print(f'{i+1}/{len(drawings)} images compared',flush=True)
    table=pd.DataFrame(rows)
    original=table[table.variant=='current_475'].set_index(['file_name','drawing_index','gt_instance_index'])
    results=[]
    for variant,threshold,area,close in variants:
        t=table[table.variant==variant]
        small=t[t.area_pixels.between(100,499)]
        tp,fp,fn,ious=totals[variant]
        indexed=t.set_index(['file_name','drawing_index','gt_instance_index'])
        recovered=indexed.pq_matched & ~original.pq_matched
        lost=~indexed.pq_matched & original.pq_matched
        results.append(dict(variant=variant,threshold=threshold,min_area=area,close_px=close,
                            pq=float(ious/(tp+.5*fp+.5*fn)),tp=int(tp),fp=int(fp),fn=int(fn),
                            instance_recall=float(tp/(tp+fn)),precision=float(tp/(tp+fp)),
                            small_gt_total=len(small),small_gt_matched=int(small.pq_matched.sum()),
                            small_gt_missed=int((~small.pq_matched).sum()),
                            small_gt_recall=float(small.pq_matched.mean()),
                            recovered_vs_475=int(recovered.sum()),lost_vs_475=int(lost.sum())))
    expected=json.loads((root/'postprocessing_tuning'/'comparison.json').read_text())['tuned']
    assert np.isclose(results[0]['pq'],expected['pq'],atol=1e-12)
    assert np.isclose(results[2]['pq'],float(best250.pq),atol=1e-12)
    out=root/'postprocessing_tuning'/'cutoff_250_comparison'
    out.mkdir(exist_ok=True)
    table.to_csv(out/'per_gt_instance_matches.csv',index=False)
    pd.DataFrame(results).to_csv(out/'comparison.csv',index=False)
    (out/'comparison.json').write_text(json.dumps(results,indent=2))
    print(json.dumps(results,indent=2),flush=True)


if __name__=='__main__':
    main()
