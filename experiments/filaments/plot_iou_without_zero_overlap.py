"""Conditional IoU diagnostic: exclude zero-overlap predictions from bar means.

Counts/colors stay unchanged so this isolates the effect on IoU averages.
This is a ground-truth-conditioned diagnostic, not a deployable filter or PQ.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.filaments.plot_size_iou_cutoffs import EDGES,render


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,required=True)
    args=p.parse_args()
    source=args.results/'postprocessing_tuning'/'size_iou_cutoff_comparison'
    out=source/'excluding_zero_overlap'
    out.mkdir(exist_ok=True)
    predictions=pd.read_csv(source/'per_prediction_iou.csv')
    summaries=json.loads((source/'summary.json').read_text())
    tables={}
    comparisons=[]
    totals=[]
    for variant in ('raw','cutoff_475','cutoff_250'):
        table=pd.read_csv(source/f'{variant}_size_bins.csv')
        selected=predictions[predictions.variant==variant]
        assert np.array_equal(selected.best_iou.gt(0),selected.overlap_pixels.gt(0))
        for i,(lower,upper) in enumerate(zip(EDGES[:-1],EDGES[1:])):
            group=selected[(selected.area_pixels>=lower)&(selected.area_pixels<upper)]
            nonzero=group[group.best_iou>0]
            before=float(group.best_iou.mean()) if len(group) else None
            after=float(nonzero.best_iou.mean()) if len(nonzero) else None
            comparisons.append(dict(variant=variant,size_bin=table.loc[i,'size_bin'],
                                    all_predictions=len(group),overlapping_predictions=len(nonzero),
                                    excluded_zero_overlap=len(group)-len(nonzero),
                                    original_mean_iou=before,nonzero_mean_iou=after,
                                    iou_change=after-before if after is not None else None))
            table.loc[i,'mean_best_iou']=after
        tables[variant]=table
        nonzero=selected[selected.best_iou>0]
        totals.append(dict(variant=variant,all_predictions=len(selected),
                           overlapping_predictions=len(nonzero),excluded_zero_overlap=len(selected)-len(nonzero),
                           original_mean_iou=float(selected.best_iou.mean()),
                           nonzero_mean_iou=float(nonzero.best_iou.mean())))
    pd.DataFrame(comparisons).to_csv(out/'per_bin_iou_comparison.csv',index=False)
    (out/'overall_iou_comparison.json').write_text(json.dumps(totals,indent=2))
    note='Bar labels = mean best-match IoU ONLY for predictions with nonzero GT overlap. Counts/colors still include all predictions; — = undefined.'
    render(tables,summaries,out,['cutoff_250'],'cutoff_250_nonzero_iou',iou_note=note)
    render(tables,summaries,out,['raw','cutoff_475','cutoff_250'],'all_cutoffs_nonzero_iou',iou_note=note)
    print(json.dumps(totals,indent=2))
    print(pd.DataFrame(comparisons).query('variant == "cutoff_250" and all_predictions > 0').to_string(index=False))


if __name__=='__main__':
    main()
