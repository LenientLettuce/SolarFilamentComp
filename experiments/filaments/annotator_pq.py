"""Pairwise annotator PQ with original instances and fragment-grouped diagnostic."""
import argparse
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.annotation_policy import rle
from pipeline.data import load_coco
from pipeline.evaluate import score_drawing


def pooled(table):
    tp,fp,fn=(int(table[k].sum()) for k in ('tp','fp','fn'))
    iou=float(table.sum_iou.sum())
    denominator=tp+.5*fp+.5*fn
    return dict(pq=iou/denominator if denominator else 1.,
                sq=iou/tp if tp else 0.,rq=tp/denominator if denominator else 1.,
                tp=tp,fp=fp,fn=fn,sum_matched_iou=iou)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,required=True)
    args=p.parse_args()
    root=args.results
    out=root/'annotator_pq'
    out.mkdir(exist_ok=True)
    repo=Path(__file__).resolve().parents[1]
    split=json.loads((repo/'Current_Best_Model/audit/checkpoint_metadata.json').read_text())['split']
    training=set(split['train'])
    validation=set(split['val'])
    coco=load_coco()
    drawings,anns=defaultdict(list),defaultdict(list)
    for d in coco['images']:
        drawings[d['file_name']].append(d)
    for a in coco['annotations']:
        anns[str(a['image_id'])].append(a)
    rows=[]
    for name,ds in sorted(drawings.items()):
        if len(ds)<2:
            continue
        rasters={str(d['id']):[rle(a,d['height'],d['width']) for a in anns[str(d['id'])]] for d in ds}
        for a,b in combinations(ds,2):
            result=score_drawing(rasters[str(a['id'])],rasters[str(b['id'])])
            values=dict(tp=result['tp'],fp=result['fp'],fn=result['fn'],sum_iou=sum(result['ious']))
            denom=values['tp']+.5*values['fp']+.5*values['fn']
            rows.append(dict(file_name=name,drawing_a=str(a['id']),drawing_b=str(b['id']),
                             split='train' if name in training else 'val' if name in validation else 'other',
                             pq=values['sum_iou']/denom if denom else 1.,**values))
    table=pd.DataFrame(rows)
    table.to_csv(out/'strict_per_drawing_pair.csv',index=False)
    grouped=pd.read_csv(root/'annotator_size_comparison_including_misses/training_annotator_groups.csv')
    grouped_rows=[]
    for (name,da,db),g in grouped.groupby(['file','drawing_a','drawing_b']):
        matched=g.n_a.gt(0)&g.n_b.gt(0)&g.group_iou.gt(.5)
        tp=int(matched.sum())
        grouped_rows.append(dict(file_name=name,drawing_a=da,drawing_b=db,
                                 tp=tp,fp=int(g.n_b.gt(0).sum())-tp,
                                 fn=int(g.n_a.gt(0).sum())-tp,
                                 sum_iou=float(g.loc[matched,'group_iou'].sum())))
    grouped_table=pd.DataFrame(grouped_rows)
    grouped_table.to_csv(out/'fragment_grouped_training_per_pair.csv',index=False)
    result={}
    for name,part in [('training',table[table.split=='train']),('validation',table[table.split=='val']),('all_labeled',table)]:
        result[name]=dict(files=int(part.file_name.nunique()),drawing_pairs=len(part),
                          strict_instance_pq=pooled(part),mean_pair_pq=float(part.pq.mean()))
    assert len(grouped_table)==result['training']['drawing_pairs']
    result['training']['fragment_grouped_pq']=pooled(grouped_table)
    result['definitions']=dict(strict='Original individual filament instances; one-to-one matches require IoU > 0.5; all unmatched instances count as FP/FN.',
                               fragment_grouped='Diagnostic: union fragments per side within notebook correspondence groups; each side-union is one instance; IoU > 0.5 required; unmatched groups count as FP/FN.',
                               pooling='Sum TP, FP, FN and matched IoUs over each unordered pair of drawings, once per pair. No model predictions or area cutoffs.',
                               note='Fragment grouping changes instance definitions and is not the competition-standard instance PQ.')
    (out/'summary.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
