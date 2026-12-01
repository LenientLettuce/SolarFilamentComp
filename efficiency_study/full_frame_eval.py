"""Fixed-threshold full-frame check on all 11 selected held-out files.

Uses the real seeded crop planner, three-view TTA, Hann stitching, original
validation targets and instance PQ. No tuning on this small validation subset.
"""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import cv2
import torch
from pycocotools import mask as mu
from variants import CONFIGS,make_model
from pipeline.data import TRAIN_IMAGES,load_gray,load_coco,annotations_by_drawing,drawings_by_file
from pipeline.cache import rasterize_segmentation
from pipeline.evaluate import encode,score
from pipeline.predict import predict_probability,inference_tile_coords

HERE=Path(__file__).resolve().parent


def main():
    p=argparse.ArgumentParser();p.add_argument('--variant',choices=CONFIGS,required=True);args=p.parse_args()
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=False
    m=json.loads((HERE/'data_manifest.json').read_text())
    checkpoint=torch.load(HERE/'results'/(args.variant+'.experimental.pth'),weights_only=True,map_location='cpu')
    model=make_model(args.variant).cuda().to(memory_format=torch.channels_last)
    model.load_state_dict(checkpoint['state_dict']);model.eval()
    coco=load_coco();anns=annotations_by_drawing(coco);drawings=drawings_by_file(coco)
    predictions={};gt={};rows=[];counts=np.zeros(4,dtype=np.int64)
    for name in m['selected_files']['val']:
        image=load_gray(TRAIN_IMAGES/name)
        start=time.perf_counter();coords=inference_tile_coords(image);planning=time.perf_counter()-start
        torch.cuda.synchronize();start=time.perf_counter()
        prob=predict_probability(model,image,'cuda',batch_size=4,tta=True)
        torch.cuda.synchronize();seconds=time.perf_counter()-start
        # Same 8-connected components / no area filter as production, encode
        # one full-frame mask at a time rather than retaining all dense masks.
        count,labels,stats,_=cv2.connectedComponentsWithStats((prob>=.5).astype(np.uint8),connectivity=8)
        predictions[name]=[encode(labels==i) for i in range(1,count)]
        gt[name]=[[encode(rasterize_segmentation(a['segmentation'],*image.shape)) for a in anns.get(d,[])]
                  for d in drawings[name]]
        pred=prob>=.5;dices=[]
        for drawing in gt[name]:
            target=mu.decode(mu.merge(drawing)).astype(bool) if drawing else np.zeros_like(pred)
            tp=int(np.count_nonzero(pred & target));fp=int(np.count_nonzero(pred & ~target))
            fn=int(np.count_nonzero(~pred & target));tn=pred.size-tp-fp-fn
            counts+=np.array([tp,fp,fn,tn]);dices.append((2*tp+1e-7)/(2*tp+fp+fn+1e-7))
        row=dict(file=name,selected_tiles=len(coords),planning_seconds=planning,
                 inference_including_planning_seconds=seconds,mean_drawing_dice=float(np.mean(dices)))
        file_score=score({name:predictions[name]},{name:gt[name]});file_score.pop('matched_ious')
        row['pq_metrics']=file_score
        rows.append(row);print(json.dumps(row),flush=True)
    tp,fp,fn,tn=map(int,counts)
    metrics=score(predictions,gt);metrics.pop('matched_ious')
    result=dict(variant=args.variant,threshold=.5,tta=True,seed_budget=32,stride=256,batch=4,cudnn_benchmark=False,
                file_count=len(rows),files=rows,pq_metrics=metrics,
                pixel_metrics=dict(dice=2*tp/max(2*tp+fp+fn,1),iou=tp/max(tp+fp+fn,1),
                   precision=tp/max(tp+fp,1),recall=tp/max(tp+fn,1),fpr=fp/max(fp+tn,1)),
                mean_file_dice=float(np.mean([r['mean_drawing_dice'] for r in rows])))
    (HERE/'results'/(args.variant+'.frames.json')).write_text(json.dumps(result,indent=2))
    print(json.dumps({k:result[k] for k in ('variant','pq_metrics','pixel_metrics','mean_file_dice')},indent=2),flush=True)


if __name__=='__main__':main()
