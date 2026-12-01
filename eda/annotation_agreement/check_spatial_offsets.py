"""Test whether one global translation explains the 30 lowest-IoU image pairs.

Coarse 4-pixel search within +/-32 native pixels, then exact integer refinement
within +/-3 pixels of that candidate (clipped to the search range). Diagnostic,
not a registration correction or an exhaustive search over transformations.
"""
from pathlib import Path
import json
from collections import defaultdict
import cv2
import numpy as np
import pandas as pd
from pycocotools import mask as mu

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
source=ROOT/'MAGFiLO_1.0_Kaggle_2026/train/MAGFiLO_1.0_Annotations_kaggle2026_train.json'
coco=json.loads(source.read_text())
ds={str(d['id']):d for d in coco['images']}
anns=defaultdict(list)
for ann in coco['annotations']:
    anns[str(ann['image_id'])].append(ann)
def mask(did):
    d=ds[did]
    return mu.decode(mu.merge([mu.merge(mu.frPyObjects(a['segmentation'],d['height'],d['width'])) for a in anns[did]])).astype(bool)

pairs=pd.read_csv(OUT/'pairs.csv')
rows=[]
for _,p in pairs.sort_values('iou').drop_duplicates('file').head(30).iterrows():
    a,b=mask(p.drawing_a),mask(p.drawing_b)
    ac=cv2.resize(a.astype('float32'),(512,512),interpolation=cv2.INTER_AREA)
    bc=cv2.resize(b.astype('float32'),(512,512),interpolation=cv2.INTER_AREA)
    corr=cv2.matchTemplate(np.pad(ac,8),bc,cv2.TM_CCORR)
    _,_,_,loc=cv2.minMaxLoc(corr)
    dx0,dy0=(loc[0]-8)*4,(loc[1]-8)*4
    best=(int(p.intersection),0,0)
    for dy in range(max(-32,dy0-3),min(32,dy0+3)+1):
        for dx in range(max(-32,dx0-3),min(32,dx0+3)+1):
            ay=slice(max(0,dy),min(2048,2048+dy));by=slice(max(0,-dy),min(2048,2048-dy))
            ax=slice(max(0,dx),min(2048,2048+dx));bx=slice(max(0,-dx),min(2048,2048-dx))
            inter=int(np.count_nonzero(a[ay,ax]&b[by,bx]))
            if inter>best[0]:
                best=(inter,dx,dy)
    # Shifted pixels outside the image remain in the denominator (no free removal).
    after=best[0]/(p.area_a+p.area_b-best[0])
    rows.append(dict(file=p.file,drawing_a=p.drawing_a,drawing_b=p.drawing_b,
                     before_iou=p.iou,translated_iou=after,gain=after-p.iou,dx=best[1],dy=best[2]))
pd.DataFrame(rows).to_csv(OUT/'offset_check_worst30.csv',index=False)
print(pd.DataFrame(rows).describe().to_string())
