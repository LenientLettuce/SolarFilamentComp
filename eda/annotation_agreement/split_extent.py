"""Separate extent disagreement from splitting in matched one-to-many groups."""
from pathlib import Path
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
g=pd.read_csv(OUT/'filament_groups.csv')
s=g[g.type=='split_merge'].copy()
s['whole_area']=np.where(s.n_a==1,s.area_a,s.area_b)
s['fragment_area']=np.where(s.n_a==1,s.area_b,s.area_a)
s['whole_coverage']=s.intersection/s.whole_area
s['fragment_coverage']=s.intersection/s.fragment_area
s['whole_to_frag_area']=s.whole_area/s.fragment_area
s.to_csv(OUT/'split_extent_diagnostics.csv',index=False)
coco=json.loads((ROOT/'MAGFiLO_1.0_Kaggle_2026/train/MAGFiLO_1.0_Annotations_kaggle2026_train.json').read_text())
anns={a['id']:a for a in coco['annotations']}
selected=pd.concat([s.sort_values('whole_to_frag_area',ascending=False).head(1),
    s[(s.whole_coverage>=.7)&(s.fragment_coverage>=.7)].sort_values('gain_over_best_single',ascending=False).head(1)])
fig,axes=plt.subplots(2,3,figsize=(12,8))
for axrow,(_,r) in zip(axes,selected.iterrows()):
    masks=[]
    for side in ['a','b']:
        rr=[mu.merge(mu.frPyObjects(anns[aid]['segmentation'],2048,2048)) for aid in json.loads(r[f'annotation_ids_{side}'])]
        masks.append(mu.decode(mu.merge(rr)).astype(bool))
    whole,frags=masks if r.n_a==1 else masks[::-1]
    y,x=np.nonzero(whole|frags);size=min(2048,max(180,int(max(np.ptp(x),np.ptp(y)))+80))
    x0=int(np.clip((x.min()+x.max()-size)/2,0,2048-size));y0=int(np.clip((y.min()+y.max()-size)/2,0,2048-size))
    sl=np.s_[y0:y0+size,x0:x0+size]
    gray=cv2.imread(str(ROOT/'MAGFiLO_1.0_Kaggle_2026/train/train_images'/r.file),0)[sl]
    whole,frags=whole[sl],frags[sl]
    for ax in axrow:ax.imshow(gray,cmap='gray',vmin=0,vmax=255);ax.axis('off')
    for ax,m,color in [(axrow[0],whole,'cyan'),(axrow[1],frags,'#ff4bd0')]:
        for contour in cv2.findContours(m.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
            q=contour[:,0,:];ax.plot(q[:,0],q[:,1],color=color,lw=1.3)
    rgba=np.zeros((*whole.shape,4));rgba[whole&~frags]=[0,.85,1,.75]
    rgba[frags&~whole]=[1,.2,.75,.75];rgba[whole&frags]=[1,.85,0,.8]
    axrow[2].imshow(rgba)
    axrow[0].set_title(f'Single large annotation\n{r.whole_to_frag_area:.2f}x fragments area')
    axrow[1].set_title(f'{max(r.n_a,r.n_b)} fragments\n{r.fragment_coverage:.1%} inside large annotation')
    axrow[2].set_title(f'Fragments cover {r.whole_coverage:.1%} of large mask\nGrouped IoU {r.group_iou:.3f}')
    axrow[0].text(0,-.05,r.file,transform=axrow[0].transAxes,fontsize=8)
fig.tight_layout();fig.savefig(OUT/'split_extent_examples.png',dpi=160)
plt.close(fig)
print(s[['whole_coverage','fragment_coverage','whole_to_frag_area']].describe().to_string())
print('Selected examples:\n'+selected[['file','whole_coverage','fragment_coverage','whole_to_frag_area']].to_string(index=False))
