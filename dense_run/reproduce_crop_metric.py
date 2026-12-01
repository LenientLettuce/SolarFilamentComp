"""Reproduce saved crop metric and compare seen/unseen files. Eval only."""
import sys,json,time
sys.path.insert(0,str(__import__('pathlib').Path(__file__).resolve().parent))
import evaluate_frozen as e
import pandas as pd,numpy as np
rows=[];m=e.model()
train=np.random.default_rng(42).choice(e.SPLIT['train'],30,replace=False).tolist()
for part,names in [('train_sample30',train),('tune',e.SPLIT['tune'])]:
 for i,name in enumerate(names):
  image=e.NS['load_gray'](e.IMAGES/name);coords=e.NS['grid_coords'](image.shape)
  p,_=e.predict(m,image,coords,tta=False)
  for d in e.DRAW[name]:
   did=str(d['id']);e.NS['annotations']=e.ANNS
   objs=e.NS['raster_instances'](d);cvunion=np.logical_or.reduce([o['mask'].astype(bool) for o in objs])
   cocomasks=next(masks for drawing,masks in e.truth(name) if drawing==did);cocounion=np.logical_or.reduce(cocomasks)
   for raster,target in [('opencv',cvunion),('coco',cocounion)]:
    for subset in ['positive_grid','all_grid']:
     selected=np.zeros(image.shape,bool)
     for y,x in coords:
      if subset=='all_grid' or cvunion[y:y+256,x:x+256].any():selected[y:y+256,x:x+256]=True
     pred=p>=.5
     tp=np.count_nonzero(pred&target&selected);fp=np.count_nonzero(pred&~target&selected);fn=np.count_nonzero(~pred&target&selected);tn=int(selected.sum())-tp-fp-fn
     rows.append(dict(split=part,file=name,drawing=did,raster=raster,subset=subset,tp=tp,fp=fp,fn=fn,tn=tn))
  print('cropcheck',part,i+1,len(names),flush=True)
df=pd.DataFrame(rows);df.to_csv(e.OUT/'crop_metric_reproduction_detail.csv',index=False)
summary=df.groupby(['split','raster','subset'])[['tp','fp','fn','tn']].sum().reset_index()
for i,r in summary.iterrows():
 summary.loc[i,'iou']=r.tp/(r.tp+r.fp+r.fn);summary.loc[i,'precision']=r.tp/(r.tp+r.fp);summary.loc[i,'recall']=r.tp/(r.tp+r.fn);summary.loc[i,'fpr']=r.fp/(r.fp+r.tn)
summary.to_csv(e.OUT/'crop_metric_reproduction.csv',index=False)
print(summary.to_string(index=False))
