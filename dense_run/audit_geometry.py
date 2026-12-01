"""Window geometry audit; annotation masks only measure already selected windows."""
import json,sys
sys.path.insert(0,str(__import__('pathlib').Path(__file__).resolve().parent))
import evaluate_frozen as e
import cv2,numpy as np,pandas as pd
rows=[];groups=[];pairs=[]
sel=json.loads((e.OUT/'selected_selector.json').read_text())
for part in ['tune','test']:
 for name in e.SPLIT[part]:
  meta=e.OUT/'probabilities'/f'baseline__{name}.json'
  if not meta.exists():continue
  image=e.NS['load_gray'](e.IMAGES/name)
  ev,_,_=e.NS['candidate_regions'](image,sel)
  initial=e.load_prob('grid',name)
  lab,stats=e.NS['group_evidence'](ev|(initial>=.25),8)
  extra=[(r['y'],r['x']) for r in json.loads(meta.read_text())['events']]
  base=[c for c in e.NS['grid_coords'](image.shape) if ev[c[0]:c[0]+256,c[1]:c[1]+256].any()]
  support=np.zeros_like(ev);center=np.zeros_like(ev);basecov=np.zeros_like(ev)
  for y,x in base:basecov[y:y+256,x:x+256]=True
  for y,x in extra:support[y:y+256,x:x+256]=True;center[y+64:y+192,x+64:x+192]=True
  for did,gt in e.truth(name):
   touched={}
   for j,m in enumerate(gt):
    ys,xs=np.nonzero(m);span=int(max(np.ptp(ys)+1,np.ptp(xs)+1))
    ids,cs=np.unique(lab[m],return_counts=True)
    for ident,c in zip(ids,cs):
     if ident and c>=max(1,.05*m.sum()):touched[ident]=touched.get(ident,0)+1
    single=max([int(m[y:y+256,x:x+256].sum()) for y,x in base+extra] or [0])/m.sum()
    single512=max([int(m[y:y+512,x:x+512].sum()) for y in e.starts(image.shape[0],512,256) for x in e.starts(image.shape[1],512,256)] or [0])/m.sum()
    rows.append(dict(split=part,file=name,drawing=did,instance=j,span=span,large=span>256,
      evidence_fraction=float(ev[m].mean()),base_coverage=float(basecov[m].mean()),extra_coverage=float(support[m].mean()),
      extra_center_coverage=float(center[m].mean()),best_single_256_fraction=float(single),best_single_512_fraction=float(single512),
      scheduled_views_touching=sum(m[y:y+256,x:x+256].any() for y,x in extra)))
   for ident,count in touched.items():
    x,y,w,h,area=stats[ident]
    groups.append(dict(split=part,file=name,drawing=did,group=int(ident),annotations_touched=count,group_span=int(max(w,h)),group_area=int(area),views=sum(r['group']==ident for r in json.loads(meta.read_text())['events'])))
  gt=e.truth(name)
  if len(gt)>1:
   unions=[np.logical_or.reduce(m) for _,m in gt]
   for i in range(len(gt)):
    for j in range(i+1,len(gt)):
     a,b=unions[i],unions[j]
     pairs.append(dict(split=part,file=name,drawing_a=gt[i][0],drawing_b=gt[j][0],pixel_iou=(a&b).sum()/(a|b).sum()))
  print('geometry',part,name,flush=True)
pd.DataFrame(rows).to_csv(e.OUT/'window_geometry_per_instance.csv',index=False)
pd.DataFrame(groups).to_csv(e.OUT/'candidate_group_audit.csv',index=False)
pd.DataFrame(pairs).to_csv(e.OUT/'interannotator_union_agreement.csv',index=False)
