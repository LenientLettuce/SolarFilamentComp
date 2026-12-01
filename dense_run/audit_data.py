"""Label and sampling audits; no model execution or updates."""
import sys,json,hashlib
sys.path.insert(0,str(__import__('pathlib').Path(__file__).resolve().parent))
import evaluate_frozen as e
import numpy as np,pandas as pd,cv2
rows=[];oracle=[];raster=[]
for part in ['tune','test']:
 for idx,name in enumerate(e.SPLIT[part]):
  truth=e.truth(name)
  for did,gt in truth:
   union=np.logical_or.reduce(gt) if gt else np.zeros((2048,2048),bool)
   n,lab,stats,_=cv2.connectedComponentsWithStats(union.astype('uint8'),connectivity=8)
   areas=stats[:,cv2.CC_STAT_AREA].astype(np.int64)
   iou,inter,ga=e.matrix(lab,areas,gt)
   oracle.append(dict(split=part,file=name,drawing=did,**e.counts(iou,inter,areas[1:],ga,np.ones(n-1,bool))))
   for j,m in enumerate(gt):
    n2,_,st,_=cv2.connectedComponentsWithStats(m.astype('uint8'),connectivity=8)
    y,x=np.nonzero(m)
    rows.append(dict(split=part,file=name,drawing=did,instance=j,area=int(m.sum()),span=int(max(np.ptp(y)+1,np.ptp(x)+1)),components=n2-1,largest_component_fraction=float(st[1:,cv2.CC_STAT_AREA].max()/m.sum())))
   d=next(d for d in e.DRAW[name] if str(d['id'])==did)
   e.NS['annotations']=e.ANNS;cvobjs=e.NS['raster_instances'](d)
   cvunion=np.logical_or.reduce([o['mask'].astype(bool) for o in cvobjs])
   tp=(union&cvunion).sum();fp=(cvunion&~union).sum();fn=(union&~cvunion).sum()
   raster.append(dict(split=part,file=name,drawing=did,coco_area=int(union.sum()),opencv_area=int(cvunion.sum()),intersection=int(tp),added=int(fp),missing=int(fn),iou=tp/(tp+fp+fn)))
  print('audit',part,idx+1,flush=True)
pd.DataFrame(rows).to_csv(e.OUT/'annotation_topology.csv',index=False)
pd.DataFrame(oracle).to_csv(e.OUT/'perfect_union_cc_oracle.csv',index=False)
pd.DataFrame(raster).to_csv(e.OUT/'rasterization_audit.csv',index=False)
# Training examples are sampled by filename, independent of model output or test labels.
sample=np.random.default_rng(42).choice(e.SPLIT['train'],min(30,len(e.SPLIT['train'])),replace=False)
sampling=[]
for name in sample:
 for d in e.DRAW[name]:
  e.NS['annotations']=e.ANNS;objs=e.NS['raster_instances'](d)
  union=np.logical_or.reduce([o['mask'].astype(bool) for o in objs])
  coords,walks=e.NS['training_coords'](objs,union)
  grids=e.NS['grid_coords'](union.shape);positive=sum(union[y:y+256,x:x+256].any() for y,x in grids)
  sampling.append(dict(file=name,drawing=d['id'],grid_tiles=len(grids),positive_grid_tiles=positive,negative_grid_tiles=len(grids)-positive,all_training_tiles=len(coords),instances=len(objs),large_instances=sum(max(o['box'][2]-o['box'][0],o['box'][3]-o['box'][1])>256 for o in objs)))
pd.DataFrame(sampling).to_csv(e.OUT/'training_sampling_audit_30_files.csv',index=False)
metadata={k:v for k,v in e.CK.items() if k!='model_state_dict'}
metadata.update(checkpoint_sha256=hashlib.sha256((e.OUT/'dense_best.pth').read_bytes()).hexdigest(),annotation_sha256=hashlib.sha256(e.ANNPATH.read_bytes()).hexdigest(),torch=e.torch.__version__,opencv=cv2.__version__,gpu=e.torch.cuda.get_device_name(0),parameters=sum(p.numel() for p in e.model().parameters()),initial_folder_contents=['dense_best.pth'])
(e.OUT/'checkpoint_audit.json').write_text(json.dumps(metadata,indent=2))
