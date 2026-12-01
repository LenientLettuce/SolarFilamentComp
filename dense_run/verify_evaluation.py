"""Reference-metric parity and checkpoint immutability checks, no training."""
import sys,json,hashlib
sys.path.insert(0,str(__import__('pathlib').Path(__file__).resolve().parent))
import evaluate_frozen as e
import numpy as np, cv2
rng=np.random.default_rng(9);checks=[]
for case in range(20):
 shape=(64,64);prob=cv2.GaussianBlur(rng.random(shape).astype('float32'),(9,9),2)
 _,lab,stats,_=cv2.connectedComponentsWithStats((prob>.5).astype('uint8'),connectivity=8)
 areas=stats[:,cv2.CC_STAT_AREA]
 gt=[]
 for i in range(case%5):
  g=np.zeros(shape,'uint8');x,y=rng.integers(0,44,2);g[y:y+20,x:x+20]=1;gt.append(g.astype(bool))
 masks=[lab==i for i in range(1,len(areas))]
 a=e.NS['score_drawing']([e.NS['encode'](g) for g in gt],[e.NS['encode'](p) for p in masks])
 iou,inter,ga=e.matrix(lab,areas,gt);b=e.counts(iou,inter,areas[1:],ga,np.ones(len(areas)-1,bool))
 assert all(a[k]==b[k] for k in ['tp','fp','fn','one_to_many','many_to_one'])
 assert abs(sum(a['ious'])-b['sum_iou'])<1e-8
 checks.append(dict(case=case,reference_metric_parity=True))
# Strict PQ overlap boundary: IoU==0.5 is not a match.
g=np.zeros((8,8),bool);g[:2,:2]=1;p=g.copy();p[2:4,:2]=1
s=e.NS['score_drawing']([e.NS['encode'](g)],[e.NS['encode'](p)]);assert s['tp']==0
checks.append(dict(strict_iou_boundary=True))
# Run in eval; all parameters and buffers unchanged by native wide inputs.
m=e.model();before={k:v.clone() for k,v in m.state_dict().items()}
with e.torch.inference_mode():
 for size in [256,384,512]:
  x=e.torch.rand(1,1,size,size,device=e.DEVICE)
  with e.torch.autocast(e.DEVICE.type,dtype=e.torch.float16,enabled=e.DEVICE.type=='cuda'):y=m(x)
  assert y.shape==x.shape and e.torch.isfinite(y).all()
  checks.append(dict(native_input=size,shape_and_finiteness=True))
assert all(e.torch.equal(v,m.state_dict()[k]) for k,v in before.items())
checks.append(dict(parameters_and_bn_buffers_unchanged=True))
(e.OUT/'verification.json').write_text(json.dumps(checks,indent=2));print('passed',len(checks),'checks')
