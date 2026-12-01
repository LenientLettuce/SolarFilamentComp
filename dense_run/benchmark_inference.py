import sys,time,copy,json
sys.path.insert(0,'dense_run')
import evaluate_frozen as e
import torch
m=e.model();image=e.NS['load_gray'](e.IMAGES/e.SPLIT['tune'][0]);x=torch.stack([torch.from_numpy(image[y:y+256,z:z+256].copy()).float()/255 for y,z in [(768,768),(512,1024),(1024,512),(1024,1024)]])[:,None].to(e.DEVICE)
rows=[]
for layout in ['contiguous','channels_last']:
 for fuse in [False,True]:
  mm=copy.deepcopy(m).eval()
  if fuse:
   for mod in list(mm.modules()):
    if isinstance(mod,torch.nn.Sequential):
     for i in range(len(mod)-1):
      if isinstance(mod[i],torch.nn.Conv2d) and isinstance(mod[i+1],torch.nn.BatchNorm2d):
       mod[i]=torch.nn.utils.fuse_conv_bn_eval(mod[i],mod[i+1]);mod[i+1]=torch.nn.Identity()
  xx=x
  if layout=='channels_last':mm=mm.to(memory_format=torch.channels_last);xx=x.contiguous(memory_format=torch.channels_last)
  for batched in [False,True]:
   def forward():
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
     if batched:
      a,b,c=mm(torch.cat([xx,xx.flip(-1),xx.flip(-2)])).float().sigmoid().chunk(3);return (a+b.flip(-1)+c.flip(-2))/3
     return (mm(xx).float().sigmoid()+mm(xx.flip(-1)).float().sigmoid().flip(-1)+mm(xx.flip(-2)).float().sigmoid().flip(-2))/3
   for _ in range(3):p=forward()
   torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
   for _ in range(5):p=forward()
   torch.cuda.synchronize();elapsed=(time.perf_counter()-start)/5
   if not rows:reference=p.clone()
   rows.append(dict(layout=layout,fused_bn=fuse,batched_tta=batched,seconds_per_4_tiles=elapsed,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,max_probability_difference=float((p-reference).abs().max()),mean_probability_difference=float((p-reference).abs().mean())))
   print(rows[-1],flush=True)
  del mm
json.dump(rows,open('dense_run/inference_benchmark.json','w'),indent=2)
