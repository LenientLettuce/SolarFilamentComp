"""Bounded inference runtime/memory profile on real tiles, no updates."""
import sys,json,time
sys.path.insert(0,str(__import__('pathlib').Path(__file__).resolve().parent))
import evaluate_frozen as e
import torch,numpy as np,pandas as pd
m=e.model();image=e.NS['load_gray'](e.IMAGES/e.SPLIT['tune'][0]);tiles=torch.stack([torch.from_numpy(image[y:y+256,x:x+256].copy()).float()/255 for y,x in e.NS['grid_coords'](image.shape)])[:,None].to(e.DEVICE)
rows=[]
with torch.inference_mode():
 for batch in [4,8,16,32]:
  for benchmark in [False,True]:
   torch.backends.cudnn.benchmark=benchmark;x=tiles[:batch]
   def f():
    with torch.autocast('cuda',dtype=torch.float16):return (m(x).float().sigmoid()+m(x.flip(-1)).float().sigmoid().flip(-1)+m(x.flip(-2)).float().sigmoid().flip(-2))/3
   for _ in range(3):p=f()
   torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();t=time.perf_counter()
   for _ in range(5):p=f()
   torch.cuda.synchronize();elapsed=(time.perf_counter()-t)/5
   rows.append(dict(batch=batch,cudnn_benchmark=benchmark,seconds=elapsed,tiles_per_second=batch/elapsed,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20));print(rows[-1],flush=True)
 torch.backends.cudnn.benchmark=False
 for _ in range(3):m(tiles[:4])
 with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],profile_memory=True,record_shapes=False) as prof:
  with torch.autocast('cuda',dtype=torch.float16):
   for _ in range(2):m(tiles[:4])
 torch.cuda.synchronize()
 table=prof.key_averages()
 (e.OUT/'inference_profiler.txt').write_text(table.table(sort_by='self_cuda_time_total',row_limit=35))
 ops=[]
 for item in table:
  ops.append(dict(operator=item.key,calls=item.count,self_device_us=item.self_device_time_total,total_device_us=item.device_time_total,self_cpu_us=item.self_cpu_time_total,cpu_memory=item.self_cpu_memory_usage,device_memory=item.self_device_memory_usage))
 pd.DataFrame(ops).sort_values('self_device_us',ascending=False).to_csv(e.OUT/'inference_profiler.csv',index=False)
pd.DataFrame(rows).to_csv(e.OUT/'inference_batch_benchmark.csv',index=False)
