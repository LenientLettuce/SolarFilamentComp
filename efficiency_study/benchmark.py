"""Real-cache, resident-input GPU microbenchmark with isolated process results.

Includes AMP, channels-last and fused Adam. Excludes data decode/H2D in compute
timings; measures loader separately. Warmups and profiling excluded from timings.
"""
import argparse
import json
import math
import platform
import statistics
import sys
import time
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader
from variants import CONFIGS, make_model
from pipeline.cache import CachedFilamentTileDataset
from pipeline.models import ModelWithLoss, UNet3PlusLoss

HERE = Path(__file__).resolve().parent


def main():
    process_start=time.perf_counter()
    p = argparse.ArgumentParser()
    p.add_argument('--variant',choices=CONFIGS,required=True)
    p.add_argument('--compile',action='store_true')
    p.add_argument('--profile',action='store_true')
    p.add_argument('--batch',type=int,default=2)
    p.add_argument('--steps',type=int,default=15)
    p.add_argument('--warmup',type=int,default=8)
    p.add_argument('--repeat',type=int,default=3)
    p.add_argument('--tag',default='')
    p.add_argument('--layout',choices=['nhwc','nchw'],default='nhwc')
    args = p.parse_args()
    print('Loading real cached tiles',flush=True)
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark=True
    memory_format=torch.channels_last if args.layout=='nhwc' else torch.contiguous_format
    manifest=json.loads((HERE/'data_manifest.json').read_text())
    ds=CachedFilamentTileDataset(manifest['cache'],manifest['sample_ids']['train'])
    loader=DataLoader(ds,batch_size=args.batch,num_workers=0,pin_memory=True)
    host=[]
    begin=time.perf_counter()
    for i,b in enumerate(loader):
        host.append(b)
        if i==31: break
    load_seconds=time.perf_counter()-begin
    batches=[(x.cuda().contiguous(memory_format=memory_format),y.cuda()) for x,y in host[:8]]
    ds.close()
    print('Constructing model and checking gradients',flush=True)
    torch.manual_seed(42)
    model=make_model(args.variant).cuda().to(memory_format=memory_format)
    objective=UNet3PlusLoss()
    opt=torch.optim.Adam(model.parameters(),lr=1e-4,fused=True)
    scaler=torch.amp.GradScaler('cuda')
    training=ModelWithLoss(model,objective)
    if args.compile: training=torch.compile(training,mode='default')
    suffix=args.variant+('_compiled' if args.compile else '_eager')+('_nchw' if args.layout=='nchw' else '')+args.tag
    out=HERE/'results'; out.mkdir(exist_ok=True)
    # Exact analytical Conv2d MAC count, one input tile, includes side heads in train.
    convs=[]
    hooks=[]
    def count(name):
        def f(module,inputs,output):
            b,c,h,w=output.shape
            convs.append(dict(name=name,macs_per_tile=c*h*w*(module.in_channels//module.groups)*math.prod(module.kernel_size),
                              output_shape=list(output.shape)))
        return f
    for name,module in model.named_modules():
        if isinstance(module,nn.Conv2d): hooks.append(module.register_forward_hook(count(name)))
    model.train()
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16): model(batches[0][0])
    for h in hooks:h.remove()
    # Check all heads/gradients before timing, outside compiled graph.
    x,y=batches[0]
    with torch.autocast('cuda',dtype=torch.float16):
        outputs=model(x); loss=objective(outputs,y)
    assert len(outputs)==5 and all(o.shape==y.shape for o in outputs)
    loss.backward()
    assert math.isfinite(loss.item())
    assert all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in model.parameters())
    opt.zero_grad(set_to_none=True)
    del loss,outputs

    counter=0
    preflight_seconds=time.perf_counter()-process_start
    def step():
        nonlocal counter
        x,y=batches[counter%len(batches)];counter+=1
        opt.zero_grad(set_to_none=True)
        if args.compile: torch.compiler.cudagraph_mark_step_begin()
        with torch.autocast('cuda',dtype=torch.float16): loss,_=training(x,y)
        scaler.scale(loss).backward();scaler.step(opt);scaler.update()

    start=time.perf_counter()
    print('Training warmup',flush=True)
    for _ in range(args.warmup):step()
    torch.cuda.synchronize()
    setup_seconds=time.perf_counter()-start
    torch.cuda.reset_peak_memory_stats()
    train_times=[]
    scale_before=scaler.get_scale()
    print('Timing training',flush=True)
    for repeat in range(args.repeat):
        torch.cuda.synchronize();begin=time.perf_counter()
        for _ in range(args.steps):step()
        torch.cuda.synchronize()
        train_times.append((time.perf_counter()-begin)*1000/args.steps)
    train_memory=dict(allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                      reserved_gib=torch.cuda.max_memory_reserved()/2**30)
    scale_after=scaler.get_scale()
    # Separate eval path: no gradients/optimizer resident. Compiled eval explicitly compiled.
    del training,opt,scaler
    for param in model.parameters():param.grad=None
    torch.cuda.empty_cache()
    model.eval()
    inference=torch.compile(model,mode='default') if args.compile else model
    def infer(tta=False):
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
            if args.compile:torch.compiler.cudagraph_mark_step_begin()
            z=inference(x).float().sigmoid()
            if tta:
                z=z+inference(x.flip(-1)).float().sigmoid().flip(-1)
                z=z+inference(x.flip(-2)).float().sigmoid().flip(-2)
                z=z/3
            return z
    inference_times={}
    print('Timing inference',flush=True)
    for tta in (False,True):
        for _ in range(args.warmup):infer(tta)
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        measurements=[]
        for _ in range(args.repeat):
            torch.cuda.synchronize();begin=time.perf_counter()
            for _ in range(args.steps):infer(tta)
            torch.cuda.synchronize()
            measurements.append((time.perf_counter()-begin)*1000/args.steps)
        inference_times['tta' if tta else 'single']=dict(ms=measurements,
            median_ms=statistics.median(measurements),peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30)
        assert torch.isfinite(infer(tta)).all().item(), 'Nonfinite predictions after training benchmark'
    result=dict(variant=args.variant,config=CONFIGS[args.variant],compiled=args.compile,
        batch=args.batch,steps=args.steps,repeat=args.repeat,warmup=args.warmup,
        gpu=torch.cuda.get_device_name(),torch=torch.__version__,python=sys.version,
        platform=platform.platform(),precision='FP16 AMP; FP32 loss',layout=args.layout,
        optimizer='fused Adam',data_manifest=str(HERE/'data_manifest.json'),
        resident_input_batches=len(batches),loader_batches=len(host),loader_seconds=load_seconds,
        setup_seconds=setup_seconds,preflight_seconds=preflight_seconds,
        total_benchmark_seconds=time.perf_counter()-process_start,
        parameters=sum(p.numel() for p in model.parameters()),
        forward_conv_gmac_per_tile=sum(c['macs_per_tile'] for c in convs)/1e9,convolutions=convs,
        training_ms=train_times,training_median_ms=statistics.median(train_times),
        training_tiles_per_second=args.batch*1000/statistics.median(train_times),
        training_memory=train_memory,inference=inference_times,finite_gradients=True)
    result.update(grad_scaler_before=scale_before,grad_scaler_after=scale_after)
    (out/(suffix+'.json')).write_text(json.dumps(result,indent=2))
    print(json.dumps({k:result[k] for k in ('variant','compiled','setup_seconds','training_median_ms','training_tiles_per_second','training_memory','forward_conv_gmac_per_tile','inference')},indent=2),flush=True)
    if args.profile:
        # Profile eager forward+backward, separately from measured timings.
        model.train();opt=torch.optim.Adam(model.parameters(),lr=1e-4,fused=True)
        scaler=torch.amp.GradScaler('cuda');training=ModelWithLoss(model,objective)
        for _ in range(4):step()
        torch.cuda.synchronize()
        regions=[];region_hooks=[]
        def enter(label):
            def hook(module,inputs):
                region=torch.profiler.record_function(label);region.__enter__();regions.append(region)
            return hook
        def leave(module,inputs,output):regions.pop().__exit__(None,None,None)
        for name,module in model.named_modules():
            if name in [f'encoders.{i}' for i in range(5)]+[f'decoders.{i}' for i in range(4)]:
                region_hooks += [module.register_forward_pre_hook(enter('study/'+name)),module.register_forward_hook(leave)]
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],
                                    record_shapes=True,profile_memory=True) as prof:
            for _ in range(3):step();prof.step()
        for hook in region_hooks:hook.remove()
        prof.export_chrome_trace(str(out/(suffix+'.trace.json')))
        rows=[dict(operation=e.key,device_type=str(e.device_type),calls=e.count,self_cuda_us=e.self_device_time_total,
                   cuda_us=e.device_time_total,cpu_us=e.cpu_time_total,
                   self_cuda_memory_bytes=e.self_device_memory_usage) for e in prof.key_averages()]
        rows.sort(key=lambda r:r['self_cuda_us'],reverse=True)
        (out/(suffix+'.profile.json')).write_text(json.dumps(rows,indent=2))


if __name__=='__main__':main()
