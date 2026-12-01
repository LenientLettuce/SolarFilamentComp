"""Short real-data learning check, not a converged architecture quality ranking."""
import argparse
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from variants import CONFIGS, make_model
from pipeline.cache import CachedFilamentTileDataset
from pipeline.models import UNet3PlusLoss
from pipeline.train import flip_rotate, tile_confusion_counts

HERE=Path(__file__).resolve().parent


@torch.inference_mode()
def evaluate(model,loader,loss_fn):
    model.eval()
    totals=torch.zeros(10,device='cuda',dtype=torch.float64)
    for x,y in loader:
        x=x.cuda(non_blocking=True).contiguous(memory_format=torch.channels_last);y=y.cuda(non_blocking=True)
        with torch.autocast('cuda',dtype=torch.float16):
            z=model(x);loss=loss_fn(z,y)
        tp,fp,fn,tn=tile_confusion_counts(z,y)
        dice=(2*tp+1e-7)/(2*tp+fp+fn+1e-7)
        small=(y.sum((1,2,3))<=256)
        totals+=torch.stack((loss.double()*len(x),dice.sum(),tp.sum(),fp.sum(),fn.sum(),tn.sum(),
                             small.sum(),dice[small].sum(),torch.as_tensor(len(x),device='cuda'),
                             ((tp+1e-7)/(tp+fn+1e-7)).sum()))
    loss,dice,tp,fp,fn,tn,small,small_dice,n,recall=totals.cpu().tolist()
    return dict(loss=loss/n,tile_dice=dice/n,pooled_dice=2*tp/max(2*tp+fp+fn,1),
                pooled_precision=tp/max(tp+fp,1),pooled_recall=tp/max(tp+fn,1),
                tile_recall=recall/n,small_target_tiles=int(small),
                small_target_tile_dice=small_dice/max(small,1),tiles=int(n))


def main():
    p=argparse.ArgumentParser();p.add_argument('--variant',required=True,choices=CONFIGS)
    p.add_argument('--epochs',type=int,default=3);p.add_argument('--batch',type=int,default=4)
    args=p.parse_args()
    # Short learning checks avoid costly per-shape cuDNN algorithm searches.
    # Autotuned steady-state speed is measured separately in benchmark.py.
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=False
    torch.manual_seed(42);random.seed(42);np.random.seed(42)
    m=json.loads((HERE/'data_manifest.json').read_text())
    train=CachedFilamentTileDataset(m['cache'],m['sample_ids']['train'],transform=flip_rotate)
    val=CachedFilamentTileDataset(m['cache'],m['sample_ids']['val'])
    generator=torch.Generator().manual_seed(42)
    train_loader=DataLoader(train,batch_size=args.batch,shuffle=True,generator=generator,num_workers=0,pin_memory=True)
    val_loader=DataLoader(val,batch_size=args.batch,num_workers=0,pin_memory=True)
    model=make_model(args.variant).cuda().to(memory_format=torch.channels_last)
    opt=torch.optim.Adam(model.parameters(),lr=1e-4,fused=True)
    scaler=torch.amp.GradScaler('cuda');loss_fn=UNet3PlusLoss()
    # Reset augmentation RNG after different architecture initialization draws.
    torch.manual_seed(123)
    history=[];out=HERE/'results';out.mkdir(exist_ok=True)
    initial=evaluate(model,val_loader,loss_fn)
    for epoch in range(1,args.epochs+1):
        model.train();torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize()
        start=time.perf_counter();total=torch.zeros((),device='cuda');seen=0
        for x,y in train_loader:
            x=x.cuda(non_blocking=True).contiguous(memory_format=torch.channels_last);y=y.cuda(non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):loss=loss_fn(model(x),y)
            scaler.scale(loss).backward();scaler.step(opt);scaler.update()
            total+=loss.detach()*len(x);seen+=len(x)
        torch.cuda.synchronize();seconds=time.perf_counter()-start
        row=dict(epoch=epoch,train_loss=total.item()/seen,train_tiles=seen,train_seconds=seconds,
                 train_tiles_per_second=seen/seconds,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30)
        start=time.perf_counter();row['validation']=evaluate(model,val_loader,loss_fn)
        row['val_seconds']=time.perf_counter()-start
        history.append(row);print(json.dumps(dict(variant=args.variant,**row)),flush=True)
        (out/(args.variant+'.learning.json')).write_text(json.dumps(dict(variant=args.variant,config=CONFIGS[args.variant],
            epochs=args.epochs,batch=args.batch,seed=42,augmentation_seed=123,lr=1e-4,compiled=False,cudnn_benchmark=False,
            initial_validation=initial,history=history,data_manifest=str(HERE/'data_manifest.json')),indent=2))
    # Experimental-only checkpoint; cannot be loaded by production checkpoint API.
    torch.save(dict(variant=args.variant,state_dict=model.state_dict()),out/(args.variant+'.experimental.pth'))
    train.close();val.close()


if __name__=='__main__':main()
