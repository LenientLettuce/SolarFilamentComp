"""Whole-model loss, output, gradient and BatchNorm-state parity on real tiles."""
import copy
import json
from pathlib import Path
import torch
from variants import make_model,native_batchnorm
from pipeline.cache import CachedFilamentTileDataset
from pipeline.models import UNet3PlusLoss

HERE=Path(__file__).resolve().parent


def main():
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=False
    m=json.loads((HERE/'data_manifest.json').read_text())
    ds=CachedFilamentTileDataset(m['cache'],m['sample_ids']['train'])
    pair=[ds[i] for i in range(2)];ds.close()
    x=torch.stack([p[0] for p in pair]).cuda().contiguous(memory_format=torch.channels_last)
    y=torch.stack([p[1] for p in pair]).cuda()
    rows=[]
    for amp in (False,True):
        torch.manual_seed(42)
        reference=make_model('reference20').cuda().to(memory_format=torch.channels_last)
        native=native_batchnorm(copy.deepcopy(reference)).cuda().to(memory_format=torch.channels_last)
        # Replacement constructors start on CPU, then copy to CUDA above.
        objective=UNet3PlusLoss()
        outputs=[];losses=[];gradients=[]
        for model in (reference,native):
            model.train()
            with torch.autocast('cuda',dtype=torch.float16,enabled=amp):
                z=model(x);loss=objective(z,y)
            loss.backward()
            outputs.append([v.detach().float() for v in z]);losses.append(loss.item())
            gradients.append(torch.cat([p.grad.detach().float().flatten() for p in model.parameters()]))
            assert all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in model.parameters())
        a,b=gradients
        reference_buffers=dict(reference.named_buffers());native_buffers=dict(native.named_buffers())
        running=max((reference_buffers[n].float()-native_buffers[n].float()).abs().max().item() for n in reference_buffers)
        row=dict(amp=amp,reference_loss=losses[0],native_loss=losses[1],loss_abs_error=abs(losses[0]-losses[1]),
                 max_output_abs_error=max((a-b).abs().max().item() for a,b in zip(*outputs)),
                 gradient_relative_l2_error=((a-b).norm()/a.norm()).item(),
                 max_gradient_abs_error=(a-b).abs().max().item(),max_buffer_abs_error=running)
        rows.append(row);print(json.dumps(row),flush=True)
        del reference,native,outputs,gradients,a,b
    # Tolerances account for different floating-point reduction algorithms.
    passed=all(r['loss_abs_error']<1e-3 and r['gradient_relative_l2_error']<.02 and
               r['max_buffer_abs_error']<1e-3 for r in rows)
    result=dict(checks=rows,passed=passed,
                tolerances=dict(loss_absolute=1e-3,gradient_relative_l2=.02,buffers_absolute=1e-3))
    (HERE/'results'/'native_bn_parity.json').write_text(json.dumps(result,indent=2))
    assert passed, 'Backend parity exceeds exploratory tolerances; inspect results before adoption'


if __name__=='__main__':main()
