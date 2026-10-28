"""Backend dispatch, state compatibility and compiled-training regression checks."""
import copy
import pytest
import torch
from torch import nn

from pipeline.models import NativeBatchNorm2d, UNet3Plus, UNet3PlusLoss, load_checkpoint
from pipeline.train import parse_args, save_checkpoint


@pytest.mark.parametrize('momentum', [.1, None])
@pytest.mark.parametrize('track', [False, True])
@pytest.mark.parametrize('affine', [False, True])
def test_cpu_batch_norm_training_eval_and_buffers(momentum, track, affine):
    torch.set_num_threads(1)
    reference = nn.BatchNorm2d(4, momentum=momentum, track_running_stats=track, affine=affine)
    native = NativeBatchNorm2d(4, momentum=momentum, track_running_stats=track, affine=affine)
    native.load_state_dict(reference.state_dict(), strict=True)
    for training in (True, True, False):
        reference.train(training); native.train(training)
        x = torch.randn(2,4,8,8).requires_grad_()
        y = x.detach().clone().requires_grad_()
        a, b = reference(x), native(y)
        torch.testing.assert_close(a,b,rtol=0,atol=0)
        a.square().mean().backward(); b.square().mean().backward()
        torch.testing.assert_close(x.grad,y.grad,rtol=0,atol=0)
        for key,value in reference.state_dict().items():
            torch.testing.assert_close(value,native.state_dict()[key],rtol=0,atol=0)


def test_native_dispatch_is_per_operation(monkeypatch):
    original = torch.batch_norm
    enabled = torch.backends.cudnn.enabled
    flags = []
    def record(*args, **kwargs):
        flags.append(args[-1])
        assert torch.backends.cudnn.enabled == enabled
        return original(*args, **kwargs)
    monkeypatch.setattr(torch,'batch_norm',record)
    NativeBatchNorm2d(2)(torch.randn(2,2,4,4)).sum().backward()
    assert flags == [False]
    assert torch.backends.cudnn.enabled == enabled


def test_checkpoint_backend_and_legacy_loading(tmp_path):
    for backend in ('native','cudnn'):
        model = UNet3Plus(2,2,True,2,batch_norm_backend=backend).eval()
        path = tmp_path/f'{backend}.pth'
        save_checkpoint(path,model,1,2)
        loaded,metadata=load_checkpoint(path)
        assert metadata['batch_norm_backend']==backend
        assert loaded.batch_norm_backend==backend
        image=torch.randn(2,1,16,16)
        torch.testing.assert_close(model(image),loaded(image),rtol=0,atol=0)
    checkpoint=torch.load(path,weights_only=False)
    checkpoint.pop('batch_norm_backend')
    torch.save(checkpoint,path)
    loaded,_=load_checkpoint(path)
    assert loaded.batch_norm_backend=='cudnn'
    # The ordinary loader now reconstructs either decoder order explicitly.
    checkpoint['fusion_order']='project_first';torch.save(checkpoint,path)
    loaded,_=load_checkpoint(path)
    assert loaded.fusion_order=='project_first'
    assert parse_args([]).batch_norm_backend=='native'
    assert parse_args(['--batch-norm-backend','cudnn']).batch_norm_backend=='cudnn'


def test_native_batch_norm_fullgraph_autograd():
    model = NativeBatchNorm2d(4).train()
    compiled = torch.compile(model,backend='aot_eager',fullgraph=True)
    x=torch.randn(2,4,8,8,requires_grad=True)
    compiled(x).square().mean().backward()
    assert torch.isfinite(x.grad).all()
    assert model.num_batches_tracked.item()==1


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')
def test_cuda_matches_studied_native_backend():
    # Compare the new per-op override with the study's global-flag prototype.
    reference=nn.BatchNorm2d(4).cuda()
    native=NativeBatchNorm2d(4).cuda()
    native.load_state_dict(reference.state_dict())
    x=torch.randn(2,4,16,16,device='cuda',dtype=torch.float16).contiguous(memory_format=torch.channels_last).requires_grad_()
    y=x.detach().clone().requires_grad_()
    flags=(torch.backends.cudnn.enabled,torch.backends.cudnn.benchmark)
    with torch.backends.cudnn.flags(enabled=False):a=reference(x)
    b=native(y)
    # Parallel CUDA reductions may differ by one FP16 ULP even on this backend.
    torch.testing.assert_close(a,b,rtol=2e-3,atol=1e-4)
    a.square().mean().backward();b.square().mean().backward()
    torch.testing.assert_close(x.grad,y.grad,rtol=2e-3,atol=2e-5)
    assert flags==(torch.backends.cudnn.enabled,torch.backends.cudnn.benchmark)


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')
def test_cuda_compiled_training_step():
    from pipeline.models import ModelWithLoss
    model=UNet3Plus(2,2,True,2).cuda().to(memory_format=torch.channels_last)
    compiled=torch.compile(ModelWithLoss(model,UNet3PlusLoss()),fullgraph=True)
    x=torch.randn(2,1,16,16,device='cuda').contiguous(memory_format=torch.channels_last)
    target=(x>0).float()
    with torch.autocast('cuda',dtype=torch.float16):loss,_=compiled(x,target)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
