"""Experimental architectures only; production modules are not modified.

BASE and CAT are capped at 20, not the derived deeper encoder widths.
All variants retain five levels, BatchNorm, full-resolution deep supervision,
and the original per-tile BCE/Dice loss.
"""
import sys
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.models import UNet3Plus


CONFIGS = {
    'reference16': (16, 16, 'original'),
    'reference20': (20, 20, 'original'),
    'narrow20_12': (20, 12, 'original'),
    'narrow16_8': (16, 8, 'original'),
    'project_first20': (20, 20, 'project_first'),
    'pointwise20': (20, 20, 'pointwise'),
    'separable20': (20, 20, 'separable'),
    'combined20_12': (20, 12, 'combined'),
    'native_bn20': (20, 20, 'native_bn'),
}


class NativeBatchNorm2d(nn.BatchNorm2d):
    """Same BatchNorm mathematics/state, explicitly use PyTorch's CUDA backend."""
    def forward(self,x):
        with torch.backends.cudnn.flags(enabled=False):
            return super().forward(x)


def native_batchnorm(model):
    for name,child in list(model.named_children()):
        if isinstance(child,nn.BatchNorm2d):
            replacement=NativeBatchNorm2d(child.num_features,eps=child.eps,momentum=child.momentum,
                                           affine=child.affine,track_running_stats=child.track_running_stats)
            replacement.load_state_dict(child.state_dict())
            setattr(model,name,replacement)
        else:native_batchnorm(child)
    return model


def resize(x, size):
    h, w = x.shape[-2:]
    th, tw = size
    if h > th or w > tw:
        return F.max_pool2d(x, (h//th,w//tw), (h//th,w//tw), ceil_mode=True)
    if (h,w) != (th,tw):
        return F.interpolate(x, size=size, mode='bilinear', align_corners=False)
    return x


class ExperimentalFusion(nn.Module):
    def __init__(self, channels, cat, kind):
        super().__init__()
        self.kind = kind
        kernel = 1 if kind in ('pointwise','combined') else 3
        self.projections = nn.ModuleList([
            nn.Sequential(nn.Conv2d(c,cat,kernel,padding=kernel//2), nn.BatchNorm2d(cat), nn.ReLU(inplace=True))
            for c in channels])
        width = len(channels)*cat
        if kind in ('separable','combined'):
            self.fuse = nn.Sequential(
                nn.Conv2d(width,width,3,padding=1,groups=width,bias=False),
                nn.Conv2d(width,width,1), nn.BatchNorm2d(width), nn.ReLU(inplace=True))
        else:
            self.fuse = nn.Sequential(nn.Conv2d(width,width,3,padding=1),nn.BatchNorm2d(width),nn.ReLU(inplace=True))

    def forward(self, features, size):
        paths = []
        for x, project in zip(features,self.projections):
            # Only upsampling paths move projection. Pooling paths stay pool-first.
            if self.kind in ('project_first','combined') and x.shape[-2] < size[0]:
                paths.append(resize(project(x),size))
            else:
                paths.append(project(resize(x,size)))
        return self.fuse(torch.cat(paths,dim=1))


def make_model(name):
    base,cat,kind = CONFIGS[name]
    assert 0 < base <= 20 and 0 < cat <= 20
    # Freeze the original study's cuDNN baseline after production defaults change.
    model = UNet3Plus(base,cat,True,5,batch_norm_backend='cudnn')
    if kind=='native_bn':return native_batchnorm(model)
    if kind != 'original':
        for level in range(3,-1,-1):
            original = model.decoders[str(level)]
            channels = [p[0].in_channels for p in original.projections]
            replacement = ExperimentalFusion(channels,cat,kind)
            if kind == 'project_first':
                # Identical initial weights isolate the operation-order change.
                replacement.load_state_dict(original.state_dict())
            elif kind == 'separable':
                replacement.projections.load_state_dict(original.projections.state_dict())
            model.decoders[str(level)] = replacement
    return model
