"""Layer-wise widened native router with the original function at initialization."""

from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from MOAB.routing_backend import load_module

SOURCE = HERE / "MOAB_50_50_balanced_ridge_validation_20261119"
REFERENCE = load_module(SOURCE / "routing_code/native_router.py")
ORIGINAL_CHANNELS = (12, 20, 32, 48)
WIDE_CHANNELS = (20, 28, 48, 64)
HIDDEN = 45


class WidenedGroupNorm(nn.GroupNorm):
    """Normalize the original four groups independently of the added channels."""

    def __init__(self, original, expanded):
        super().__init__(4, expanded)
        self.original = original

    def forward(self, value):
        start = self.original
        return torch.cat((
            F.group_norm(value[:, :start], 4, self.weight[:start], self.bias[:start], self.eps),
            F.group_norm(value[:, start:], 4, self.weight[start:], self.bias[start:], self.eps),
        ), dim=1)


class WideTileRouter(nn.Module):
    def __init__(self):
        super().__init__()
        blocks = []
        inputs = 2
        for original, outputs in zip(ORIGINAL_CHANNELS, WIDE_CHANNELS, strict=True):
            blocks.extend((nn.Conv2d(inputs, outputs, 3, stride=2, padding=1, bias=False),
                           WidenedGroupNorm(original, outputs), nn.SiLU(),
                           nn.Conv2d(outputs, outputs, 3, padding=1, groups=outputs), nn.SiLU()))
            inputs = outputs
        self.encoder = nn.Sequential(*blocks)
        self.spatial = nn.Conv2d(inputs, 1, 1)
        self.classifier = nn.Sequential(nn.Linear(2 * inputs, HIDDEN), nn.SiLU(), nn.Linear(HIDDEN, 1))

    def forward(self, pixels, return_spatial=False):
        contrast = (pixels - F.avg_pool2d(pixels, 17, stride=1, padding=8, count_include_pad=False)) * 12
        encoded = self.encoder(torch.cat((pixels, contrast), dim=1))
        pooled = torch.cat((encoded.mean((2, 3)), encoded.amax((2, 3))), dim=1)
        logits = self.classifier(pooled).squeeze(1)
        return (logits, self.spatial(encoded)) if return_spatial else logits

    @torch.no_grad()
    def initialize_from(self, original):
        for i, channels in enumerate(ORIGINAL_CHANNELS):
            convolution, norm, _, depthwise, _ = self.encoder[i*5:i*5+5]
            old_conv, old_norm, _, old_depthwise, _ = original.encoder[i*5:i*5+5]
            inputs = old_conv.in_channels
            convolution.weight[:channels].zero_()
            convolution.weight[:channels, :inputs].copy_(old_conv.weight)
            norm.weight[:channels].copy_(old_norm.weight)
            norm.bias[:channels].copy_(old_norm.bias)
            depthwise.weight[:channels].copy_(old_depthwise.weight)
            depthwise.bias[:channels].copy_(old_depthwise.bias)

        original_width, width = ORIGINAL_CHANNELS[-1], WIDE_CHANNELS[-1]
        old_input, old_output = original.classifier[0], original.classifier[2]
        hidden = old_input.out_features
        self.classifier[0].weight[:hidden].zero_()
        self.classifier[0].weight[:hidden, :original_width].copy_(old_input.weight[:, :original_width])
        self.classifier[0].weight[:hidden, width:width+original_width].copy_(old_input.weight[:, original_width:])
        self.classifier[0].bias[:hidden].copy_(old_input.bias)
        self.classifier[2].weight.zero_()
        self.classifier[2].weight[:, :hidden].copy_(old_output.weight)
        self.classifier[2].bias.copy_(old_output.bias)
        self.spatial.weight.zero_()
        self.spatial.weight[:, :original_width].copy_(original.spatial.weight)
        self.spatial.bias.copy_(original.spatial.bias)
