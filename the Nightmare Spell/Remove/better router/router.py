"""Native 256px router with auxiliary spatial supervision and texture channel."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class NativeRouter(nn.Module):
    def __init__(self):
        super().__init__()
        blocks = []
        inputs = 2
        for outputs in (12, 20, 32, 48):
            blocks.extend((nn.Conv2d(inputs, outputs, 3, stride=2, padding=1, bias=False),
                           nn.GroupNorm(4, outputs), nn.SiLU(),
                           nn.Conv2d(outputs, outputs, 3, padding=1, groups=outputs), nn.SiLU()))
            inputs = outputs
        self.encoder = nn.Sequential(*blocks)
        self.spatial = nn.Conv2d(48, 1, 1)
        self.classifier = nn.Sequential(nn.Linear(96, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, pixels, return_spatial=False):
        contrast = (pixels - F.avg_pool2d(pixels, 17, stride=1, padding=8,
                                         count_include_pad=False)) * 12
        encoded = self.encoder(torch.cat((pixels, contrast), dim=1))
        pooled = torch.cat((encoded.mean((2, 3)), encoded.amax((2, 3))), 1)
        logits = self.classifier(pooled).squeeze(1)
        return (logits, self.spatial(encoded)) if return_spatial else logits


@torch.inference_mode()
def scores(model, image, coords, device, batch_size=32):
    result = []
    for offset in range(0, len(coords), batch_size):
        pixels = np.stack([image[y:y+256, x:x+256] for y, x in coords[offset:offset+batch_size]])
        pixels = torch.from_numpy(pixels).to(device, dtype=torch.float32).unsqueeze(1) / 255
        with torch.autocast(device.type, enabled=device.type == 'cuda'):
            result.extend(model(pixels).sigmoid().float().cpu().tolist())
    return np.array(result, dtype=np.float32)
