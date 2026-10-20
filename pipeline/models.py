"""U-Net and loss, copied unchanged from ``old/AnalyzeFilaments.ipynb`` (cells 19 and 24).

Checkpoints use the notebook's ``save_checkpoint`` format, so files written by the
notebook and by ``pipeline.train`` load the same way.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            # OPTIMIZATION: bias=False. BatchNorm cancels out bias anyway.
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
    def forward(self,x):
        return self.block(x)

class UNet(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, base_ch=64):
        super().__init__()
        # --- Encoder ---
        self.enc1 = ConvBlock(in_channels, base_ch)
        self.enc2 = ConvBlock(base_ch, base_ch*2)
        self.enc3 = ConvBlock(base_ch*2, base_ch*4)
        self.enc4 = ConvBlock(base_ch*4, base_ch*8)
        self.pool = nn.MaxPool2d(2)

        self.bottleneck = ConvBlock(base_ch*8, base_ch*16)

        # --- Decoder ---
        # OPTIMIZATION: Bilinear upsampling + 1x1 conv is lighter than ConvTranspose2d
        self.up4 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(base_ch * 16, base_ch * 8, kernel_size=1, bias=False)
        )
        self.dec4 = ConvBlock(base_ch * 16, base_ch * 8)

        self.up3 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(base_ch * 8, base_ch * 4, kernel_size=1, bias=False)
        )
        self.dec3 = ConvBlock(base_ch * 8, base_ch * 4)

        self.up2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(base_ch * 4, base_ch * 2, kernel_size=1, bias=False)
        )
        self.dec2 = ConvBlock(base_ch * 4, base_ch * 2)

        self.up1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(base_ch * 2, base_ch, kernel_size=1, bias=False)
        )
        self.dec1 = ConvBlock(base_ch * 2, base_ch)

        self.final_conv = nn.Conv2d(base_ch, out_channels, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        b = self.bottleneck(self.pool(e4))

        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

        return self.final_conv(d1)


class DiceLoss(nn.Module):
    def __init__(self, smooth =.1):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits , targets):
        # logits: raw model output (B, 1, H, W), NOT yet sigmoid
        probs = torch.sigmoid(logits)

        probs = probs.view(-1)
        targets = targets.view(-1)

        intersection = (probs*targets).sum()
        dice_coeff = (2. * intersection + self.smooth)/(probs.sum() + targets.sum() + self.smooth)

        return 1 - dice_coeff

class BCEDiceLoss(nn.Module):
    def __init__(self, bce_weight=0.5):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()
        self.bce_weight = bce_weight

    def forward(self, logits, targets):
        bce_loss = self.bce(logits,targets)
        dice_loss = self.dice(logits,targets)
        return self.bce_weight * bce_loss + (1-self.bce_weight) * dice_loss


def load_checkpoint(path, device="cpu") -> tuple[UNet, dict]:
    """Rebuild the U-Net from a notebook-format checkpoint; returns (model in eval mode, checkpoint)."""
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = UNet(
        in_channels=checkpoint["in_channels"],
        out_channels=checkpoint["out_channels"],
        base_ch=checkpoint["base_ch"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.eval(), checkpoint
