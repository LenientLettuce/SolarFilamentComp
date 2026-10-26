"""Segmentation models, losses and architecture-aware inference checkpoints.

UNet3Plus follows tests/Filament_UNet3Plus_Comparison.ipynb. The legacy UNet
and its loss remain available for existing pipeline checkpoints.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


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


class FullScaleFusion(nn.Module):
    def __init__(self, input_channels, cat_channels):
        super().__init__()
        self.projections = nn.ModuleList([
            nn.Sequential(nn.Conv2d(ci, cat_channels, 3, padding=1),
                          nn.BatchNorm2d(cat_channels), nn.ReLU(inplace=True))
            for ci in input_channels
        ])
        fused_channels = len(input_channels) * cat_channels
        self.fuse = nn.Sequential(nn.Conv2d(fused_channels, fused_channels, 3, padding=1),
                                  nn.BatchNorm2d(fused_channels), nn.ReLU(inplace=True))

    def forward(self, features, target_size):
        paths = []
        for feature, project in zip(features, self.projections):
            h, w = feature.shape[-2:]
            th, tw = target_size
            if h > th or w > tw:
                # Input dimensions are divisible by the encoder downsampling factor.
                feature = F.max_pool2d(feature, kernel_size=(h // th, w // tw),
                                       stride=(h // th, w // tw), ceil_mode=True)
            elif (h, w) != (th, tw):
                feature = F.interpolate(feature, size=target_size, mode="bilinear", align_corners=False)
            paths.append(project(feature))
        return self.fuse(torch.cat(paths, dim=1))


class UNet3Plus(nn.Module):
    """Reference five-scale model; fewer levels support inexpensive smoke checks.

    Training returns primary + auxiliary full-resolution logits when supervised;
    eval always returns primary logits, preserving the pipeline inference API.
    """

    def __init__(self, base_channels=16, cat_channels=16, deep_supervision=True, levels=5):
        super().__init__()
        if base_channels < 1 or cat_channels < 1 or not 2 <= levels <= 5:
            raise ValueError("Positive base/cat channels and 2 to 5 levels are required.")
        self.base_channels = base_channels
        self.cat_channels = cat_channels
        self.levels = levels
        self.deep_supervision = deep_supervision
        widths = [base_channels * 2**i for i in range(levels)]
        self.encoders = nn.ModuleList([ConvBlock(ci, co) for ci, co in zip([1] + widths[:-1], widths)])
        self.pool = nn.MaxPool2d(2)
        decoder_width = levels * cat_channels
        self.decoders = nn.ModuleDict()
        for level in range(levels - 2, -1, -1):
            # Ordered paths: shallower encoders, deeper decoders, then bottleneck.
            channels = widths[:level + 1] + [decoder_width] * (levels - 2 - level) + [widths[-1]]
            assert len(channels) == levels
            self.decoders[str(level)] = FullScaleFusion(channels, cat_channels)
        self.output = nn.Conv2d(decoder_width, 1, 3, padding=1)
        if deep_supervision:
            self.side_outputs = nn.ModuleList([
                nn.Conv2d(ci, 1, 3, padding=1) for ci in [decoder_width] * (levels - 2) + [widths[-1]]
            ])

    def forward(self, x):
        scale = 2 ** (self.levels - 1)
        if any(size < scale or size % scale for size in x.shape[-2:]):
            raise ValueError(f"UNet3Plus image dimensions must be multiples of {scale}.")
        features = []
        for i, encoder in enumerate(self.encoders):
            x = encoder(x if i == 0 else self.pool(x))
            features.append(x)
        decoded = {self.levels - 1: features[-1]}
        for level in range(self.levels - 2, -1, -1):
            paths = features[:level + 1] + [decoded[j] for j in range(level + 1, self.levels)]
            decoded[level] = self.decoders[str(level)](paths, features[level].shape[-2:])
        primary = self.output(decoded[0])
        if self.training and self.deep_supervision:
            auxiliaries = [F.interpolate(head(decoded[level]), size=primary.shape[-2:],
                                         mode="bilinear", align_corners=False)
                           for level, head in zip(range(1, self.levels), self.side_outputs)]
            return (primary, *auxiliaries)
        return primary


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


class UNet3PlusLoss(nn.Module):
    """Reference per-tile BCE/Dice (smooth=1), averaged equally over all heads.

    Float32 loss math keeps all native-tile reductions safe under FP16 AMP.
    Eval-mode models return just the primary head, using the same loss recipe.
    """

    def __init__(self, bce_weight=0.3):
        super().__init__()
        self.bce_weight = bce_weight

    def forward(self, outputs, targets):
        heads = outputs if isinstance(outputs, (tuple, list)) else (outputs,)
        targets = targets.float()
        losses = []
        for logits in heads:
            logits = logits.float()
            bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none").mean((1, 2, 3))
            probabilities = logits.sigmoid()
            dice = (2 * (probabilities * targets).sum((1, 2, 3)) + 1.0) / (
                probabilities.sum((1, 2, 3)) + targets.sum((1, 2, 3)) + 1.0)
            losses.append(self.bce_weight * bce.mean() + (1 - self.bce_weight) * (1 - dice).mean())
        return torch.stack(losses).mean()


class ModelWithLoss(nn.Module):
    """Capture forward and the unchanged loss in one compiled training region.

    Only the scalar objective and detached primary logits escape the region;
    auxiliary heads still contribute all their gradients through the objective.
    The original model remains accessible for checkpointing and eager validation.
    """

    def __init__(self, model, criterion):
        super().__init__()
        self.model = model
        self.criterion = criterion

    def forward(self, images, targets):
        outputs = self.model(images)
        loss = self.criterion(outputs, targets)
        primary = outputs[0] if isinstance(outputs, (tuple, list)) else outputs
        return loss, primary.detach()


def build_model(model_type="unet3plus", *, base_ch=4, cat_channels=4, deep_supervision=True, levels=5,
                in_channels=1, out_channels=1):
    if model_type == "unet":
        return UNet(in_channels=in_channels, out_channels=out_channels, base_ch=base_ch)
    if model_type == "unet3plus":
        if in_channels != 1 or out_channels != 1:
            raise ValueError("The reference UNet3Plus uses one input and output channel.")
        return UNet3Plus(base_channels=base_ch, cat_channels=cat_channels,
                         deep_supervision=deep_supervision, levels=levels)
    raise ValueError(f"Unknown model_type: {model_type}")


def load_checkpoint(path, device="cpu") -> tuple[nn.Module, dict]:
    """Rebuild eager inference weights; missing architecture metadata means legacy UNet."""
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = build_model(
        checkpoint.get("model_type", "unet"),
        in_channels=checkpoint["in_channels"],
        out_channels=checkpoint["out_channels"],
        base_ch=checkpoint["base_ch"],
        cat_channels=checkpoint.get("cat_channels", checkpoint["base_ch"]),
        deep_supervision=checkpoint.get("deep_supervision", True),
        levels=checkpoint.get("levels", 5),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model.eval(), checkpoint
