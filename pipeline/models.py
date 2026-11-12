"""Segmentation models, losses and architecture-aware inference checkpoints.

UNet3Plus follows tests/Filament_UNet3Plus_Comparison.ipynb. The legacy UNet
and its loss remain available for existing pipeline checkpoints.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class NativeBatchNorm2d(nn.BatchNorm2d):
    """BatchNorm2d with native CUDA dispatch and ordinary checkpoint keys.

    Use the same operator as F.batch_norm, passing cudnn_enabled=False per
    operation. This avoids changing process-wide cuDNN flags (including inside
    torch.compile / DataParallel) and leaves convolution dispatch untouched.
    """

    def forward(self, input):
        self._check_input_dim(input)
        factor = self.momentum if self.momentum is not None else 0.0
        if self.training and self.track_running_stats and self.num_batches_tracked is not None:
            self.num_batches_tracked.add_(1)
            if self.momentum is None:
                factor = 1.0 / float(self.num_batches_tracked)
        training = self.training or (self.running_mean is None and self.running_var is None)
        if training and input.shape[0] * input.shape[2] * input.shape[3] == 1:
            raise ValueError(f"Expected more than 1 value per channel when training, got input size {input.size()}")
        if self.eps < 0 or (training and self.eps == 0):
            raise ValueError("BatchNorm eps must be positive during training and nonnegative during evaluation")
        return torch.batch_norm(
            input, self.weight, self.bias,
            self.running_mean if not self.training or self.track_running_stats else None,
            self.running_var if not self.training or self.track_running_stats else None,
            training, factor, self.eps, False,
        )


def make_batch_norm(channels, backend="native"):
    if backend not in ("native", "cudnn"):
        raise ValueError(f"Unknown BatchNorm backend: {backend}")
    return (NativeBatchNorm2d if backend == "native" else nn.BatchNorm2d)(channels)


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, batch_norm_backend="native"):
        super().__init__()
        self.block = nn.Sequential(
            # OPTIMIZATION: bias=False. BatchNorm cancels out bias anyway.
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            make_batch_norm(out_ch, batch_norm_backend),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            make_batch_norm(out_ch, batch_norm_backend),
            nn.ReLU(inplace=True),
        )
    def forward(self,x):
        return self.block(x)

class UNet(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, base_ch=64, batch_norm_backend="native"):
        super().__init__()
        self.batch_norm_backend = batch_norm_backend
        # --- Encoder ---
        self.enc1 = ConvBlock(in_channels, base_ch, batch_norm_backend)
        self.enc2 = ConvBlock(base_ch, base_ch*2, batch_norm_backend)
        self.enc3 = ConvBlock(base_ch*2, base_ch*4, batch_norm_backend)
        self.enc4 = ConvBlock(base_ch*4, base_ch*8, batch_norm_backend)
        self.pool = nn.MaxPool2d(2)

        self.bottleneck = ConvBlock(base_ch*8, base_ch*16, batch_norm_backend)

        # --- Decoder ---
        # OPTIMIZATION: Bilinear upsampling + 1x1 conv is lighter than ConvTranspose2d
        self.up4 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(base_ch * 16, base_ch * 8, kernel_size=1, bias=False)
        )
        self.dec4 = ConvBlock(base_ch * 16, base_ch * 8, batch_norm_backend)

        self.up3 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(base_ch * 8, base_ch * 4, kernel_size=1, bias=False)
        )
        self.dec3 = ConvBlock(base_ch * 8, base_ch * 4, batch_norm_backend)

        self.up2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(base_ch * 4, base_ch * 2, kernel_size=1, bias=False)
        )
        self.dec2 = ConvBlock(base_ch * 4, base_ch * 2, batch_norm_backend)

        self.up1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(base_ch * 2, base_ch, kernel_size=1, bias=False)
        )
        self.dec1 = ConvBlock(base_ch * 2, base_ch, batch_norm_backend)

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
    """Configurable projection order; pooling always precedes projection.

    Keep the helper's original default for standalone comparison notebooks.
    UNet3Plus explicitly selects project_first for new pipeline models.
    """

    def __init__(self, input_channels, cat_channels, batch_norm_backend="native",
                 fusion_order="resize_first"):
        super().__init__()
        if fusion_order not in ("project_first", "resize_first"):
            raise ValueError(f"Unknown fusion order: {fusion_order}")
        self.fusion_order = fusion_order
        self.projections = nn.ModuleList([
            nn.Sequential(nn.Conv2d(ci, cat_channels, 3, padding=1),
                          make_batch_norm(cat_channels, batch_norm_backend), nn.ReLU(inplace=True))
            for ci in input_channels
        ])
        fused_channels = len(input_channels) * cat_channels
        self.fuse = nn.Sequential(nn.Conv2d(fused_channels, fused_channels, 3, padding=1),
                                  make_batch_norm(fused_channels, batch_norm_backend), nn.ReLU(inplace=True))

    def forward(self, features, target_size):
        paths = []
        for feature, project in zip(features, self.projections):
            h, w = feature.shape[-2:]
            th, tw = target_size
            if self.fusion_order == "project_first" and h < th and w < tw:
                paths.append(F.interpolate(project(feature), size=target_size,
                                           mode="bilinear", align_corners=False))
                continue
            if h > th or w > tw:
                # Input dimensions are divisible by the encoder downsampling factor.
                feature = F.max_pool2d(feature, kernel_size=(h // th, w // tw),
                                       stride=(h // th, w // tw), ceil_mode=True)
            elif (h, w) != (th, tw):
                feature = F.interpolate(feature, size=target_size, mode="bilinear", align_corners=False)
            paths.append(project(feature))
        return self.fuse(torch.cat(paths, dim=1))


class UNet3Plus(nn.Module):
    """Full-scale decoder with configurable encoder levels and widths.

    Training returns primary + auxiliary full-resolution logits when supervised;
    eval always returns primary logits, preserving the pipeline inference API.
    """

    def __init__(self, base_channels=16, cat_channels=16, deep_supervision=True, levels=5,
                 batch_norm_backend="native", fusion_order="project_first", *, encoder_channels=None):
        super().__init__()
        if base_channels < 1 or cat_channels < 1 or not 2 <= levels <= 5:
            raise ValueError("Positive base/cat channels and 2 to 5 levels are required.")
        self.base_channels = base_channels
        self.cat_channels = cat_channels
        self.levels = levels
        self.deep_supervision = deep_supervision
        self.batch_norm_backend = batch_norm_backend
        if fusion_order not in ("project_first", "resize_first"):
            raise ValueError(f"Unknown fusion order: {fusion_order}")
        self.fusion_order = fusion_order
        widths = tuple(base_channels * 2**i for i in range(levels)) if encoder_channels is None else tuple(encoder_channels)
        if len(widths) != levels or any(type(width) is not int or width < 1 for width in widths):
            raise ValueError("Provide one positive integer encoder width per UNet3Plus level.")
        if widths[0] != base_channels:
            raise ValueError("The first encoder width must equal base_channels.")
        self.encoder_channels = widths
        self.encoders = nn.ModuleList(
            ConvBlock(ci, co, batch_norm_backend) for ci, co in zip((1, *widths[:-1]), widths)
        )
        self.pool = nn.MaxPool2d(2)
        decoder_width = levels * cat_channels
        self.decoders = nn.ModuleDict()
        for level in range(levels - 2, -1, -1):
            # Ordered paths: shallower encoders, deeper decoders, then bottleneck.
            channels = widths[:level + 1] + (decoder_width,) * (levels - 2 - level) + (widths[-1],)
            assert len(channels) == levels
            self.decoders[str(level)] = FullScaleFusion(channels, cat_channels, batch_norm_backend, fusion_order)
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


class BCESoftIoULoss(nn.Module):
    """0.2 BCE + 0.8 soft IoU, per tile then equally over supervision heads.

    Smoothing of 0.5 matches the mixed-loss experiment. Float32 reductions
    preserve stability under AMP, including empty targets.
    """

    def forward(self, outputs, targets, bce_targets=None):
        heads = outputs if isinstance(outputs, (tuple, list)) else (outputs,)
        targets = targets.float()
        bce_targets = targets if bce_targets is None else bce_targets.float()
        losses = []
        for logits in heads:
            logits = logits.float()
            bce = F.binary_cross_entropy_with_logits(logits, bce_targets, reduction="none").mean((1, 2, 3))
            probabilities = logits.sigmoid()
            intersection = (probabilities * targets).sum((1, 2, 3))
            union = probabilities.sum((1, 2, 3)) + targets.sum((1, 2, 3)) - intersection
            soft_iou = (intersection + 0.5) / (union + 0.5)
            losses.append((0.2 * bce + 0.8 * (1 - soft_iou)).mean())
        return torch.stack(losses).mean()


class ModelWithLoss(nn.Module):
    """Capture forward and loss in one compiled training region.

    Only the scalar objective and detached primary logits escape the region;
    auxiliary heads still contribute all their gradients through the objective.
    The original model remains accessible for checkpointing and eager validation.
    """

    def __init__(self, model, criterion):
        super().__init__()
        self.model = model
        self.criterion = criterion

    def forward(self, images, targets, *loss_targets):
        outputs = self.model(images)
        loss = self.criterion(outputs, targets, *loss_targets)
        primary = outputs[0] if isinstance(outputs, (tuple, list)) else outputs
        return loss, primary.detach()


def build_model(model_type="unet3plus", *, base_ch=4, cat_channels=4, deep_supervision=True, levels=5,
                in_channels=1, out_channels=1, batch_norm_backend="native", fusion_order="project_first",
                encoder_channels=None):
    if model_type == "unet":
        if encoder_channels is not None:
            raise ValueError("Custom encoder widths require UNet3Plus.")
        return UNet(in_channels=in_channels, out_channels=out_channels, base_ch=base_ch,
                    batch_norm_backend=batch_norm_backend)
    if model_type == "unet3plus":
        if in_channels != 1 or out_channels != 1:
            raise ValueError("The reference UNet3Plus uses one input and output channel.")
        return UNet3Plus(base_channels=base_ch, cat_channels=cat_channels,
                         deep_supervision=deep_supervision, levels=levels, batch_norm_backend=batch_norm_backend,
                         fusion_order=fusion_order, encoder_channels=encoder_channels)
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
        batch_norm_backend=checkpoint.get("batch_norm_backend", "cudnn"),
        fusion_order=checkpoint.get("fusion_order", "resize_first"),
        encoder_channels=checkpoint.get("encoder_channels"),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model.eval(), checkpoint
