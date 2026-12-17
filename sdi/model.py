"""Segmentation networks and the loss.

The default is a U-Net with a ResNet-18 encoder pretrained on ImageNet: small enough to train on a
CPU and to run on edge devices, and built only from operations that quantize well to INT8.
DeepLabV3+ with the same encoder is the comparison.
"""

from __future__ import annotations

import segmentation_models_pytorch as smp
import torch
from torch import nn

ARCHITECTURES = {"unet": smp.Unet, "deeplabv3plus": smp.DeepLabV3Plus}


def build_model(architecture: str = "unet", encoder: str = "resnet18", pretrained: bool = True) -> nn.Module:
    if architecture not in ARCHITECTURES:
        raise ValueError(f"Unknown architecture {architecture!r}; use one of {sorted(ARCHITECTURES)}")
    return ARCHITECTURES[architecture](
        encoder_name=encoder,
        encoder_weights="imagenet" if pretrained else None,
        in_channels=3,
        classes=1,  # one logit per pixel: defect or not
    )


class DiceFocalLoss(nn.Module):
    """Dice loss plus focal loss.

    Defects cover well under 1% of the pixels. Dice measures overlap with the defect itself, so the
    huge background can't dominate it; focal loss keeps a per-pixel signal and down-weights the
    easy background pixels.
    """

    def __init__(self, focal_weight: float = 1.0):
        super().__init__()
        self.dice = smp.losses.DiceLoss(mode="binary", from_logits=True)
        self.focal = smp.losses.FocalLoss(mode="binary")
        self.focal_weight = focal_weight

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.dice(logits, target) + self.focal_weight * self.focal(logits, target)
