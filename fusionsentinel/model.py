"""FusionSentinel multitask perception model.

Implements:
- FusionEncoder: EfficientNet-style shared backbone for (B, 6, H, W) input
- SegmentationHead: U-Net decoder producing (B, num_classes, H, W) logits
- AnomalyHead: compact decoder producing (B, 1, H, W) sigmoid uncertainty map
- FusionSentinelModel: top-level model composing encoder + both heads
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass


# ---------------------------------------------------------------------------
# Output container
# ---------------------------------------------------------------------------

@dataclass
class ModelOutput:
    seg_logits: torch.Tensor   # (B, num_classes, H, W) — raw logits, no softmax
    anomaly_map: torch.Tensor  # (B, 1, H, W) — sigmoid-activated uncertainty in [0, 1]


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

class _MBConvBlock(nn.Module):
    """Mobile inverted bottleneck block (EfficientNet-style, no SE)."""

    def __init__(self, in_c: int, out_c: int, stride: int = 1, expand_ratio: int = 4) -> None:
        super().__init__()
        hidden = max(in_c * expand_ratio, 1)
        self.use_residual = stride == 1 and in_c == out_c
        self.block = nn.Sequential(
            # Pointwise expansion
            nn.Conv2d(in_c, hidden, 1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),
            # Depthwise
            nn.Conv2d(hidden, hidden, 3, stride=stride, padding=1, groups=hidden, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),
            # Pointwise projection
            nn.Conv2d(hidden, out_c, 1, bias=False),
            nn.BatchNorm2d(out_c),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        if self.use_residual:
            out = out + x
        return out


class _DecoderBlock(nn.Module):
    """U-Net decoder block: upsample + skip concatenation + conv."""

    def __init__(self, in_c: int, skip_c: int, out_c: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_c + skip_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


# ---------------------------------------------------------------------------
# FusionEncoder
# ---------------------------------------------------------------------------

# Base channel widths at strides [2, 4, 8, 16]
_BASE_CHANNELS = [16, 24, 40, 80]


class FusionEncoder(nn.Module):
    """EfficientNet-style encoder.

    Accepts (B, in_channels, H, W) and returns a list of four feature maps at
    strides [2, 4, 8, 16] relative to the input spatial dimensions.
    """

    def __init__(self, in_channels: int = 6, width_mult: float = 1.0) -> None:
        super().__init__()
        ch = [max(8, int(round(c * width_mult / 8)) * 8) for c in _BASE_CHANNELS]
        self.out_channels: list[int] = ch

        # Stem: stride-2, in_channels → ch[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, ch[0], 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ch[0]),
            nn.SiLU(inplace=True),
        )

        # Stage 1: stride-2, ch[0] → ch[1]
        self.stage1 = nn.Sequential(
            _MBConvBlock(ch[0], ch[0], stride=1),
            _MBConvBlock(ch[0], ch[1], stride=2),
        )

        # Stage 2: stride-2, ch[1] → ch[2]
        self.stage2 = nn.Sequential(
            _MBConvBlock(ch[1], ch[1], stride=1),
            _MBConvBlock(ch[1], ch[2], stride=2),
        )

        # Stage 3: stride-2, ch[2] → ch[3]
        self.stage3 = nn.Sequential(
            _MBConvBlock(ch[2], ch[2], stride=1),
            _MBConvBlock(ch[2], ch[3], stride=2),
        )

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Return [f1, f2, f3, f4] feature maps at strides [2, 4, 8, 16]."""
        f1 = self.stem(x)     # stride 2
        f2 = self.stage1(f1)  # stride 4
        f3 = self.stage2(f2)  # stride 8
        f4 = self.stage3(f3)  # stride 16
        return [f1, f2, f3, f4]


# ---------------------------------------------------------------------------
# SegmentationHead
# ---------------------------------------------------------------------------

class SegmentationHead(nn.Module):
    """U-Net decoder producing per-pixel class logits at full input resolution."""

    def __init__(self, encoder_channels: list[int], num_classes: int) -> None:
        super().__init__()
        c1, c2, c3, c4 = encoder_channels
        d1, d2, d3 = 128, 64, 32

        self.decoder3 = _DecoderBlock(c4, c3, d1)  # f4 → merge with f3
        self.decoder2 = _DecoderBlock(d1, c2, d2)  # → merge with f2
        self.decoder1 = _DecoderBlock(d2, c1, d3)  # → merge with f1
        self.head = nn.Conv2d(d3, num_classes, 1)

    def forward(
        self,
        features: list[torch.Tensor],
        input_size: tuple[int, int],
    ) -> torch.Tensor:
        """Return (B, num_classes, H, W) logits at full input resolution."""
        f1, f2, f3, f4 = features
        x = self.decoder3(f4, f3)
        x = self.decoder2(x, f2)
        x = self.decoder1(x, f1)
        x = F.interpolate(x, size=input_size, mode="bilinear", align_corners=False)
        return self.head(x)


# ---------------------------------------------------------------------------
# AnomalyHead
# ---------------------------------------------------------------------------

class AnomalyHead(nn.Module):
    """Lightweight decoder producing a (B, 1, H, W) anomaly uncertainty map."""

    def __init__(self, in_channels: int, hidden_channels: int = 64) -> None:
        super().__init__()
        half = max(1, hidden_channels // 2)
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, half, 3, padding=1, bias=False),
            nn.BatchNorm2d(half),
            nn.ReLU(inplace=True),
            nn.Conv2d(half, 1, 1),
        )

    def forward(self, features: list[torch.Tensor]) -> torch.Tensor:
        """Return (B, 1, H, W) anomaly map in [0, 1]."""
        x = features[-1]  # deepest feature (f4, stride 16)
        x = self.conv(x)
        # Upsample to original input resolution (f1 is at stride 2)
        h = features[0].shape[2] * 2
        w = features[0].shape[3] * 2
        x = F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)
        return torch.sigmoid(x)


# ---------------------------------------------------------------------------
# FusionSentinelModel
# ---------------------------------------------------------------------------

class FusionSentinelModel(nn.Module):
    """Top-level multitask model: encoder + segmentation head + anomaly head."""

    def __init__(
        self,
        num_classes: int = 10,
        backbone_width: float = 1.0,
        anomaly_head_channels: int = 64,
    ) -> None:
        super().__init__()
        self.encoder = FusionEncoder(in_channels=6, width_mult=backbone_width)
        enc_ch = self.encoder.out_channels  # [c1, c2, c3, c4]
        self.seg_head = SegmentationHead(encoder_channels=enc_ch, num_classes=num_classes)
        self.anomaly_head = AnomalyHead(
            in_channels=enc_ch[-1],
            hidden_channels=anomaly_head_channels,
        )

    def forward(self, x: torch.Tensor) -> ModelOutput:
        """x: (B, 6, H, W) fused tensor → ModelOutput."""
        H, W = x.shape[2], x.shape[3]
        features = self.encoder(x)
        seg_logits = self.seg_head(features, (H, W))
        anomaly_map = self.anomaly_head(features)
        return ModelOutput(seg_logits=seg_logits, anomaly_map=anomaly_map)
