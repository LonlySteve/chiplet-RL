"""
Shared model definitions for the FlexChip stress surrogate.
"""

from __future__ import annotations

from torch import nn
import torch


class ConvBlock(nn.Module):
    """A small convolutional block without batch norm for tiny-batch stability."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class StressSurrogateNet(nn.Module):
    """Simple CNN + MLP fusion model for multi-target stress regression."""

    def __init__(
        self,
        in_channels: int,
        load_dim: int,
        target_dim: int,
        hidden_dim: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.layout_encoder = nn.Sequential(
            ConvBlock(in_channels, 24),
            nn.AvgPool2d(2),
            ConvBlock(24, 48),
            nn.AvgPool2d(2),
            ConvBlock(48, 64),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(64, hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.load_encoder = nn.Sequential(
            nn.Linear(load_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim // 2, hidden_dim // 2),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim + hidden_dim // 2, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, target_dim),
        )

    def forward(self, layout_raster: torch.Tensor, load_vec: torch.Tensor) -> torch.Tensor:
        layout_feat = self.layout_encoder(layout_raster)
        load_feat = self.load_encoder(load_vec)
        fused = torch.cat([layout_feat, load_feat], dim=1)
        return self.head(fused)
