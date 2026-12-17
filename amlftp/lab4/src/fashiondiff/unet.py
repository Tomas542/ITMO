"""Small conditional UNet: time, class and transform embeddings, GroupNorm, resolutions 28, 14 and 7."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def group_count(channels: int) -> int:
    """Largest standard group count that divides ``channels``."""
    for groups in (8, 4, 2, 1):
        if channels % groups == 0:
            return groups
    return 1


class SinusoidalEmbedding(nn.Module):
    """Map a scalar timestep to a fixed sinusoid, as in the DDPM paper."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        if dim % 2 != 0:
            raise ValueError("Размер time embedding должен быть чётным")
        self.dim = dim

    def forward(self, timesteps: Tensor) -> Tensor:
        half = self.dim // 2
        frequencies = torch.exp(
            -math.log(10_000) * torch.arange(half, device=timesteps.device, dtype=torch.float32) / half
        )
        angles = timesteps.to(dtype=torch.float32).unsqueeze(1) * frequencies.unsqueeze(0)
        return torch.cat((angles.sin(), angles.cos()), dim=1)


class ResBlock(nn.Module):
    """Two pre-activation convolutions with an additive time shift."""

    def __init__(self, in_channels: int, out_channels: int, time_dim: int) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(group_count(in_channels), in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.time_proj = nn.Linear(time_dim, out_channels)
        self.norm2 = nn.GroupNorm(group_count(out_channels), out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        if in_channels == out_channels:
            self.skip: nn.Module = nn.Identity()
        else:
            self.skip = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x: Tensor, time_emb: Tensor) -> Tensor:
        hidden = self.conv1(F.silu(self.norm1(x)))
        shift = self.time_proj(F.silu(time_emb))
        hidden = hidden + shift[:, :, None, None]
        hidden = self.conv2(F.silu(self.norm2(hidden)))
        return hidden + self.skip(x)


class UNet(nn.Module):
    """Predict the noise added to a 28×28 grayscale image of a given class and transform."""

    def __init__(self, base_channels: int = 64, n_classes: int = 10, n_transforms: int = 5) -> None:
        super().__init__()
        if base_channels % 2 != 0:
            raise ValueError("base_channels должен быть чётным")
        if n_classes < 1 or n_transforms < 1:
            raise ValueError("Число классов и преобразований должно быть положительным")
        time_dim = base_channels * 4
        self.n_classes = n_classes
        self.n_transforms = n_transforms
        self.time_mlp = nn.Sequential(
            SinusoidalEmbedding(base_channels),
            nn.Linear(base_channels, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        self.class_emb = nn.Embedding(n_classes, time_dim)
        self.transform_emb = nn.Embedding(n_transforms, time_dim)
        self.in_conv = nn.Conv2d(1, base_channels, kernel_size=3, padding=1)
        self.down1 = ResBlock(base_channels, base_channels, time_dim)
        self.pool1 = nn.Conv2d(base_channels, base_channels, kernel_size=4, stride=2, padding=1)
        self.down2 = ResBlock(base_channels, base_channels * 2, time_dim)
        self.pool2 = nn.Conv2d(base_channels * 2, base_channels * 2, kernel_size=4, stride=2, padding=1)
        self.mid = ResBlock(base_channels * 2, base_channels * 4, time_dim)
        self.up1_sample = nn.ConvTranspose2d(base_channels * 4, base_channels * 2, kernel_size=4, stride=2, padding=1)
        self.up1 = ResBlock(base_channels * 4, base_channels * 2, time_dim)
        self.up2_sample = nn.ConvTranspose2d(base_channels * 2, base_channels, kernel_size=4, stride=2, padding=1)
        self.up2 = ResBlock(base_channels * 2, base_channels, time_dim)
        self.out_norm = nn.GroupNorm(group_count(base_channels), base_channels)
        self.out_conv = nn.Conv2d(base_channels, 1, kernel_size=3, padding=1)

    def forward(self, x: Tensor, timesteps: Tensor, class_ids: Tensor, transform_ids: Tensor) -> Tensor:
        """``x`` is ``(B, 1, 28, 28)``. Timestep, class and transform ids are ``(B,)``.

        Class and transform embeddings are added to the time embedding and then fed to every block.
        """
        classes = class_ids.to(device=x.device, dtype=torch.long)
        transforms = transform_ids.to(device=x.device, dtype=torch.long)
        time_emb = self.time_mlp(timesteps) + self.class_emb(classes) + self.transform_emb(transforms)
        skip1 = self.down1(self.in_conv(x), time_emb)
        skip2 = self.down2(self.pool1(skip1), time_emb)
        hidden = self.mid(self.pool2(skip2), time_emb)
        hidden = self.up1(torch.cat((self.up1_sample(hidden), skip2), dim=1), time_emb)
        hidden = self.up2(torch.cat((self.up2_sample(hidden), skip1), dim=1), time_emb)
        return self.out_conv(F.silu(self.out_norm(hidden)))
