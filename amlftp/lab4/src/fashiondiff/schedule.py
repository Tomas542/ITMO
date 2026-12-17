"""Linear β schedule. Index 0 is the clean image, index ``T`` is the noisiest step."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass
class NoiseSchedule:
    """``alpha_bars[t]`` is ᾱ_t. ``alpha_bars[0]`` is 1, so ``q(x_0)`` is ``x`` itself."""

    betas: Tensor
    alpha_bars: Tensor

    @property
    def timesteps(self) -> int:
        """Number of noising steps ``T``. ``alpha_bars`` has length ``T + 1``."""
        return int(self.betas.shape[0])

    @classmethod
    def linear(
        cls,
        timesteps: int = 1000,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
    ) -> NoiseSchedule:
        """Ho et al. linear schedule, with an explicit clean step at ``t = 0``."""
        if timesteps < 1:
            raise ValueError("Число шагов расписания должно быть положительным")
        betas = torch.linspace(beta_start, beta_end, timesteps)
        alpha_bars = torch.cumprod(1.0 - betas, dim=0)
        alpha_bars = torch.cat([torch.ones(1, dtype=betas.dtype), alpha_bars])
        return cls(betas=betas, alpha_bars=alpha_bars)

    def to(self, device: torch.device) -> NoiseSchedule:
        """Copy the buffers to ``device``."""
        return NoiseSchedule(betas=self.betas.to(device), alpha_bars=self.alpha_bars.to(device))

    def q_sample(self, x0: Tensor, t: Tensor, noise: Tensor) -> Tensor:
        """Draw ``q(x_t | x_0)``. ``t`` holds an index per batch element, ``0`` returns ``x0``."""
        alpha_bar = self.alpha_bars[t]
        while alpha_bar.ndim < x0.ndim:
            alpha_bar = alpha_bar.unsqueeze(-1)
        return alpha_bar.sqrt() * x0 + (1.0 - alpha_bar).sqrt() * noise
