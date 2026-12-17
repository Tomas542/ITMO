"""Hyper-parameters of one training run."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TrainConfig:
    """Defaults reproduce the reported FashionMNIST run."""

    seed: int = 42
    epochs: int = 20
    batch_size: int = 128
    lr: float = 2e-4
    base_channels: int = 64
    timesteps: int = 1000
    beta_start: float = 1e-4
    beta_end: float = 0.02
    val_size: int = 1000
    ddim_steps: int = 50
    sample_count: int = 16
