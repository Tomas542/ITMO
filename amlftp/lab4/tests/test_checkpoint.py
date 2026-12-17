"""Resume checkpoint: one optimizer step, round-trip and a foreign seed."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from fashiondiff.checkpoint import (
    ArchitectureMismatchError,
    ResumeState,
    SeedMismatchError,
    cpu_state_dict,
    load_inference,
    load_resume,
    save_inference,
    save_resume,
)
from fashiondiff.config import TrainConfig
from fashiondiff.ddpm import diffusion_loss
from fashiondiff.schedule import NoiseSchedule
from fashiondiff.seed import capture_rng_state, set_seed
from fashiondiff.unet import UNet


def _config(seed: int = 0, base_channels: int = 8) -> TrainConfig:
    return TrainConfig(
        seed=seed,
        epochs=1,
        batch_size=4,
        base_channels=base_channels,
        timesteps=8,
        ddim_steps=2,
        val_size=4,
        sample_count=2,
    )


def test_optimizer_step_checkpoint_roundtrip_and_seed_mismatch(tmp_path: Path) -> None:
    set_seed(0)
    config = _config()
    model = UNet(config.base_channels)
    schedule = NoiseSchedule.linear(config.timesteps, config.beta_start, config.beta_end)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    before = [parameter.detach().clone() for parameter in model.parameters()]
    labels = torch.zeros(4, dtype=torch.long)
    transforms = torch.zeros(4, dtype=torch.long)
    loss = diffusion_loss(model, schedule, torch.randn(4, 1, 28, 28), labels, transforms)
    loss.backward()
    optimizer.step()
    assert any(not torch.equal(old, parameter) for old, parameter in zip(before, model.parameters(), strict=True))
    state = ResumeState(
        completed_epochs=1,
        seed=config.seed,
        best_val_loss=0.5,
        best_epoch=1,
        history={"train_loss": [float(loss.detach())], "val_loss": [0.5]},
        model_state=cpu_state_dict(model),
        best_model_state=cpu_state_dict(model),
        optimizer_state=optimizer.state_dict(),
        rng=capture_rng_state(),
        base_channels=config.base_channels,
        timesteps=config.timesteps,
        beta_start=config.beta_start,
        beta_end=config.beta_end,
        lr=config.lr,
        batch_size=config.batch_size,
        n_classes=10,
        n_transforms=5,
    )
    path = tmp_path / "last.pt"
    save_resume(path, state)
    loaded = load_resume(path, config)
    restored = UNet(config.base_channels)
    restored.load_state_dict(loaded.model_state)
    for left, right in zip(model.parameters(), restored.parameters(), strict=True):
        assert torch.equal(left, right)
    restored_optimizer = torch.optim.Adam(restored.parameters(), lr=config.lr)
    restored_optimizer.load_state_dict(loaded.optimizer_state)
    next_loss = diffusion_loss(restored, schedule, torch.randn(4, 1, 28, 28), labels, transforms)
    next_loss.backward()
    restored_optimizer.step()
    with pytest.raises(SeedMismatchError, match="seed"):
        load_resume(path, _config(seed=1))
    with pytest.raises(ArchitectureMismatchError):
        load_resume(path, _config(base_channels=16))


def test_inference_roundtrip(tmp_path: Path) -> None:
    config = _config(seed=2)
    model = UNet(config.base_channels)
    path = tmp_path / "model.pt"
    save_inference(path, cpu_state_dict(model), config, best_val_loss=0.25, best_epoch=1)
    bundle = load_inference(path, torch.device("cpu"))
    assert bundle.seed == 2
    assert bundle.schedule.timesteps == config.timesteps
    for left, right in zip(model.parameters(), bundle.model.parameters(), strict=True):
        assert torch.equal(left, right)
    missing = tmp_path / "missing.pt"
    with pytest.raises(FileNotFoundError, match="Нет файла весов"):
        load_inference(missing, torch.device("cpu"))
    assert not missing.exists()
    old = tmp_path / "old.pt"
    torch.save({"base_channels": 8, "timesteps": 8, "beta_start": 1e-4, "beta_end": 0.02}, old)
    with pytest.raises(ArchitectureMismatchError, match="условием"):
        load_inference(old, torch.device("cpu"))
