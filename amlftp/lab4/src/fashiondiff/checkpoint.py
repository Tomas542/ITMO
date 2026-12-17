"""Checkpoints for resume and for read-only sampling."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import torch
from torch import Tensor, nn

from fashiondiff.config import TrainConfig
from fashiondiff.data import CLASS_NAMES
from fashiondiff.schedule import NoiseSchedule
from fashiondiff.transforms import TRANSFORM_NAMES
from fashiondiff.unet import UNet

N_CLASSES = len(CLASS_NAMES)
N_TRANSFORMS = len(TRANSFORM_NAMES)


class SeedMismatchError(RuntimeError):
    """Resume checkpoint was created with a different seed."""


class ArchitectureMismatchError(RuntimeError):
    """Resume checkpoint was created for a different network or noise schedule."""


@dataclass
class ResumeState:
    """Full training state written to ``weights/last.pt``."""

    completed_epochs: int
    seed: int
    best_val_loss: float
    best_epoch: int
    history: dict[str, list[float]]
    model_state: dict[str, Tensor]
    best_model_state: dict[str, Tensor]
    optimizer_state: dict[str, Any]
    rng: dict[str, Any]
    base_channels: int
    timesteps: int
    beta_start: float
    beta_end: float
    lr: float
    batch_size: int
    n_classes: int
    n_transforms: int


@dataclass
class InferenceBundle:
    """Best weights and the schedule that trained them."""

    model: UNet
    schedule: NoiseSchedule
    seed: int
    best_val_loss: float
    best_epoch: int


def cpu_state_dict(module: nn.Module) -> dict[str, Tensor]:
    """Clone parameters to CPU so a later step cannot mutate the snapshot."""
    return {key: value.detach().cpu().clone() for key, value in module.state_dict().items()}


def save_resume(path: Path, state: ResumeState) -> None:
    """Write ``last.pt``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "completed_epochs": state.completed_epochs,
            "seed": state.seed,
            "best_val_loss": state.best_val_loss,
            "best_epoch": state.best_epoch,
            "history": state.history,
            "model_state": state.model_state,
            "best_model_state": state.best_model_state,
            "optimizer_state": state.optimizer_state,
            "rng": state.rng,
            "base_channels": state.base_channels,
            "timesteps": state.timesteps,
            "beta_start": state.beta_start,
            "beta_end": state.beta_end,
            "lr": state.lr,
            "batch_size": state.batch_size,
            "n_classes": state.n_classes,
            "n_transforms": state.n_transforms,
        },
        path,
    )


def load_resume(path: Path, config: TrainConfig) -> ResumeState:
    """Read ``last.pt``. A different seed or schedule raises."""
    payload = _read(path)
    seed = int(payload["seed"])
    if seed != config.seed:
        raise SeedMismatchError(f"Чекпоинт обучен с seed {seed}, запрошен seed {config.seed}")
    state = ResumeState(
        completed_epochs=int(payload["completed_epochs"]),
        seed=seed,
        best_val_loss=float(payload["best_val_loss"]),
        best_epoch=int(payload["best_epoch"]),
        history=_history(payload["history"]),
        model_state=cast(dict[str, Tensor], payload["model_state"]),
        best_model_state=cast(dict[str, Tensor], payload["best_model_state"]),
        optimizer_state=cast(dict[str, Any], payload["optimizer_state"]),
        rng=cast(dict[str, Any], payload["rng"]),
        base_channels=int(payload["base_channels"]),
        timesteps=int(payload["timesteps"]),
        beta_start=float(payload["beta_start"]),
        beta_end=float(payload["beta_end"]),
        lr=float(payload["lr"]),
        batch_size=int(payload["batch_size"]),
        n_classes=_condition_count(payload, "n_classes", N_CLASSES),
        n_transforms=_condition_count(payload, "n_transforms", N_TRANSFORMS),
    )
    _check_architecture(state, config)
    return state


def save_inference(
    path: Path,
    model_state: dict[str, Tensor],
    config: TrainConfig,
    best_val_loss: float,
    best_epoch: int,
) -> None:
    """Write ``model.pt`` for the demo. The directory is not created if the caller only reads it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model_state,
            "seed": config.seed,
            "base_channels": config.base_channels,
            "timesteps": config.timesteps,
            "beta_start": config.beta_start,
            "beta_end": config.beta_end,
            "best_val_loss": best_val_loss,
            "best_epoch": best_epoch,
            "n_classes": N_CLASSES,
            "n_transforms": N_TRANSFORMS,
        },
        path,
    )


def load_inference(path: Path, device: torch.device) -> InferenceBundle:
    """Rebuild the greedy sampler. A missing file raises ``FileNotFoundError`` and creates nothing."""
    payload = _read(path)
    base_channels = int(payload["base_channels"])
    n_classes = _condition_count(payload, "n_classes", N_CLASSES)
    n_transforms = _condition_count(payload, "n_transforms", N_TRANSFORMS)
    model = UNet(base_channels, n_classes, n_transforms)
    model.load_state_dict(cast(dict[str, Tensor], payload["model_state"]))
    model.to(device)
    model.eval()
    schedule = NoiseSchedule.linear(
        timesteps=int(payload["timesteps"]),
        beta_start=float(payload["beta_start"]),
        beta_end=float(payload["beta_end"]),
    ).to(device)
    return InferenceBundle(
        model=model,
        schedule=schedule,
        seed=int(payload["seed"]),
        best_val_loss=float(payload["best_val_loss"]),
        best_epoch=int(payload["best_epoch"]),
    )


def move_optimizer_to_device(optimizer: torch.optim.Optimizer, device: torch.device) -> None:
    """Move Adam moments loaded on CPU onto the training device."""
    for state in optimizer.state.values():
        for key, value in list(state.items()):
            if isinstance(value, torch.Tensor):
                state[key] = value.to(device)


def _read(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Нет файла весов: {path}")
    return cast(dict[str, Any], torch.load(path, map_location="cpu", weights_only=False))


def _history(value: Any) -> dict[str, list[float]]:
    raw = cast(dict[str, list[Any]], value)
    return {key: [float(item) for item in series] for key, series in raw.items()}


def _condition_count(payload: dict[str, Any], key: str, expected: int) -> int:
    value = payload.get(key)
    if value is None or int(value) != expected:
        raise ArchitectureMismatchError("Нужен чекпоинт с условием на класс и тип преобразования")
    return int(value)


def _check_architecture(state: ResumeState, config: TrainConfig) -> None:
    same_beta = math.isclose(state.beta_start, config.beta_start) and math.isclose(state.beta_end, config.beta_end)
    same_condition = state.n_classes == N_CLASSES and state.n_transforms == N_TRANSFORMS
    if (
        state.base_channels != config.base_channels
        or state.timesteps != config.timesteps
        or not same_beta
        or not same_condition
    ):
        raise ArchitectureMismatchError(
            "Архитектура чекпоинта не совпадает с текущим запуском: "
            f"channels {state.base_channels}, T {state.timesteps}, "
            f"классов {state.n_classes}, преобразований {state.n_transforms}"
        )
