"""Epsilon MSE loss and deterministic DDIM (η = 0)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from fashiondiff.schedule import NoiseSchedule
from fashiondiff.unet import UNet


def diffusion_loss(
    model: UNet,
    schedule: NoiseSchedule,
    x0: Tensor,
    class_ids: Tensor,
    transform_ids: Tensor,
) -> Tensor:
    """MSE between the true noise and the UNet prediction at a random step ``t > 0``.

    ``class_ids`` and ``transform_ids`` have one entry per image.
    """
    batch = x0.shape[0]
    timesteps = torch.randint(1, schedule.timesteps + 1, (batch,), device=x0.device)
    noise = torch.randn_like(x0)
    noisy = schedule.q_sample(x0, timesteps, noise)
    return F.mse_loss(model(noisy, timesteps, class_ids, transform_ids), noise)


def ddim_timesteps(timesteps: int, steps: int) -> list[int]:
    """Strictly decreasing indices from ``T`` to ``0`` inclusive."""
    if steps < 1:
        raise ValueError("Число шагов DDIM должно быть положительным")
    if timesteps < 1:
        raise ValueError("Длина расписания должна быть положительной")
    grid = torch.linspace(float(timesteps), 0.0, steps + 1).round().to(dtype=torch.long)
    times: list[int] = []
    for value in grid.tolist():
        current = int(value)
        if not times or current < times[-1]:
            times.append(current)
    if times[0] != timesteps:
        times.insert(0, timesteps)
    if times[-1] != 0:
        times.append(0)
    return times


def forward_strip(schedule: NoiseSchedule, x0: Tensor, noise: Tensor, times: list[int]) -> Tensor:
    """Stack ``q(x_t | x_0)`` for each ``t`` in ``times``. ``x0`` has a batch dimension."""
    frames: list[Tensor] = []
    for timestep in times:
        index = torch.full((x0.shape[0],), timestep, dtype=torch.long, device=x0.device)
        frames.append(schedule.q_sample(x0, index, noise))
    return torch.cat(frames, dim=0)


@torch.inference_mode()
def ddim_sample(
    model: UNet,
    schedule: NoiseSchedule,
    shape: tuple[int, ...],
    steps: int,
    seed: int,
    device: torch.device,
    class_ids: Tensor,
    transform_ids: Tensor,
    frames: list[Tensor] | None = None,
    frame_times: list[int] | None = None,
) -> Tensor:
    r"""Draw images with η = 0 for the given class and transform of each row.

    The same weights, shape, conditions and seed always return the same tensor.
    When ``frames`` is given, it receives CPU copies of the state at every visited timestep,
    starting from the initial noise. ``frame_times`` receives those timestep indices.

    The clean image recovered at the current step is
    \[\hat{x}_0 = \frac{x_t - \sqrt{1 - \bar{\alpha}_t}\,\epsilon_\theta(x_t, t)}{\sqrt{\bar{\alpha}_t}}.\]
    """
    if class_ids.shape[0] != shape[0] or transform_ids.shape[0] != shape[0]:
        raise ValueError("Число меток класса и преобразований должно совпадать с размером батча")
    classes = class_ids.to(device=device, dtype=torch.long)
    transforms = transform_ids.to(device=device, dtype=torch.long)
    model.eval()
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    current = torch.randn(shape, device=device, generator=generator)
    times = ddim_timesteps(schedule.timesteps, steps)
    _keep(frames, frame_times, current, times[0])

    for t_cur, t_prev in zip(times[:-1], times[1:], strict=True):
        t_batch = torch.full((shape[0],), t_cur, device=device, dtype=torch.long)
        predicted_noise = model(current, t_batch, classes, transforms)
        alpha_cur = schedule.alpha_bars[t_cur]
        alpha_prev = schedule.alpha_bars[t_prev]
        predicted_x0 = (current - (1.0 - alpha_cur).sqrt() * predicted_noise) / alpha_cur.sqrt().clamp(min=1e-8)
        predicted_x0 = predicted_x0.clamp(-1.0, 1.0)
        current = alpha_prev.sqrt() * predicted_x0 + (1.0 - alpha_prev).sqrt() * predicted_noise
        _keep(frames, frame_times, current, t_prev)
    return current


def _keep(frames: list[Tensor] | None, frame_times: list[int] | None, image: Tensor, timestep: int) -> None:
    if frames is None:
        return
    frames.append(image.detach().cpu())
    if frame_times is not None:
        frame_times.append(timestep)
