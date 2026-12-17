"""Noise schedule, UNet shape and deterministic DDIM."""

from __future__ import annotations

import torch

from fashiondiff.ddpm import ddim_sample, ddim_timesteps, diffusion_loss, forward_strip
from fashiondiff.schedule import NoiseSchedule
from fashiondiff.unet import UNet


def test_q_sample_at_zero_matches_x_and_alpha_decreases() -> None:
    schedule = NoiseSchedule.linear(timesteps=10, beta_start=1e-4, beta_end=0.02)
    x0 = torch.randn(2, 1, 8, 8)
    noise = torch.randn_like(x0)
    sampled = schedule.q_sample(x0, torch.zeros(2, dtype=torch.long), noise)
    assert torch.equal(sampled, x0)
    assert schedule.alpha_bars.shape[0] == schedule.timesteps + 1
    assert torch.all(schedule.alpha_bars[1:] < schedule.alpha_bars[:-1])
    strip = forward_strip(schedule, x0[:1], noise[:1], [0, schedule.timesteps])
    assert torch.equal(strip[0], x0[0])
    assert strip.shape == (2, 1, 8, 8)


def test_ddim_timesteps_endpoints() -> None:
    times = ddim_timesteps(1000, 50)
    assert times[0] == 1000
    assert times[-1] == 0
    assert all(left > right for left, right in zip(times, times[1:], strict=False))


def test_unet_output_shape() -> None:
    model = UNet(base_channels=8)
    output = model(torch.randn(2, 1, 28, 28), torch.tensor([0, 5]), torch.tensor([1, 3]), torch.tensor([0, 4]))
    assert output.shape == (2, 1, 28, 28)


def _conditions(batch: int, class_id: int = 0, transform_id: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.full((batch,), class_id, dtype=torch.long),
        torch.full((batch,), transform_id, dtype=torch.long),
    )


def test_ddim_is_deterministic_and_has_no_grad() -> None:
    torch.manual_seed(0)
    model = UNet(base_channels=8)
    model.train()
    schedule = NoiseSchedule.linear(timesteps=8)
    device = torch.device("cpu")
    classes, transforms = _conditions(1)
    first = ddim_sample(model, schedule, (1, 1, 28, 28), 3, 5, device, classes, transforms)
    second = ddim_sample(model, schedule, (1, 1, 28, 28), 3, 5, device, classes, transforms)
    third = ddim_sample(model, schedule, (1, 1, 28, 28), 3, 6, device, classes, transforms)
    assert torch.equal(first, second)
    assert not torch.equal(first, third)
    assert not first.requires_grad
    assert all(parameter.grad is None for parameter in model.parameters())
    loss = diffusion_loss(model, schedule, torch.randn(2, 1, 28, 28), *_conditions(2))
    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_class_and_transform_change_the_sample() -> None:
    torch.manual_seed(0)
    model = UNet(base_channels=8)
    schedule = NoiseSchedule.linear(timesteps=8)
    device = torch.device("cpu")
    shape = (1, 1, 28, 28)
    baseline = ddim_sample(model, schedule, shape, 3, 5, device, *_conditions(1, 0, 0))
    other_class = ddim_sample(model, schedule, shape, 3, 5, device, *_conditions(1, 1, 0))
    other_transform = ddim_sample(model, schedule, shape, 3, 5, device, *_conditions(1, 0, 1))
    assert not torch.equal(baseline, other_class)
    assert not torch.equal(baseline, other_transform)
