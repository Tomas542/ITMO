"""Train the epsilon network and write the comparison figures."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import torch
from torch import Tensor
from torch.utils.data import DataLoader

from fashiondiff.checkpoint import (
    ResumeState,
    cpu_state_dict,
    load_resume,
    move_optimizer_to_device,
    save_inference,
    save_resume,
)
from fashiondiff.config import TrainConfig
from fashiondiff.data import CLASS_NAMES, TransformedFashionMNIST, load_fashion_split
from fashiondiff.ddpm import ddim_sample, diffusion_loss, forward_strip
from fashiondiff.report import ReportData, write_reports
from fashiondiff.schedule import NoiseSchedule
from fashiondiff.seed import capture_rng_state, restore_rng_state, set_seed
from fashiondiff.transforms import TRANSFORM_NAMES, apply_transform, transform_id
from fashiondiff.unet import UNet


def train(
    config: TrainConfig,
    device: torch.device,
    data_dir: Path,
    weights_dir: Path,
    reports_dir: Path,
    resume: Path | None = None,
    log: Callable[[str], None] | None = None,
) -> Path:
    """Fix the seed, train, and write ``reports/report.html``. Returns that path."""
    write = log if log is not None else (lambda text: print(text, flush=True))
    if config.epochs < 1:
        raise ValueError("Число эпох должно быть положительным")
    set_seed(config.seed)
    write(f"Seed зафиксирован: {config.seed}")
    write(f"Устройство: {device_name(device)}")

    train_images, train_labels = load_fashion_split(data_dir, train=True)
    test_images, test_labels = load_fashion_split(data_dir, train=False)
    val_size = min(config.val_size, int(test_images.shape[0]))
    train_set = TransformedFashionMNIST(train_images, train_labels, config.seed)
    val_set = TransformedFashionMNIST(test_images[:val_size], test_labels[:val_size], config.seed)
    # num_workers=0 keeps the shuffle on the process whose RNG is checkpointed.
    train_loader = DataLoader(train_set, batch_size=config.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=config.batch_size, shuffle=False, num_workers=0)

    model = UNet(config.base_channels).to(device)
    schedule = NoiseSchedule.linear(config.timesteps, config.beta_start, config.beta_end).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    write(f"Параметров: {parameter_count}")

    start_epoch = 0
    best_val_loss = float("inf")
    best_epoch = 0
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    best_state = cpu_state_dict(model)

    if resume is not None:
        state = load_resume(resume, config)
        model.load_state_dict(state.model_state)
        optimizer.load_state_dict(state.optimizer_state)
        move_optimizer_to_device(optimizer, device)
        restore_rng_state(state.rng)
        start_epoch = state.completed_epochs
        best_val_loss = state.best_val_loss
        best_epoch = state.best_epoch
        history = state.history
        best_state = state.best_model_state
        write(f"Возобновление с эпохи {start_epoch}")

    for epoch in range(start_epoch, config.epochs):
        train_loss = epoch_loss(model, train_loader, schedule, optimizer, device, train=True)
        val_loss = epoch_loss(model, val_loader, schedule, optimizer, device, train=False)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        completed = epoch + 1
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = completed
            best_state = cpu_state_dict(model)
            save_inference(weights_dir / "model.pt", best_state, config, best_val_loss, best_epoch)
        save_resume(
            weights_dir / "last.pt",
            ResumeState(
                completed_epochs=completed,
                seed=config.seed,
                best_val_loss=best_val_loss,
                best_epoch=best_epoch,
                history=history,
                model_state=cpu_state_dict(model),
                best_model_state=best_state,
                optimizer_state=optimizer.state_dict(),
                rng=capture_rng_state(),
                base_channels=config.base_channels,
                timesteps=config.timesteps,
                beta_start=config.beta_start,
                beta_end=config.beta_end,
                lr=config.lr,
                batch_size=config.batch_size,
                n_classes=len(CLASS_NAMES),
                n_transforms=len(TRANSFORM_NAMES),
            ),
        )
        write(
            f"Эпоха {completed}/{config.epochs}: train {train_loss:.4f}, val {val_loss:.4f}, "
            f"лучшая {best_val_loss:.4f} (эпоха {best_epoch})"
        )

    model.load_state_dict(best_state)
    model.to(device)
    return _write_report(
        config,
        device,
        model,
        schedule,
        reports_dir,
        history,
        best_epoch,
        best_val_loss,
        int(train_images.shape[0]),
        val_size,
        test_images,
        test_labels,
        None if resume is None else str(resume),
    )


def epoch_loss(
    model: UNet,
    loader: DataLoader[tuple[Tensor, int, int]],
    schedule: NoiseSchedule,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    train: bool,
) -> float:
    """Mean epsilon MSE over one pass. Validation still draws a random timestep."""
    model.train(train)
    total = 0.0
    seen = 0
    for images_batch, labels_batch, transforms_batch in loader:
        images = images_batch.to(device)
        labels = torch.as_tensor(labels_batch, device=device, dtype=torch.long)
        transform_ids = torch.as_tensor(transforms_batch, device=device, dtype=torch.long)
        if train:
            optimizer.zero_grad(set_to_none=True)
            loss = diffusion_loss(model, schedule, images, labels, transform_ids)
            loss.backward()
            optimizer.step()
        else:
            with torch.inference_mode():
                loss = diffusion_loss(model, schedule, images, labels, transform_ids)
        total += float(loss.item()) * int(images.shape[0])
        seen += int(images.shape[0])
    if seen == 0:
        raise RuntimeError("Пустой загрузчик данных")
    return total / seen


def device_name(device: torch.device) -> str:
    """Human-readable accelerator name."""
    if device.type == "cuda" and torch.cuda.is_available():
        index = device.index if device.index is not None else torch.cuda.current_device()
        return torch.cuda.get_device_name(index)
    return "CPU"


def _write_report(
    config: TrainConfig,
    device: torch.device,
    model: UNet,
    schedule: NoiseSchedule,
    reports_dir: Path,
    history: dict[str, list[float]],
    best_epoch: int,
    best_val_loss: float,
    train_size: int,
    val_size: int,
    test_images: Tensor,
    test_labels: Tensor,
    resumed_from: str | None,
) -> Path:
    example_index = 0
    assigned_id = transform_id(example_index, config.seed)
    assigned = TRANSFORM_NAMES[assigned_id]
    raw = test_images[example_index]
    transforms = torch.stack([apply_transform(raw, name) for name in TRANSFORM_NAMES])
    example = apply_transform(raw, assigned).unsqueeze(0).to(device)
    generator = torch.Generator(device=device)
    generator.manual_seed(config.seed)
    noise = torch.randn(example.shape, device=device, generator=generator)
    times = _even_times(config.timesteps, 6)
    forward = forward_strip(schedule, example, noise, times).cpu()
    frames: list[Tensor] = []
    frame_times: list[int] = []
    class_count = len(CLASS_NAMES)
    class_ids = torch.arange(class_count, device=device)
    identity = torch.zeros(class_count, dtype=torch.long, device=device)
    samples = ddim_sample(
        model,
        schedule,
        (class_count, 1, 28, 28),
        config.ddim_steps,
        config.seed,
        device,
        class_ids,
        identity,
    ).cpu()
    sample_captions = [f"{name}, identity" for name in CLASS_NAMES]
    label_id = int(test_labels[example_index])
    transform_ids = torch.arange(len(TRANSFORM_NAMES), device=device)
    one_class = torch.full((len(TRANSFORM_NAMES),), label_id, device=device, dtype=torch.long)
    conditions = ddim_sample(
        model,
        schedule,
        (len(TRANSFORM_NAMES), 1, 28, 28),
        config.ddim_steps,
        config.seed,
        device,
        one_class,
        transform_ids,
    ).cpu()
    ddim_sample(
        model,
        schedule,
        (1, 1, 28, 28),
        config.ddim_steps,
        config.seed,
        device,
        torch.tensor([label_id], device=device),
        torch.tensor([assigned_id], device=device),
        frames=frames,
        frame_times=frame_times,
    )
    picked = _even_indexes(len(frames), 8)
    trajectory = torch.stack([frames[index] for index in picked])
    trajectory_times = [frame_times[index] for index in picked]
    label = CLASS_NAMES[label_id] if 0 <= label_id < len(CLASS_NAMES) else str(label_id)
    data = ReportData(
        seed=config.seed,
        epochs=config.epochs,
        completed_epochs=len(history["train_loss"]),
        best_epoch=best_epoch,
        best_val_loss=best_val_loss,
        device_name=device_name(device),
        timesteps=config.timesteps,
        ddim_steps=config.ddim_steps,
        base_channels=config.base_channels,
        assigned_transform=assigned,
        example_index=example_index,
        example_label=label,
        train_size=train_size,
        val_size=val_size,
        history=history,
        resumed_from=resumed_from,
        condition_title=f"Один класс {label}, seed шума {config.seed}, пять типов преобразования",
    )
    return write_reports(
        data,
        reports_dir,
        samples,
        transforms,
        forward,
        times,
        trajectory,
        trajectory_times,
        sample_captions=sample_captions,
        conditions=conditions,
        condition_captions=list(TRANSFORM_NAMES),
    )


def _even_times(timesteps: int, count: int) -> list[int]:
    grid = torch.linspace(0.0, float(timesteps), count).round().to(dtype=torch.long)
    times: list[int] = []
    for value in grid.tolist():
        current = int(value)
        if not times or current != times[-1]:
            times.append(current)
    return times


def _even_indexes(length: int, count: int) -> list[int]:
    if length <= count:
        return list(range(length))
    return [round(i * (length - 1) / (count - 1)) for i in range(count)]
