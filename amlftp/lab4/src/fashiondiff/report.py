"""Markdown and HTML report with the sample grids."""

from __future__ import annotations

import html
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg", force=True)

import matplotlib.pyplot as plt  # noqa: E402
from torch import Tensor  # noqa: E402

from fashiondiff.transforms import INDEX_MULTIPLIER, TRANSFORM_NAMES  # noqa: E402


@dataclass(frozen=True)
class ReportData:
    """Numbers and captions written next to the figures."""

    seed: int
    epochs: int
    completed_epochs: int
    best_epoch: int
    best_val_loss: float
    device_name: str
    timesteps: int
    ddim_steps: int
    base_channels: int
    assigned_transform: str
    example_index: int
    example_label: str
    train_size: int
    val_size: int
    history: dict[str, list[float]]
    resumed_from: str | None
    condition_title: str | None = None


def write_reports(
    data: ReportData,
    reports_dir: Path,
    samples: Tensor,
    transforms: Tensor,
    forward: Tensor,
    forward_times: list[int],
    trajectory: Tensor,
    trajectory_times: list[int],
    sample_captions: Sequence[str] | None = None,
    conditions: Tensor | None = None,
    condition_captions: Sequence[str] | None = None,
) -> Path:
    """Write ``report.md``, ``report.html`` and ``figures``. Returns the HTML path."""
    figures = reports_dir / "figures"
    plot_loss(data.history, figures / "loss.png")
    plot_grid(
        samples,
        figures / "samples.png",
        f"DDIM, η = 0, seed {data.seed}, шагов {data.ddim_steps}, преобразование identity",
        captions=sample_captions,
        columns=5 if sample_captions is not None and len(sample_captions) > 4 else 4,
    )
    if conditions is not None and condition_captions is not None and data.condition_title is not None:
        plot_strip(conditions, list(condition_captions), figures / "conditions.png", data.condition_title)
    transform_titles = [f"{name} (назначено)" if name == data.assigned_transform else name for name in TRANSFORM_NAMES]
    plot_strip(transforms, transform_titles, figures / "transforms.png", "Пять детерминированных преобразований")
    plot_strip(forward, [f"t = {t}" for t in forward_times], figures / "forward.png", "Прямой процесс")
    plot_strip(
        trajectory,
        [f"t = {t}" for t in trajectory_times],
        figures / "trajectory.png",
        "Траектория DDIM от шума к изображению",
    )
    (reports_dir / "report.md").write_text(render_markdown(data), encoding="utf-8")
    html_path = reports_dir / "report.html"
    html_path.write_text(render_html(data), encoding="utf-8")
    return html_path


def render_markdown(data: ReportData) -> str:
    """Russian Markdown report."""
    train_last = _last(data.history, "train_loss")
    val_last = _last(data.history, "val_loss")
    names = ", ".join(f"`{name}`" for name in TRANSFORM_NAMES)
    lines = [
        "# Отчёт: DDPM для FashionMNIST",
        "",
        "## Воспроизведение",
        "",
        f"- Seed зафиксирован до загрузки данных и инициализации сети: `{data.seed}`",
        f"- Устройство: {data.device_name}",
        f"- Ширина UNet: {data.base_channels}, эпох запрошено: {data.epochs}, завершено: {data.completed_epochs}",
        f"- Лучшая эпоха по val MSE: {data.best_epoch}, значение {data.best_val_loss:.4f}",
        f"- Последняя эпоха: train MSE {train_last:.4f}, val MSE {val_last:.4f}",
        f"- Расписание: линейное β, T = {data.timesteps}. Сеть предсказывает шум ε",
        "- Условие генерации: класс FashionMNIST и тип преобразования. "
        "Их эмбеддинги складываются с time embedding",
        f"- Сэмплер отчёта и демо: DDIM, {data.ddim_steps} шагов, η = 0. "
        "Один и тот же seed шума, класс и преобразование дают те же изображения",
        f"- Возобновление: {data.resumed_from or 'нет'}",
        "",
        "## Данные и преобразования",
        "",
        f"Обучающая часть FashionMNIST, {data.train_size} изображений 28×28, пиксели в [-1, 1]. "
        f"Валидация — первые {data.val_size} изображений тестовой части, без случайного разбиения.",
        "",
        f"Каждому индексу на всю работу назначено одно преобразование из набора {names}:",
        "",
        f"`(index * {INDEX_MULTIPLIER} + seed) % {len(TRANSFORM_NAMES)}`",
        "",
        "Выбор не читает генератор случайных чисел и не меняется между эпохами. "
        f"Ниже тестовое изображение {data.example_index}, класс {data.example_label}. "
        f"Для этого индекса назначено `{data.assigned_transform}`.",
        "",
        "## Результаты",
        "",
        "![Кривая обучения](figures/loss.png)",
        "",
        "![Сэмплы DDIM по классам](figures/samples.png)",
        "",
        *_condition_lines(data),
        "![Преобразования](figures/transforms.png)",
        "",
        "![Прямой процесс](figures/forward.png)",
        "",
        "![Траектория DDIM](figures/trajectory.png)",
        "",
    ]
    return "\n".join(lines)


def render_html(data: ReportData) -> str:
    """Standalone HTML with the same figures and numbers."""
    train_last = _last(data.history, "train_loss")
    val_last = _last(data.history, "val_loss")
    names = ", ".join(html.escape(name) for name in TRANSFORM_NAMES)
    return f"""<!DOCTYPE html>
<html lang="ru">
<head>
  <meta charset="utf-8">
  <title>Отчёт: DDPM для FashionMNIST</title>
  <style>
    body {{ font-family: sans-serif; margin: 2rem auto; max-width: 980px; line-height: 1.45; }}
    img {{ max-width: 100%; }}
    code {{ background: #f4f4f4; padding: 0.1rem 0.3rem; }}
  </style>
</head>
<body>
  <h1>Отчёт: DDPM для FashionMNIST</h1>
  <h2>Воспроизведение</h2>
  <ul>
    <li>Seed зафиксирован до загрузки данных и инициализации сети: {data.seed}</li>
    <li>Устройство: {html.escape(data.device_name)}</li>
    <li>Ширина UNet: {data.base_channels}</li>
    <li>Эпох запрошено: {data.epochs}, завершено: {data.completed_epochs}</li>
    <li>Лучшая эпоха по val MSE: {data.best_epoch}, значение {data.best_val_loss:.4f}</li>
    <li>Последняя эпоха: train MSE {train_last:.4f}, val MSE {val_last:.4f}</li>
    <li>Расписание: линейное β, T = {data.timesteps}. Сеть предсказывает шум ε</li>
    <li>Условие генерации: класс FashionMNIST и тип преобразования</li>
    <li>Сэмплер: DDIM, {data.ddim_steps} шагов, η = 0</li>
    <li>Возобновление: {html.escape(data.resumed_from or "нет")}</li>
  </ul>
  <h2>Данные и преобразования</h2>
  <p>Обучающая часть FashionMNIST, {data.train_size} изображений 28×28, пиксели в [-1, 1].
  Валидация — первые {data.val_size} изображений тестовой части.</p>
  <p>Набор: {names}. Индекс преобразования
  <code>(index * {INDEX_MULTIPLIER} + seed) % {len(TRANSFORM_NAMES)}</code>.</p>
  <p>Тестовое изображение {data.example_index}, класс {html.escape(data.example_label)}.
  Назначено <code>{html.escape(data.assigned_transform)}</code>.</p>
  <h2>Результаты</h2>
  <img src="figures/loss.png" alt="Кривая обучения">
  <img src="figures/samples.png" alt="Сэмплы DDIM по классам">
  {_condition_html(data)}
  <img src="figures/transforms.png" alt="Преобразования">
  <img src="figures/forward.png" alt="Прямой процесс">
  <img src="figures/trajectory.png" alt="Траектория DDIM">
</body>
</html>
"""


def plot_loss(history: dict[str, list[float]], path: Path) -> None:
    """Train and validation MSE by epoch."""
    figure, axis = plt.subplots(figsize=(7, 4))
    epochs = list(range(1, len(history.get("train_loss", [])) + 1))
    axis.plot(epochs, history.get("train_loss", []), marker="o", label="Обучение")
    axis.plot(epochs, history.get("val_loss", []), marker="o", label="Валидация")
    axis.set_xlabel("Эпоха")
    axis.set_ylabel("MSE")
    axis.set_title("Кривая обучения")
    axis.legend()
    _save(figure, path)


def plot_grid(
    images: Tensor,
    path: Path,
    title: str,
    columns: int = 4,
    captions: Sequence[str] | None = None,
) -> None:
    """Gray grid of images in ``[-1, 1]``."""
    count = int(images.shape[0])
    rows = max(1, math_ceil(count, columns))
    figure = plt.figure(figsize=(columns * 1.6, rows * 1.8))
    for index in range(rows * columns):
        axis = figure.add_subplot(rows, columns, index + 1)
        if index < count:
            _show(axis, images[index])
            if captions is not None:
                axis.set_title(captions[index], fontsize=7)
        else:
            axis.axis("off")
    figure.suptitle(title)
    _save(figure, path)


def plot_strip(images: Tensor, titles: list[str], path: Path, title: str) -> None:
    """One row of captioned images."""
    count = int(images.shape[0])
    figure = plt.figure(figsize=(max(count, 1) * 1.8, 2.4))
    for index in range(count):
        axis = figure.add_subplot(1, count, index + 1)
        _show(axis, images[index])
        axis.set_title(titles[index], fontsize=8)
    figure.suptitle(title)
    _save(figure, path)


def _show(axis: plt.Axes, image: Tensor) -> None:
    scaled = image.detach().cpu().clamp(-1, 1)
    scaled = ((scaled + 1.0) / 2.0).squeeze()
    axis.imshow(np.asarray(scaled.numpy()), cmap="gray", vmin=0.0, vmax=1.0)
    axis.set_xticks([])
    axis.set_yticks([])


def _save(figure: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(figure)


def _condition_lines(data: ReportData) -> list[str]:
    if data.condition_title is None:
        return []
    return ["![Условие по преобразованию](figures/conditions.png)", ""]


def _condition_html(data: ReportData) -> str:
    if data.condition_title is None:
        return ""
    return '<img src="figures/conditions.png" alt="Условие по преобразованию">'


def _last(history: dict[str, list[float]], key: str) -> float:
    series = history.get(key, [])
    if not series:
        return float("nan")
    return series[-1]


def math_ceil(count: int, columns: int) -> int:
    """Rows needed to place ``count`` cells."""
    return (count + columns - 1) // columns
