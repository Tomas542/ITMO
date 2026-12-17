"""Gradio demo. Weights are read from a directory and never created here."""

from __future__ import annotations

import argparse
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import gradio as gr  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from fashiondiff.checkpoint import ArchitectureMismatchError, InferenceBundle, load_inference  # noqa: E402
from fashiondiff.data import CLASS_NAMES, load_fashion_split, tensor_to_pil  # noqa: E402
from fashiondiff.ddpm import ddim_sample  # noqa: E402
from fashiondiff.transforms import TRANSFORM_NAMES, apply_transform, transform_id  # noqa: E402

_SAMPLE_LOCK = threading.Lock()
_DISPLAY_SIZE = 224


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse demo arguments. ``--weights`` points at the read-only checkpoint directory."""
    parser = argparse.ArgumentParser(description="Демо генерации FashionMNIST")
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7860)
    return parser.parse_args(argv)


def build_demo(
    bundle: InferenceBundle,
    images: torch.Tensor,
    labels: torch.Tensor,
    device: torch.device,
    weights_path: Path,
) -> gr.Blocks:
    """Sampling panel for a class and a transform, plus the five transforms of one training image."""
    bundles: list[InferenceBundle] = [bundle]

    def generate(
        class_name: str,
        transform_name: str,
        seed: float | None,
        count: float | None,
        steps: float | None,
    ) -> tuple[list[tuple[Image.Image, str]], str]:
        seed_value, count_value, step_value = _sampling_args(seed, count, steps)
        class_id = _choice_index(class_name, CLASS_NAMES, "класс")
        transform_index = _choice_index(transform_name, TRANSFORM_NAMES, "преобразование")
        class_ids = torch.full((count_value,), class_id, dtype=torch.long, device=device)
        transform_ids = torch.full((count_value,), transform_index, dtype=torch.long, device=device)
        samples = _sample(bundles, device, class_ids, transform_ids, seed_value, step_value)
        gallery = [
            _picture(samples[index], f"{class_name}, {transform_name}, #{index + 1}") for index in range(count_value)
        ]
        status = (
            f"{class_name}, {transform_name}. Seed {seed_value}, шагов {step_value}, изображений {count_value}. "
            f"{_checkpoint_line(bundles[0])}"
        )
        return gallery, status

    def all_classes(
        transform_name: str,
        seed: float | None,
        steps: float | None,
    ) -> tuple[list[tuple[Image.Image, str]], str]:
        seed_value = _require_int(seed, "seed")
        step_value = _require_positive(steps, "шаги DDIM")
        transform_index = _choice_index(transform_name, TRANSFORM_NAMES, "преобразование")
        gallery = [
            _picture(
                _one(bundles, device, class_id, transform_index, seed_value, step_value),
                f"{name}, {transform_name}",
            )
            for class_id, name in enumerate(CLASS_NAMES)
        ]
        status = (
            f"Все классы, преобразование {transform_name}, один и тот же шум, seed {seed_value}, "
            f"шагов {step_value}. {_checkpoint_line(bundles[0])}"
        )
        return gallery, status

    def all_transforms(
        class_name: str,
        seed: float | None,
        steps: float | None,
    ) -> tuple[list[tuple[Image.Image, str]], str]:
        seed_value = _require_int(seed, "seed")
        step_value = _require_positive(steps, "шаги DDIM")
        class_id = _choice_index(class_name, CLASS_NAMES, "класс")
        gallery = [
            _picture(
                _one(bundles, device, class_id, transform_index, seed_value, step_value),
                f"{class_name}, {name}",
            )
            for transform_index, name in enumerate(TRANSFORM_NAMES)
        ]
        status = (
            f"Класс {class_name}, все преобразования, один и тот же шум, seed {seed_value}, "
            f"шагов {step_value}. {_checkpoint_line(bundles[0])}"
        )
        return gallery, status

    def reload_weights() -> str:
        try:
            with _SAMPLE_LOCK:
                bundles[0] = load_inference(weights_path, device)
        except (FileNotFoundError, ArchitectureMismatchError, RuntimeError) as exc:
            raise gr.Error(f"Не удалось прочитать веса: {exc}") from exc
        return _checkpoint_line(bundles[0])

    def show_transforms(index: float | None, seed: float | None) -> list[tuple[Image.Image, str]]:
        index_value = _require_int(index, "индекс")
        seed_value = _require_int(seed, "seed")
        if index_value < 0 or index_value >= int(images.shape[0]):
            raise gr.Error(f"Индекс от 0 до {int(images.shape[0]) - 1}.")
        assigned = transform_id(index_value, seed_value)
        class_id = int(labels[index_value])
        class_name = CLASS_NAMES[class_id] if 0 <= class_id < len(CLASS_NAMES) else str(class_id)
        gallery: list[tuple[Image.Image, str]] = []
        for name_index, name in enumerate(TRANSFORM_NAMES):
            image = apply_transform(images[index_value], name)
            mark = " — назначено" if name_index == assigned else ""
            gallery.append(_picture(image, f"{class_name}, {name}{mark}"))
        return gallery

    with gr.Blocks(title="FashionMNIST DDPM") as demo:
        gr.Markdown(
            """# FashionMNIST: условный DDPM и детерминированный DDIM

Сеть получает класс одежды и тип преобразования. DDIM с η = 0: один и тот же seed шума,
класс и преобразование дают те же изображения. «Все классы» и «Все преобразования»
сравнивают условия на одном и том же шуме. «Обновить веса» перечитывает `model.pt`.
"""
        )
        with gr.Tab("Генерация"):
            with gr.Row():
                with gr.Column(scale=1):
                    class_name = gr.Dropdown(choices=list(CLASS_NAMES), value=CLASS_NAMES[0], label="Класс")
                    transform_name = gr.Dropdown(
                        choices=list(TRANSFORM_NAMES),
                        value="identity",
                        label="Преобразование",
                    )
                    sample_seed = gr.Number(value=bundle.seed, label="Seed шума", precision=0)
                    count = gr.Slider(minimum=1, maximum=64, value=8, step=1, label="Число изображений")
                    steps = gr.Slider(minimum=1, maximum=200, value=50, step=1, label="Шаги DDIM")
                    generate_button = gr.Button("Сгенерировать")
                    classes_button = gr.Button("Все классы")
                    transforms_button = gr.Button("Все преобразования")
                    reload_button = gr.Button("Обновить веса")
                    status = gr.Textbox(label="Статус", lines=3, value=_checkpoint_line(bundle))
                with gr.Column(scale=3):
                    samples = gr.Gallery(label="Сэмплы DDIM", columns=5, height=520)
            generate_inputs = [class_name, transform_name, sample_seed, count, steps]
            generate_button.click(generate, inputs=generate_inputs, outputs=[samples, status])
            classes_button.click(all_classes, inputs=[transform_name, sample_seed, steps], outputs=[samples, status])
            transforms_button.click(all_transforms, inputs=[class_name, sample_seed, steps], outputs=[samples, status])
            reload_button.click(reload_weights, outputs=status)
        with gr.Tab("Преобразования"):
            gr.Markdown(
                "Набор: identity, hflip, rot90, rot180, rot270. "
                f"Назначение: `(index * 1000003 + seed) % 5`. Seed обучения в чекпоинте: `{bundle.seed}`."
            )
            image_index = gr.Number(value=0, label="Индекс обучающего изображения", precision=0)
            assign_seed = gr.Number(value=bundle.seed, label="Seed назначения", precision=0)
            show_button = gr.Button("Показать")
            transforms = gr.Gallery(label="Пять преобразований", columns=5, height=280)
            show_button.click(show_transforms, inputs=[image_index, assign_seed], outputs=transforms)
            demo.load(show_transforms, inputs=[image_index, assign_seed], outputs=transforms)
    return demo


def _sample(
    bundles: list[InferenceBundle],
    device: torch.device,
    class_ids: torch.Tensor,
    transform_ids: torch.Tensor,
    seed: int,
    steps: int,
) -> torch.Tensor:
    bundle = bundles[0]
    with _SAMPLE_LOCK:
        return ddim_sample(
            bundle.model,
            bundle.schedule,
            (int(class_ids.shape[0]), 1, 28, 28),
            steps,
            seed,
            device,
            class_ids,
            transform_ids,
        )


def _one(
    bundles: list[InferenceBundle],
    device: torch.device,
    class_id: int,
    transform_index: int,
    seed: int,
    steps: int,
) -> torch.Tensor:
    """One image. A repeated seed and shape reuse the same initial noise."""
    sample = _sample(
        bundles,
        device,
        torch.tensor([class_id], device=device),
        torch.tensor([transform_index], device=device),
        seed,
        steps,
    )
    return sample[0]


def _picture(image: torch.Tensor, caption: str) -> tuple[Image.Image, str]:
    picture = tensor_to_pil(image).resize((_DISPLAY_SIZE, _DISPLAY_SIZE), Image.Resampling.NEAREST)
    return picture, caption


def _checkpoint_line(bundle: InferenceBundle) -> str:
    return f"Чекпоинт: эпоха {bundle.best_epoch}, val MSE {bundle.best_val_loss:.4f}, seed обучения {bundle.seed}."


def _sampling_args(seed: float | None, count: float | None, steps: float | None) -> tuple[int, int, int]:
    seed_value = _require_int(seed, "seed")
    count_value = _require_int(count, "число изображений")
    step_value = _require_positive(steps, "шаги DDIM")
    if count_value < 1 or count_value > 64:
        raise gr.Error("Число изображений должно быть от 1 до 64.")
    return seed_value, count_value, step_value


def _choice_index(value: str | None, choices: tuple[str, ...], name: str) -> int:
    if value is None:
        raise gr.Error(f"Нужно выбрать: {name}.")
    try:
        return choices.index(value)
    except ValueError as exc:
        known = ", ".join(choices)
        raise gr.Error(f"Неизвестный {name}: {value}. Допустимы: {known}.") from exc


def _require_positive(value: float | None, name: str) -> int:
    number = _require_int(value, name)
    if number < 1:
        raise gr.Error(f"{name} должно быть положительным.")
    return number


def _require_int(value: float | None, name: str) -> int:
    if value is None:
        raise gr.Error(f"Нужно число: {name}.")
    return int(value)


def main(argv: list[str] | None = None) -> None:
    """Load weights and start the server. A missing checkpoint exits without creating files."""
    args = parse_args(argv)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        print("CUDA недоступна", file=sys.stderr)
        raise SystemExit(1)
    weights_path = Path(args.weights) / "model.pt"
    try:
        bundle = load_inference(weights_path, device)
    except (FileNotFoundError, ArchitectureMismatchError) as exc:
        print(exc, file=sys.stderr)
        raise SystemExit(1) from exc
    images, labels = load_fashion_split(Path(args.data_dir), train=True)
    demo = build_demo(bundle, images, labels, device, weights_path)
    demo.launch(server_name=str(args.host), server_port=int(args.port))


if __name__ == "__main__":
    main()
