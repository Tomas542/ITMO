"""FashionMNIST in ``[-1, 1]`` with one deterministic transform per index."""

from __future__ import annotations

from pathlib import Path

import torch
import torchvision
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset

from fashiondiff.transforms import TRANSFORM_NAMES, apply_transform, transform_id

CLASS_NAMES: tuple[str, ...] = (
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
)


def load_fashion_split(root: Path, train: bool) -> tuple[Tensor, Tensor]:
    """Load one official split. Pixels are float32 in ``[-1, 1]``, shape ``(N, 1, 28, 28)``."""
    root.mkdir(parents=True, exist_ok=True)
    dataset = torchvision.datasets.FashionMNIST(root=str(root), train=train, download=True)
    images = dataset.data.to(dtype=torch.float32).unsqueeze(1)
    images = images / 255.0 * 2.0 - 1.0
    labels = dataset.targets.to(dtype=torch.long)
    return images, labels


class TransformedFashionMNIST(Dataset[tuple[Tensor, int, int]]):
    """Apply the transform assigned to each index. ``__getitem__`` does not touch a generator.

    Each item is the image, the FashionMNIST class id and the transform id.
    """

    def __init__(self, images: Tensor, labels: Tensor, seed: int) -> None:
        if images.shape[0] != labels.shape[0]:
            raise ValueError("Число изображений и меток не совпадает")
        self.images = images
        self.labels = labels
        self.seed = seed

    def __len__(self) -> int:
        return int(self.images.shape[0])

    def __getitem__(self, index: int) -> tuple[Tensor, int, int]:
        chosen = transform_id(index, self.seed)
        image = apply_transform(self.images[index], TRANSFORM_NAMES[chosen]).contiguous()
        return image, int(self.labels[index]), chosen


def tensor_to_pil(image: Tensor) -> Image.Image:
    """Convert one grayscale tensor in ``[-1, 1]`` to an 8-bit PIL image."""
    scaled = image.detach().cpu().clamp(-1, 1)
    scaled = ((scaled + 1.0) * 127.5).round().to(dtype=torch.uint8).squeeze()
    return Image.fromarray(scaled.numpy(), mode="L")
