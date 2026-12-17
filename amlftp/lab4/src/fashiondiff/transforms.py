"""Closed set of exact pixel transforms. The choice depends only on the index and the seed."""

from __future__ import annotations

import torch
from torch import Tensor

TRANSFORM_NAMES: tuple[str, ...] = ("identity", "hflip", "rot90", "rot180", "rot270")
INDEX_MULTIPLIER = 1_000_003


def transform_id(index: int, seed: int, n_transforms: int | None = None) -> int:
    """Stable id in ``0 .. n-1``. The same pair ``(index, seed)`` always returns the same id."""
    count = len(TRANSFORM_NAMES) if n_transforms is None else n_transforms
    if count <= 0:
        raise ValueError("Число преобразований должно быть положительным")
    return (index * INDEX_MULTIPLIER + seed) % count


def apply_transform(image: Tensor, name: str) -> Tensor:
    """Flip or rotate ``image`` by exact pixels. ``image`` is ``(..., H, W)``."""
    if name == "identity":
        return image
    if name == "hflip":
        return image.flip(-1)
    if name == "rot90":
        return torch.rot90(image, 1, dims=(-2, -1))
    if name == "rot180":
        return torch.rot90(image, 2, dims=(-2, -1))
    if name == "rot270":
        return torch.rot90(image, 3, dims=(-2, -1))
    known = ", ".join(TRANSFORM_NAMES)
    raise ValueError(f"Неизвестное преобразование: {name}. Допустимы: {known}")
