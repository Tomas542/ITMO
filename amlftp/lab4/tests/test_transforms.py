"""Deterministic transform set."""

from __future__ import annotations

import torch

from fashiondiff.data import TransformedFashionMNIST, tensor_to_pil
from fashiondiff.transforms import TRANSFORM_NAMES, apply_transform, transform_id


def test_transform_id_is_stable_and_in_range() -> None:
    assert transform_id(4, 42) == transform_id(4, 42)
    assert 0 <= transform_id(4, 42) < len(TRANSFORM_NAMES)
    ids = {transform_id(index, 42) for index in range(len(TRANSFORM_NAMES))}
    assert ids == set(range(len(TRANSFORM_NAMES)))


def test_only_the_five_ops_and_they_are_involutions() -> None:
    image = torch.zeros(1, 4, 4)
    image[0, 0, 0] = 1.0
    image[0, 1, 2] = -0.5
    flipped = apply_transform(image, "hflip")
    assert not torch.equal(flipped, image)
    assert torch.equal(apply_transform(flipped, "hflip"), image)
    rotated = image
    for _ in range(4):
        rotated = apply_transform(rotated, "rot90")
    assert torch.equal(rotated, image)
    assert torch.equal(apply_transform(image, "rot180"), apply_transform(apply_transform(image, "rot90"), "rot90"))
    assert torch.equal(apply_transform(image, "identity"), image)
    for name in TRANSFORM_NAMES:
        assert apply_transform(image, name).shape == image.shape


def test_unknown_transform_is_rejected() -> None:
    try:
        apply_transform(torch.zeros(1, 2, 2), "blur")
    except ValueError as exc:
        assert "blur" in str(exc)
    else:
        raise AssertionError("ожидался ValueError")


def test_dataset_applies_the_assigned_transform_without_rng() -> None:
    images = torch.randn(6, 1, 28, 28)
    labels = torch.arange(6)
    dataset = TransformedFashionMNIST(images, labels, seed=3)
    for index in range(len(dataset)):
        transformed, label, chosen = dataset[index]
        expected = apply_transform(images[index], TRANSFORM_NAMES[transform_id(index, 3)])
        assert torch.equal(transformed, expected)
        assert label == index
        assert chosen == transform_id(index, 3)
    torch.manual_seed(0)
    first = dataset[2][0]
    torch.manual_seed(1)
    second = dataset[2][0]
    assert torch.equal(first, second)


def test_tensor_to_pil_endpoints() -> None:
    image = torch.tensor([[[-1.0, 1.0], [0.0, 0.0]]])
    rendered = tensor_to_pil(image)
    assert rendered.mode == "L"
    assert rendered.size == (2, 2)
    assert rendered.getpixel((0, 0)) == 0
    assert rendered.getpixel((1, 0)) == 255
