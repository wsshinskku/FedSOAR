"""Offline image fixtures for label ordering, transforms and held-out metadata."""

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import Dataset

from fedsoar.config import DataConfig
from fedsoar.data import datasets as images
from fedsoar.data.datasets import (
    DIGIT_DOMAINS,
    STL_LABELS,
    ClientDataset,
    apply_domain_shift,
    build_datasets,
)


def _write(path: Path, value: int = 128, mode: str = "RGB") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    color = (value,) * 3 if mode == "RGB" else value
    Image.new(mode, (13, 15), color).save(path)


def test_digits_five_rgb_domains_and_normalization(tmp_path: Path) -> None:
    for domain in reversed(DIGIT_DOMAINS):
        for split, intensity in [("train", 255), ("test", 0)]:
            for digit in range(10):
                directory = domain.upper().replace("-", "_")
                mode = "L" if digit % 2 == 0 else "RGB"
                _write(tmp_path / directory / split / str(digit) / "1.png", intensity, mode)
    config = DataConfig(
        name="digits_five", root=str(tmp_path), partition="dirichlet", image_size=28
    )
    bundle = build_datasets(config, seed=3)
    assert bundle.num_classes == 10
    assert len(bundle.train) == len(bundle.test) == 50
    for split in ("train", "test"):
        np.testing.assert_array_equal(getattr(bundle, f"{split}_domains"), np.repeat(range(5), 10))
        np.testing.assert_array_equal(getattr(bundle, f"{split}_targets"), np.tile(range(10), 5))
    view = ClientDataset(bundle.train, [1, 20], bundle.train_transform, [0, 1, 0, 0, 0], 0.15)
    for i in range(2):
        x, label = view[i]
        assert label == 1 - i
        # Even explicit domain metadata cannot induce a synthetic shift in Digits-Five.
        torch.testing.assert_close(x, torch.ones(3, 28, 28))
        test_x, test_label = bundle.test[20 + i]
        assert test_label == i
        torch.testing.assert_close(test_x, -torch.ones(3, 28, 28))
    _write(tmp_path / "MNIST" / "train" / "10" / "1.png")
    with pytest.raises(ValueError, match="0 through 9"):
        build_datasets(config, seed=3)


def test_digits_require_all_five_domains(tmp_path: Path) -> None:
    config = DataConfig(
        name="digits_five", root=str(tmp_path), partition="dirichlet", image_size=28
    )
    with pytest.raises(FileNotFoundError, match="mnist"):
        build_datasets(config, seed=3)


def test_tiny_original_layout_uses_sorted_ids_and_validation_annotations(tmp_path: Path) -> None:
    for label in ("n00000789", "n00000010"):
        _write(tmp_path / "train" / label / "images" / "example.png")
    _write(tmp_path / "val" / "images" / "a.png")
    _write(tmp_path / "val" / "images" / "b.png")
    annotations = tmp_path / "val" / "val_annotations.txt"
    annotations.write_text("a.png\tn00000789\nb.png\tn00000010\n")
    config = DataConfig(name="tiny_imagenet", root=str(tmp_path), image_size=64)
    bundle = build_datasets(config, seed=0)
    assert bundle.class_names == ["n00000010", "n00000789"]
    np.testing.assert_array_equal(bundle.train_targets, [0, 1])
    np.testing.assert_array_equal(bundle.test_targets, [1, 0])
    assert bundle.test[0][0].shape == (3, 64, 64)
    assert bundle.test[0][1] == 1
    annotations.write_text("a.png\tn00000000\n")
    with pytest.raises(ValueError, match="annotation"):
        build_datasets(config, seed=0)


class _ConstantImages(Dataset):
    def __init__(self, classes: list[str]):
        self.classes = classes
        self.labels = list(range(len(classes)))

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return Image.new("RGB", (32, 32), (128,) * 3), self.labels[index]


def test_stl_uses_only_labeled_splits(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = []

    def fake_stl(root, *, split, **kwargs):
        seen.append(split)
        return _ConstantImages(list(STL_LABELS))

    monkeypatch.setattr(images.datasets, "STL10", fake_stl)
    data = build_datasets(DataConfig(name="stl10", image_size=96, download=False), seed=0)
    assert seen == ["train", "test"]
    assert data.class_names[6:8] == ["horse", "monkey"]
    np.testing.assert_array_equal(data.test_targets, np.arange(10))
    assert data.test[0][0].shape == (3, 96, 96)


def test_structured_shift_in_rgb_before_normalization(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_cifar(root, **kwargs):
        dataset = _ConstantImages([str(i) for i in range(100)])
        dataset.targets = dataset.labels
        return dataset

    monkeypatch.setattr(images.datasets, "CIFAR100", fake_cifar)
    cfg = DataConfig(name="cifar100", image_size=32, download=False, partition="structured")
    bundle = build_datasets(cfg, seed=0)
    assert bundle.train_domains is bundle.test_domains is None
    assert bundle.num_classes == 100
    weights = [1, 0, 0, 0, 0]
    local = ClientDataset(bundle.test.base, [27], bundle.test_transform, weights, 0.15)
    view = ClientDataset(bundle.train, [27], bundle.summary_transform, weights, 0.15)
    x, y = local[0]
    assert y == 27
    torch.testing.assert_close(x, view[0][0])
    unshifted = bundle.test[27][0]
    std = torch.tensor([0.2675, 0.2565, 0.2761])
    torch.testing.assert_close((x - unshifted)[:, 0, 0] * std, torch.tensor([0.15, -0.075, -0.075]))
    cfg.partition = "dirichlet"
    random = build_datasets(cfg, seed=0)
    unaffected = ClientDataset(random.train, [27], random.summary_transform, weights, 0.15)
    torch.testing.assert_close(unaffected[0][0], unshifted)


def test_group_offsets_are_distinct_and_clipped() -> None:
    base = torch.full((3, 4, 4), 0.5)
    shifted = torch.stack([apply_domain_shift(base, row, 0.15) for row in np.eye(5)])
    assert len(torch.unique(shifted, dim=0)) == 5
    torch.testing.assert_close((shifted - base).abs().flatten(1).amax(1), torch.full((5,), 0.15))
    torch.testing.assert_close(base, torch.full_like(base, 0.5))
    assert apply_domain_shift(torch.ones_like(base), [1, 0], 0.15).max() == 1
    assert apply_domain_shift(torch.zeros_like(base), [1, 0], 0.15).min() == 0
