"""Image datasets and client-specific feature-domain transforms."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import ConcatDataset, Dataset
from torchvision import datasets, transforms

from fedsoar.config import DataConfig

TensorTransform = Callable[[Any], torch.Tensor]
DIGIT_DOMAINS = ("mnist", "mnist-m", "svhn", "usps", "synthdigits")
STL_LABELS = ("airplane", "bird", "car", "cat", "deer", "dog", "horse", "monkey", "ship", "truck")


@dataclass(slots=True)
class DatasetBundle:
    train: Dataset
    test: TransformDataset
    train_targets: np.ndarray
    test_targets: np.ndarray
    num_classes: int
    class_names: list[str]
    train_transform: TensorTransform
    summary_transform: TensorTransform
    test_transform: TensorTransform
    channels: int = 3
    train_domains: np.ndarray | None = None
    test_domains: np.ndarray | None = None


class SyntheticImages(Dataset):
    """Small deterministic classification dataset used by tests and CI."""

    def __init__(
        self,
        samples: int,
        classes: int,
        image_size: int,
        seed: int,
    ) -> None:
        generator = torch.Generator().manual_seed(seed)
        targets = torch.arange(samples, dtype=torch.long) % classes
        targets = targets[torch.randperm(samples, generator=generator)]
        images = torch.randn(samples, 3, image_size, image_size, generator=generator) * 0.08
        for index, label in enumerate(targets.tolist()):
            channel = label % 3
            row = (label * 3) % max(image_size - 3, 1)
            column = (label * 5) % max(image_size - 3, 1)
            images[index, channel, row : row + 3, column : column + 3] += 1.5
            images[index] += label / max(classes - 1, 1) * 0.1
        self.images = images
        self.targets = targets.tolist()

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        return self.images[index].clone(), int(self.targets[index])


class TinyImageNetValidation(Dataset):
    """Read the original flat Tiny-ImageNet validation layout without moving files."""

    def __init__(self, root: Path, class_to_idx: dict[str, int]) -> None:
        annotation = root / "val" / "val_annotations.txt"
        image_root = root / "val" / "images"
        if not annotation.is_file():
            raise FileNotFoundError(f"Tiny-ImageNet annotations not found: {annotation}")
        entries: list[tuple[Path, int]] = []
        with annotation.open("r", encoding="utf-8") as stream:
            for line in stream:
                fields = line.rstrip("\n").split("\t")
                if not line.strip():
                    continue
                if len(fields) < 2 or fields[1] not in class_to_idx:
                    raise ValueError(f"Invalid Tiny-ImageNet validation annotation: {line!r}")
                if Path(fields[0]).name != fields[0] or not (image_root / fields[0]).is_file():
                    raise FileNotFoundError(f"Missing validation image: {fields[0]}")
                entries.append((image_root / fields[0], class_to_idx[fields[1]]))
        if not entries or len({path for path, _ in entries}) != len(entries):
            raise ValueError("Expected unique, nonempty Tiny-ImageNet validation annotations")
        self.entries = entries
        self.targets = [target for _, target in entries]

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index: int) -> tuple[Image.Image, int]:
        path, target = self.entries[index]
        with Image.open(path) as image:
            return image.convert("RGB"), target


class TransformDataset(Dataset):
    def __init__(self, base: Dataset, transform: TensorTransform) -> None:
        self.base = base
        self.transform = transform

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        image, target = self.base[index]
        return self.transform(image), int(target)


def _rgb_offset(weights: Sequence[float] | None, strength: float) -> torch.Tensor | None:
    """Fix a reproducible RGB direction per group, with peak magnitude one."""
    if weights is None or strength == 0:
        return None
    w = np.asarray(weights, dtype=np.float64)
    if not np.isfinite(strength) or strength < 0:
        raise ValueError("RGB shift strength must be finite and nonnegative")
    if w.ndim != 1 or not np.isfinite(w).all() or np.any(w < 0) or w.sum() <= 0:
        raise ValueError("Invalid RGB domain weights")
    phase = np.arange(len(w))[:, None] / len(w) + np.arange(3) / 3
    directions = np.cos(2 * np.pi * phase)
    directions /= np.max(np.abs(directions), axis=1, keepdims=True)
    offset = strength * ((w / w.sum()) @ directions)
    return torch.as_tensor(offset, dtype=torch.float32).view(3, 1, 1)


def _shift(image: torch.Tensor, offset: torch.Tensor | None) -> torch.Tensor:
    if offset is None:
        return image
    if image.ndim != 3 or image.shape[0] != 3 or not image.is_floating_point():
        raise ValueError("A color shift requires a floating-point RGB tensor")
    return (image + offset.to(image)).clamp(0, 1)


def apply_domain_shift(
    image: torch.Tensor,
    domain_weights: Sequence[float] | None,
    strength: float,
) -> torch.Tensor:
    """Apply the persistent group shift in [0,1] RGB space before normalization."""
    return _shift(image, _rgb_offset(domain_weights, strength))


@dataclass(frozen=True)
class _ImageTransform:
    prepare: TensorTransform
    normalize: TensorTransform
    allow_shift: bool

    def __call__(self, raw: Any, offset: torch.Tensor | None = None) -> torch.Tensor:
        image = self.prepare(raw)
        if self.allow_shift:
            image = _shift(image, offset)
        return self.normalize(image)


class ClientDataset(Dataset):
    """A client view using the same RGB offset for training and deterministic inference."""

    def __init__(
        self,
        base: Dataset,
        indices: Sequence[int],
        transform: TensorTransform,
        domain_weights: Sequence[float] | None = None,
        domain_shift_strength: float = 0.0,
    ) -> None:
        self.base = base
        self.indices = np.asarray(indices, dtype=np.int64)
        self.transform = transform
        self.domain_weights = domain_weights
        self.domain_shift_strength = domain_shift_strength
        self._offset = _rgb_offset(domain_weights, domain_shift_strength)

    def __len__(self) -> int:
        return int(self.indices.size)

    def __getitem__(self, position: int) -> tuple[torch.Tensor, int]:
        image, target = self.base[int(self.indices[position])]
        if isinstance(self.transform, _ImageTransform):
            image = self.transform(image, self._offset)
        else:
            image = _shift(self.transform(image), self._offset)
        return image, int(target)


def _identity_tensor(value: Any) -> torch.Tensor:
    if torch.is_tensor(value):
        return value.float()
    return transforms.functional.to_tensor(value)


def _image_transforms(
    name: str, image_size: int, *, structured: bool = True
) -> tuple[TensorTransform, TensorTransform]:
    """Return an augmented training view and a deterministic summary/test view."""
    if name == "synthetic":
        identity = _ImageTransform(_identity_tensor, _identity_tensor, structured)
        return identity, identity
    if name == "digits_five":
        # ImageFolder's default loader converts grayscale and color images to RGB.
        digits = _ImageTransform(
            transforms.Compose([transforms.Resize((28, 28)), transforms.ToTensor()]),
            transforms.Normalize((0.5,) * 3, (0.5,) * 3),
            allow_shift=False,
        )
        return digits, digits
    if name == "cifar100":
        mean = (0.5071, 0.4867, 0.4408)
        std = (0.2675, 0.2565, 0.2761)
        crop = transforms.RandomCrop(image_size, padding=4)
    elif name == "tiny_imagenet":
        mean = (0.4802, 0.4481, 0.3975)
        std = (0.2302, 0.2265, 0.2262)
        crop = transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0))
    elif name == "stl10":
        mean = (0.4467, 0.4398, 0.4066)
        std = (0.2603, 0.2566, 0.2713)
        crop = transforms.RandomCrop(image_size, padding=8)
    else:
        raise ValueError(f"unsupported dataset: {name}")
    normalize = transforms.Normalize(mean, std)
    train = transforms.Compose([crop, transforms.RandomHorizontalFlip(), transforms.ToTensor()])
    evaluation = transforms.Compose(
        [transforms.Resize((image_size, image_size)), transforms.ToTensor()]
    )
    return _ImageTransform(train, normalize, structured), _ImageTransform(
        evaluation, normalize, structured
    )


def _load_digits(root: Path, split: str) -> tuple[Dataset, np.ndarray, np.ndarray]:
    """Read <root>/<domain>/{train,test}/{0,...,9}/ images in canonical domain order."""
    if not root.is_dir():
        raise FileNotFoundError(f"Digits-Five directory not found: {root}")
    folders: list[Dataset] = []
    targets, domains = [], []
    subdirs = [path for path in root.iterdir() if path.is_dir()]
    for index, domain in enumerate(DIGIT_DOMAINS):
        # Match common names such as MNIST-M and mnist_m without merging MNIST and MNIST-M.
        key = domain.replace("-", "")
        matches = [
            path for path in subdirs if path.name.lower().replace("-", "").replace("_", "") == key
        ]
        if not matches or not (matches[0] / split).is_dir():
            raise FileNotFoundError(f"Missing Digits-Five domain split: {root / domain / split}")
        if len(matches) != 1:
            raise ValueError(f"Ambiguous Digits-Five folder for {domain}")
        if (matches[0] / "train").resolve() == (matches[0] / "test").resolve():
            raise ValueError(f"Digits-Five train and test folders must differ for {domain}")
        folder = datasets.ImageFolder(matches[0] / split)
        if folder.classes != [str(i) for i in range(10)]:
            raise ValueError(f"Digits-Five expects digit directories 0 through 9 in {folder.root}")
        folders.append(folder)
        targets.append(np.asarray(folder.targets, dtype=np.int64))
        domains.append(np.full(len(folder), index, dtype=np.int64))
    # Domain IDs remain outside each (image, label) example and all model inputs.
    return ConcatDataset(folders), np.concatenate(targets), np.concatenate(domains)


def _targets(dataset: Dataset, num_classes: int) -> np.ndarray:
    labels = getattr(dataset, "targets", getattr(dataset, "labels", None))
    if labels is None:
        raise TypeError("Expected dataset targets or labels")
    values = np.asarray(labels, dtype=np.int64)
    if values.shape != (len(dataset),) or np.any((values < 0) | (values >= num_classes)):
        raise ValueError("Dataset targets do not match the labeled class range")
    return values


def build_datasets(config: DataConfig, seed: int) -> DatasetBundle:
    """Load raw datasets while keeping client and summary transforms separate."""
    train_transform, evaluation_transform = _image_transforms(
        config.name, config.image_size, structured=config.partition == "structured"
    )
    root = Path(config.root).expanduser()
    train_domains = test_domains = None
    if config.name == "synthetic":
        classes = max(config.structured_groups * 2, 4)
        budget = config.samples_per_client or 20
        train = SyntheticImages(config.num_clients * budget, classes, config.image_size, seed)
        test_raw = SyntheticImages(
            max(classes * 12, 48, config.num_clients * classes),
            classes,
            config.image_size,
            seed + 1,
        )
        class_names = [f"class_{index}" for index in range(classes)]
    elif config.name == "cifar100":
        # torchvision exposes the 100 fine labels in ID order.
        train = datasets.CIFAR100(root, train=True, transform=None, download=config.download)
        test_raw = datasets.CIFAR100(root, train=False, transform=None, download=config.download)
        class_names = list(train.classes)
    elif config.name == "stl10":
        train = datasets.STL10(root, split="train", transform=None, download=config.download)
        test_raw = datasets.STL10(root, split="test", transform=None, download=config.download)
        class_names = list(getattr(train, "classes", STL_LABELS))
        if tuple(label.lower() for label in class_names) != STL_LABELS:
            raise ValueError("STL-10 labels must follow the official class-pair ordering")
    elif config.name == "tiny_imagenet":
        train_root = root / "train"
        if not train_root.is_dir():
            raise FileNotFoundError(
                f"Tiny-ImageNet training directory not found at {train_root}. "
                "Run scripts/download_tiny_imagenet.py or set data.root."
            )
        # WordNet IDs have fixed width, so ImageFolder's sorted order is also numeric.
        train = datasets.ImageFolder(train_root)
        test_raw = TinyImageNetValidation(root, train.class_to_idx)
        class_names = list(train.classes)
    elif config.name == "digits_five":
        train, train_targets, train_domains = _load_digits(root, "train")
        test_raw, test_targets, test_domains = _load_digits(root, "test")
        class_names = [str(i) for i in range(10)]
    else:
        raise ValueError(f"unsupported dataset: {config.name}")
    if train_domains is None:
        train_targets = _targets(train, len(class_names))
        test_targets = _targets(test_raw, len(class_names))
    return DatasetBundle(
        train=train,
        test=TransformDataset(test_raw, evaluation_transform),
        train_targets=train_targets,
        test_targets=test_targets,
        train_domains=train_domains,
        test_domains=test_domains,
        num_classes=len(class_names),
        class_names=class_names,
        train_transform=train_transform,
        summary_transform=evaluation_transform,
        test_transform=evaluation_transform,
    )
