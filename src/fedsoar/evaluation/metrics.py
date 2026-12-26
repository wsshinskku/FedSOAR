"""Balanced classification accuracy and round-curve summaries."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import DataLoader


@dataclass(slots=True)
class ClassificationMetrics:
    accuracy: float
    balanced_accuracy: float
    loss: float
    samples: int


@torch.inference_mode()
def evaluate_model(
    model: torch.nn.Module,
    loader: DataLoader,
    num_classes: int,
    device: torch.device,
) -> ClassificationMetrics:
    if num_classes < 1:
        raise ValueError("num_classes must be positive")
    model.eval()
    correct = torch.zeros(num_classes, dtype=torch.long)
    totals = torch.zeros(num_classes, dtype=torch.long)
    total_loss = 0.0
    total_samples = 0
    criterion = torch.nn.CrossEntropyLoss(reduction="sum")
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        if logits.shape != (labels.numel(), num_classes):
            raise ValueError("output dimension must match num_classes")
        total_loss += float(criterion(logits, labels))
        predictions = logits.argmax(dim=1)
        labels_cpu = labels.cpu()
        matches = predictions.eq(labels).cpu()
        totals += torch.bincount(labels_cpu, minlength=num_classes)
        correct += torch.bincount(labels_cpu[matches], minlength=num_classes)
        total_samples += int(labels.numel())
    if total_samples == 0:
        raise ValueError("evaluation loader is empty")
    present = totals > 0
    per_class = correct[present].double() / totals[present]
    return ClassificationMetrics(
        accuracy=float(correct.sum().item() / total_samples),
        balanced_accuracy=float(per_class.mean().item()),
        loss=total_loss / total_samples,
        samples=total_samples,
    )


@torch.inference_mode()
def evaluate_local(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_clients: int,
) -> float:
    """Mean of client accuracies on held-out (image, label, client ID) batches.

    The same FedSOAR global model serves all clients. A single loader may mix
    their examples. Each client's accuracy has equal weight regardless of size.
    """
    if num_clients < 1:
        raise ValueError("num_clients must be positive")
    model.eval()
    correct = torch.zeros(num_clients, dtype=torch.long)
    totals = torch.zeros_like(correct)
    for images, labels, client_ids in loader:
        ids = client_ids.cpu()
        if (
            ids.shape != labels.shape
            or ids.ndim != 1
            or ids.dtype not in (torch.int32, torch.int64)
            or torch.any((ids < 0) | (ids >= num_clients))
        ):
            raise ValueError("expected one valid client ID per local test label")
        logits = model(images.to(device, non_blocking=True))
        matches = logits.argmax(dim=1).cpu().eq(labels.cpu())
        totals += torch.bincount(ids, minlength=num_clients)
        correct += torch.bincount(ids[matches], minlength=num_clients)
    if torch.any(totals == 0):
        raise ValueError("every client needs a nonempty local test set")
    return float((correct.double() / totals).mean())


def summarize_curve(
    values: list[float], rounds: list[int], burn_in: int = 0
) -> dict[str, float | int | None]:
    if len(values) != len(rounds) or not values:
        raise ValueError("values and rounds must be non-empty and aligned")
    curve = np.asarray(values, dtype=np.float64)
    round_array = np.asarray(rounds, dtype=np.int64)
    keep = round_array >= burn_in
    if not keep.any():
        raise ValueError("burn-in removes every evaluation point")
    window = curve[keep]
    mean = float(window.mean())
    final = float(curve[-1])
    threshold = 0.9 * final
    hits = np.flatnonzero(curve >= threshold)
    convergence = int(round_array[hits[0]]) if hits.size else int(round_array[-1])
    return {
        "final": final,
        "mean": mean,
        "cov": float(window.std(ddof=0) / mean) if mean else None,
        "min_mean_ratio": float(window.min() / mean) if mean else None,
        "convergence_round_90pct_final": convergence,
        "burn_in": burn_in,
    }
