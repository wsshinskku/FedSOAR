"""Numerical checks for the CIS evaluation protocol and local SGD."""

import json

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from fedsoar.config import FederatedConfig
from fedsoar.evaluation import evaluate_local, evaluate_model, summarize_curve
from fedsoar.federated.client import train_client
from fedsoar.utils import cosine_learning_rate

CPU = torch.device("cpu")


def test_global_and_local_metrics_use_different_denominators() -> None:
    # Two true classes with recalls 3/4 and 0. The clients score 2/2 and 1/3.
    logits = torch.tensor([[1, 0], [1, 0], [1, 0], [0, 1], [1, 0]], dtype=torch.float32)
    labels = torch.tensor([0, 0, 0, 0, 1])
    ids = torch.tensor([0, 1, 0, 1, 1])
    model = nn.Identity()
    global_loader = DataLoader(TensorDataset(logits, labels), batch_size=2)
    result = evaluate_model(model, global_loader, 2, CPU)
    assert result.samples == 5
    assert result.accuracy == pytest.approx(3 / 5)
    assert result.balanced_accuracy == pytest.approx((3 / 4 + 0) / 2)
    assert result.loss == pytest.approx(nn.functional.cross_entropy(logits, labels).item())
    local_loader = DataLoader(TensorDataset(logits, labels, ids), batch_size=2)
    assert evaluate_local(model, local_loader, CPU, 2) == pytest.approx((1 + 1 / 3) / 2)


@pytest.mark.parametrize("ids", [[0, 0], [-1, 1], [0, 2], [0.5, 1]])
def test_local_test_requires_valid_coverage(ids) -> None:
    dataset = TensorDataset(torch.ones(2, 2), torch.tensor([0, 1]), torch.tensor(ids))
    with pytest.raises(ValueError):
        evaluate_local(nn.Identity(), DataLoader(dataset), CPU, 2)


def test_local_sgd_uses_cosine_rate_and_preserves_server_weights() -> None:
    model = nn.Linear(1, 2, bias=False)
    nn.init.zeros_(model.weight)
    dataset = TensorDataset(torch.ones(2, 1), torch.tensor([0, 0]))
    config = FederatedConfig(rounds=3, local_epochs=1, batch_size=2, learning_rate=0.01, amp=False)
    assert cosine_learning_rate(config.learning_rate, 0, 3) == 0.01
    assert cosine_learning_rate(config.learning_rate, 2, 3) == 0
    result = train_client(0, model, dataset, config, CPU, 1, 3, 3, 0)
    expected = torch.tensor([[0.0025], [-0.0025]])
    torch.testing.assert_close(result.update["weight"], expected)
    assert torch.equal(model.weight, torch.zeros_like(model.weight))
    assert result.sample_count == 2
    transformed = train_client(
        0,
        model,
        dataset,
        config,
        CPU,
        1,
        3,
        3,
        0,
        batch_transform=lambda x, y: (x, 1 - y),
    )
    torch.testing.assert_close(transformed.update["weight"], -expected)


def test_zero_accuracy_curve_is_serializable() -> None:
    curve = summarize_curve([0.0, 0.0], [1, 2])
    assert curve["cov"] is None and curve["min_mean_ratio"] is None
    assert json.loads(json.dumps(curve, allow_nan=False))["final"] == 0.0
