import torch
from torch import nn
from torch.utils.data import TensorDataset

from fedsoar.config import FederatedConfig
from fedsoar.federated.client import train_client


class DropoutClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.flatten = nn.Flatten()
        self.dropout = nn.Dropout(0.5)
        self.classifier = nn.Linear(12, 2)

    def extract_features(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.flatten(inputs)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.dropout(self.extract_features(inputs)))


def test_client_seed_is_independent_of_prior_global_rng_use() -> None:
    torch.manual_seed(5)
    model = DropoutClassifier()
    dataset = TensorDataset(torch.randn(8, 3, 2, 2), torch.arange(8) % 2)
    config = FederatedConfig(
        rounds=1,
        local_epochs=1,
        batch_size=4,
        learning_rate=0.01,
        momentum=0.0,
        weight_decay=0.0,
        amp=False,
    )
    first = train_client(0, model, dataset, config, torch.device("cpu"), 0, 1, 77, 0)
    _ = torch.randn(10_000)
    second = train_client(0, model, dataset, config, torch.device("cpu"), 0, 1, 77, 0)
    for name in first.update:
        assert torch.equal(first.update[name], second.update[name])
