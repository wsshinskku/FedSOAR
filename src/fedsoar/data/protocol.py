"""Build the same client and participation assignments for training and standalone export."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from torch.utils.data import Dataset

from fedsoar.config import Config
from fedsoar.data.datasets import ClientDataset, DatasetBundle
from fedsoar.data.partition import Partition, build_local_test_indices, build_partition
from fedsoar.data.stress import StressPlan
from fedsoar.utils import atomic_json_dump


def participation_schedule(config: Config) -> np.ndarray:
    rng = np.random.default_rng(config.experiment.seed + 202)
    d = config.data
    return np.stack(
        [
            np.sort(rng.choice(d.num_clients, size=d.clients_per_round, replace=False))
            for _ in range(config.federated.rounds)
        ]
    )


@dataclass
class Protocol:
    training: Partition
    heldout: list[np.ndarray]
    schedule: np.ndarray
    stress: StressPlan
    test_labels: np.ndarray

    @classmethod
    def build(cls, config: Config, bundle: DatasetBundle) -> Protocol:
        seed = config.experiment.seed
        training = build_partition(
            bundle.train_targets, config.data, seed, domains=bundle.train_domains
        )
        heldout = build_local_test_indices(
            bundle.test_targets, training, seed, domains=bundle.test_domains
        )
        return cls(
            training,
            heldout,
            participation_schedule(config),
            StressPlan(config.data, bundle.train_targets, training, seed),
            bundle.test_targets,
        )

    def save(self, directory: Path) -> None:
        atomic_json_dump(self.training.to_jsonable(), directory / "partition.json")
        atomic_json_dump(
            {"client_indices": [row.tolist() for row in self.heldout]},
            directory / "local_test.json",
        )
        atomic_json_dump(self.schedule.tolist(), directory / "participation.json")
        atomic_json_dump(
            self.stress.to_jsonable(len(self.schedule), test_labels=self.test_labels),
            directory / "stress.json",
        )


class LocalTests(Dataset):
    """One test loader with separate site transforms and explicit client IDs."""

    def __init__(
        self, config: Config, bundle: DatasetBundle, training: Partition, indices: list[np.ndarray]
    ) -> None:
        structured = config.data.partition == "structured"
        self.clients = [
            ClientDataset(
                bundle.test.base,
                rows,
                bundle.test_transform,
                training.domain_memberships[i] if structured else None,
                config.data.domain_shift_strength if structured else 0.0,
            )
            for i, rows in enumerate(indices)
        ]
        self.ends = np.cumsum([len(c) for c in self.clients])

    def __len__(self) -> int:
        return int(self.ends[-1])

    def __getitem__(self, position: int):
        if not 0 <= position < len(self):
            raise IndexError(position)
        i = int(np.searchsorted(self.ends, position, side="right"))
        offset = int(self.ends[i - 1]) if i else 0
        x, y = self.clients[i][position - offset]
        return x, y, i
