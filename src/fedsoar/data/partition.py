"""Seeded, disjoint training and local evaluation splits for FedSOAR."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from fedsoar.config import DataConfig

# Rows are client groups. Columns are contiguous class blocks A through E.
_BLOCK_PERCENT = np.array(
    [
        [80, 20, 0, 0, 0],
        [20, 60, 20, 0, 0],
        [0, 20, 50, 30, 0],
        [0, 0, 30, 60, 10],
        [0, 0, 0, 10, 90],
    ]
)


@dataclass(slots=True)
class Partition:
    client_indices: list[np.ndarray]
    domain_memberships: np.ndarray
    class_profiles: np.ndarray
    metadata: dict[str, Any]

    def validate(self, dataset_size: int, minimum: int = 1) -> None:
        for matrix in (self.domain_memberships, self.class_profiles):
            if matrix.ndim != 2 or len(matrix) != len(self.client_indices):
                raise ValueError("one membership and class profile per client required")
            if np.any(matrix < 0) or not np.allclose(matrix.sum(axis=1), 1):
                raise ValueError("each probability profile must be nonnegative and sum to one")
        if not self.client_indices or any(len(x) < minimum for x in self.client_indices):
            raise ValueError("at least one client is below the minimum sample count")
        flat = np.concatenate(self.client_indices)
        if (
            flat.ndim != 1
            or flat.dtype.kind not in "iu"
            or flat.min() < 0
            or flat.max() >= dataset_size
        ):
            raise ValueError("partition contains an invalid sample index")
        if flat.size != np.unique(flat).size:
            raise ValueError("sample indices must be disjoint across and within clients")

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "client_indices": [indices.tolist() for indices in self.client_indices],
            "domain_memberships": self.domain_memberships.tolist(),
            "class_profiles": self.class_profiles.tolist(),
            "metadata": self.metadata,
        }


def _labels(values: np.ndarray, num_classes: int | None = None) -> np.ndarray:
    x = np.asarray(values)
    if x.ndim != 1 or not x.size or x.dtype.kind not in "iu" or x.min() < 0:
        raise ValueError("expected nonempty, one-dimensional, nonnegative integer labels")
    if num_classes is None:
        if len(np.unique(x)) != int(x.max()) + 1:
            raise ValueError("training class IDs must be contiguous from zero")
    elif x.max() >= num_classes:
        raise ValueError("test class ID outside training vocabulary")
    return x.astype(np.int64, copy=False)


def _domains(values: np.ndarray | None, length: int) -> np.ndarray:
    ids = np.asarray(values)
    if (
        ids.shape != (length,)
        or ids.dtype.kind not in "iu"
        or not np.array_equal(np.unique(ids), np.arange(5))
    ):
        raise ValueError("Digits-Five requires one domain ID per example, covering IDs 0 to 4")
    return ids.astype(np.int64, copy=False)


def _allocate(labels: np.ndarray, counts: np.ndarray, rng: np.random.Generator) -> list[np.ndarray]:
    """Shuffle each pool once, then reserve non-overlapping slices for its clients."""
    result: list[list[np.ndarray]] = [[] for _ in counts]
    for label, column in enumerate(counts.T):
        pool = rng.permutation(np.flatnonzero(labels == label))
        if column.sum() > len(pool):
            raise ValueError(f"insufficient samples in pool {label} for requested quotas")
        cursor = 0
        for client in np.flatnonzero(column):
            stop = cursor + int(column[client])
            result[client].append(pool[cursor:stop])
            cursor = stop
    return [np.sort(np.concatenate(chunks)) for chunks in result]


def _mixing(groups: int) -> np.ndarray:
    if groups == 5:
        return _BLOCK_PERCENT / 100.0
    # Small synthetic fixtures retain a symmetric 20% overlap on each edge.
    matrix = np.diag(np.full(groups - 1, 0.2), 1)
    matrix += matrix.T.copy()
    np.fill_diagonal(matrix, 1 - matrix.sum(axis=1))
    return matrix


def _structured(
    labels: np.ndarray,
    assignments: np.ndarray,
    blocks: list[np.ndarray],
    budget: int,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    # Symmetric exchanges preserve the total drawn from each block. Rounding only
    # affects custom budgets. All three manuscript budgets give integer quotas.
    block_ids = np.repeat(np.arange(len(blocks)), [len(b) for b in blocks])
    counts = np.rint(_mixing(len(blocks)) * budget).astype(np.int64)
    np.fill_diagonal(counts, 0)
    np.fill_diagonal(counts, budget - counts.sum(axis=1))
    return _allocate(block_ids[labels], counts[assignments], rng)


def _random(
    labels: np.ndarray, profiles: np.ndarray, budget: int, rng: np.random.Generator
) -> list[np.ndarray]:
    """Sample all requests before resolving the finite class capacities."""
    counts = rng.multinomial(budget, profiles)
    supply = np.bincount(labels, minlength=profiles.shape[1])
    for c in np.flatnonzero(counts.sum(axis=0) > supply):
        # Give every request for an exhausted class an equal chance to survive.
        counts[:, c] = rng.multivariate_hypergeometric(counts[:, c], int(supply[c]))
    remaining = supply - counts.sum(axis=0)
    deficits = np.repeat(np.arange(len(counts)), budget - counts.sum(axis=1))
    for i in rng.permutation(deficits):
        p = profiles[i] * (remaining > 0)
        if p.sum() == 0:
            # Can occur with an exactly sparse profile or floating-point underflow.
            p = remaining
        c = rng.choice(len(p), p=p / p.sum())
        counts[i, c] += 1
        remaining[c] -= 1
    return _allocate(labels, counts, rng)


def _by_domain(
    labels: np.ndarray,
    domains: np.ndarray,
    profiles: np.ndarray,
    assignments: np.ndarray,
    budget: int,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    result = [np.empty(0, dtype=np.int64) for _ in profiles]
    for domain in range(5):
        pool = np.flatnonzero(domains == domain)
        clients = np.flatnonzero(assignments == domain)
        draws = _random(labels[pool], profiles[clients], budget, rng)
        for i, draw in zip(clients, draws, strict=True):
            result[i] = pool[draw]
    return result


def build_partition(
    labels: np.ndarray, config: DataConfig, seed: int, domains: np.ndarray | None = None
) -> Partition:
    """Build training indices without reading any held-out data."""
    labels = _labels(labels)
    classes = int(labels.max()) + 1
    n = config.num_clients
    if n < 1:
        raise ValueError("num_clients must be positive")
    capacity = len(labels) // n
    if config.name == "digits_five":
        if config.partition != "dirichlet" or n % 5:
            raise ValueError("Digits-Five requires Dirichlet sampling and five equal client groups")
        domains = _domains(domains, len(labels))
        capacity = int(np.bincount(domains).min()) // (n // 5)
    elif domains is not None:
        raise ValueError("domain IDs are only used for Digits-Five")
    budget = capacity if config.samples_per_client is None else config.samples_per_client
    if isinstance(budget, bool) or not isinstance(budget, (int, np.integer)):
        raise ValueError("samples_per_client must be an integer")
    budget = int(budget)
    if not max(1, config.min_samples_per_client) <= budget <= capacity:
        raise ValueError("samples_per_client outside minimum or available capacity")

    rng = np.random.default_rng(seed)
    metadata: dict[str, Any] = {
        "partition": config.partition,
        "seed": seed,
        "num_clients": n,
        "samples_per_client": budget,
        "assigned_samples": n * budget,
        "dataset_samples": len(labels),
    }
    memberships = np.ones((n, 1))
    if config.partition == "structured":
        groups = config.structured_groups
        if not 2 <= groups <= classes or n % groups:
            raise ValueError(
                "structured splits require nonempty class blocks and equal client groups"
            )
        assignments = rng.permutation(np.repeat(np.arange(groups), n // groups))
        memberships = np.eye(groups)[assignments]
        blocks = np.array_split(np.arange(classes), groups)
        mixing = _mixing(groups)
        profiles = np.empty((n, classes))
        for j, block in enumerate(blocks):
            profiles[:, block] = mixing[assignments, j, None] / len(block)
        indices = _structured(labels, assignments, blocks, budget, rng)
        metadata.update(
            group_assignments=assignments.tolist(),
            anchor_classes=[b.tolist() for b in blocks],
            mixing_matrix=mixing.tolist(),
        )
    elif config.partition == "dirichlet":
        if not np.isfinite(config.alpha) or config.alpha <= 0:
            raise ValueError("alpha must be finite and positive")
        profiles = rng.dirichlet(np.full(classes, config.alpha), size=n)
        metadata["alpha"] = config.alpha
        if domains is None:
            indices = _random(labels, profiles, budget, rng)
        else:
            assignments = np.repeat(np.arange(5), n // 5)
            memberships = np.eye(5)[assignments]
            metadata["domain_ids"] = assignments.tolist()
            indices = _by_domain(labels, domains, profiles, assignments, budget, rng)
    elif config.partition == "iid":
        profiles = np.full((n, classes), 1.0 / classes)
        indices = list(
            np.sort(rng.permutation(len(labels))[: n * budget].reshape(n, budget), axis=1)
        )
    else:
        raise ValueError(f"unknown partition {config.partition!r}")

    realized = np.stack([np.bincount(labels[ix], minlength=classes) / budget for ix in indices])
    metadata["realized_class_histograms"] = realized.tolist()
    metadata["target_realized_l1_mean"] = float(np.abs(profiles - realized).sum(axis=1).mean())
    partition = Partition(indices, memberships, profiles, metadata)
    partition.validate(len(labels), config.min_samples_per_client)
    return partition


def build_local_test_indices(
    labels: np.ndarray, partition: Partition, seed: int, domains: np.ndarray | None = None
) -> list[np.ndarray]:
    """Sample disjoint views into the held-out set. Global evaluation retains every row."""
    profiles = partition.class_profiles
    n, classes = profiles.shape
    labels = _labels(labels, classes)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    budget = len(labels) // n
    if budget == 0:
        raise ValueError("local evaluation requires at least one test example per client")
    if "domain_ids" in partition.metadata:
        domains = _domains(domains, len(labels))
        budget = int(np.bincount(domains).min()) // (n // 5)
        if budget == 0:
            raise ValueError("insufficient test examples in a Digits-Five domain")
        return _by_domain(
            labels, domains, profiles, partition.domain_memberships.argmax(axis=1), budget, rng
        )
    if domains is not None:
        raise ValueError("domain IDs are only used for Digits-Five")
    # Shift events update the class profiles while keeping the original groups.
    # Reusing the nominal block quotas would erase that shift at evaluation.
    if partition.metadata.get("stress") == "shift":
        return _random(labels, profiles, budget, rng)
    if partition.metadata["partition"] == "structured":
        groups = partition.domain_memberships.shape[1]
        blocks = np.array_split(np.arange(classes), groups)
        assignments = partition.domain_memberships.argmax(axis=1)
        return _structured(labels, assignments, blocks, budget, rng)
    return _random(labels, profiles, budget, rng)
