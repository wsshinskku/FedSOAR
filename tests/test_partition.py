"""Protocol checks using index/label fixtures, with no dataset downloads."""

import json

import numpy as np
import pytest

from fedsoar.config import DataConfig
from fedsoar.data.partition import build_local_test_indices, build_partition

EXPECTED = np.array(
    [
        [80, 20, 0, 0, 0],
        [20, 60, 20, 0, 0],
        [0, 20, 50, 30, 0],
        [0, 0, 30, 60, 10],
        [0, 0, 0, 10, 90],
    ]
)


def check_indices(indices: list[np.ndarray], budget: int, size: int) -> None:
    assert all(len(index) == budget for index in indices)
    flat = np.concatenate(indices)
    assert 0 <= flat.min() <= flat.max() < size
    assert len(flat) == len(np.unique(flat))


@pytest.mark.parametrize(
    "dataset,classes,size,budget,held_out",
    [
        ("cifar100", 100, 50_000, 250, 10_000),
        ("tiny_imagenet", 200, 100_000, 500, 10_000),
        ("stl10", 10, 5_000, 20, 8_000),
    ],
)
def test_exact_block_counts_in_both_splits(dataset, classes, size, budget, held_out) -> None:
    labels = np.arange(size) % classes
    config = DataConfig(name=dataset, samples_per_client=budget)
    partition = build_partition(labels, config, seed=9)
    check_indices(partition.client_indices, budget, size)
    groups = partition.domain_memberships.argmax(axis=1)
    np.testing.assert_array_equal(partition.domain_memberships, np.eye(5)[groups])
    np.testing.assert_array_equal(np.bincount(groups), [40] * 5)
    test_labels = np.arange(held_out) % classes
    local = build_local_test_indices(test_labels, partition, seed=9)
    check_indices(local, held_out // 200, held_out)
    for indices, values in [(partition.client_indices, labels), (local, test_labels)]:
        for group, client in zip(groups, indices, strict=True):
            blocks = np.bincount(values[client] // (classes // 5), minlength=5)
            np.testing.assert_array_equal(blocks * 100, EXPECTED[group] * len(client))
    np.testing.assert_array_equal(
        partition.metadata["anchor_classes"], np.arange(classes).reshape(5, -1)
    )
    assert partition.metadata["assigned_samples"] == 200 * budget


@pytest.mark.parametrize("kind", ["structured", "dirichlet", "iid"])
def test_seeded_splits_are_deterministic_and_test_draws_are_independent(kind) -> None:
    labels = np.arange(240) % 6
    config = DataConfig(
        name="synthetic",
        num_clients=6,
        partition=kind,
        samples_per_client=20,
        structured_groups=3,
    )
    first = build_partition(labels, config, seed=9)
    original = json.dumps(first.to_jsonable())
    check_indices(first.client_indices, 20, len(labels))
    assert json.dumps(build_partition(labels, config, seed=9).to_jsonable()) == original
    assert json.dumps(build_partition(labels, config, seed=8).to_jsonable()) != original
    local = build_local_test_indices(labels, first, seed=9)
    check_indices(local, 40, len(labels))
    assert json.dumps(first.to_jsonable()) == original


def test_small_fixture_uses_whole_client_budget() -> None:
    config = DataConfig(
        name="synthetic",
        num_clients=4,
        samples_per_client=8,
        structured_groups=2,
        min_samples_per_client=4,
    )
    labels = np.repeat(np.arange(4), 8)
    partition = build_partition(labels, config, seed=2)
    check_indices(partition.client_indices, 8, len(labels))
    for i, indices in enumerate(partition.client_indices):
        counts = np.bincount(labels[indices] // 2)
        assert counts[np.argmax(partition.domain_memberships[i])] == 6


def test_dirichlet_retains_target_draws_when_capacities_bind() -> None:
    labels = np.repeat(np.arange(4), [3, 20, 40, 137])
    config = DataConfig(num_clients=10, partition="dirichlet", alpha=0.1, samples_per_client=20)
    partition = build_partition(labels, config, seed=1)
    expected = np.random.default_rng(1).dirichlet(np.full(4, 0.1), size=10)
    np.testing.assert_array_equal(partition.class_profiles, expected)
    check_indices(partition.client_indices, 20, len(labels))
    np.testing.assert_array_equal(np.sort(np.concatenate(partition.client_indices)), np.arange(200))
    realized = np.array(
        [np.bincount(labels[x], minlength=4) / 20 for x in partition.client_indices]
    )
    np.testing.assert_array_equal(partition.metadata["realized_class_histograms"], realized)
    assert partition.metadata["target_realized_l1_mean"] == pytest.approx(
        np.abs(expected - realized).sum(axis=1).mean()
    )


def test_digits_five_is_domain_local_and_uses_largest_common_budget() -> None:
    domains = np.repeat(np.arange(5), [800, 800, 820, 1_000, 1_040])
    labels = np.arange(len(domains)) % 10
    config = DataConfig(name="digits_five", num_clients=200, partition="dirichlet")
    partition = build_partition(labels, config, seed=3, domains=domains)
    check_indices(partition.client_indices, 20, len(domains))
    test_domains = np.repeat(np.arange(5)[::-1], [200, 200, 240, 320, 400])
    test_labels = np.arange(len(test_domains)) % 10
    indices = build_local_test_indices(test_labels, partition, 3, test_domains)
    check_indices(indices, 5, len(test_labels))
    groups = np.array(partition.metadata["domain_ids"])
    np.testing.assert_array_equal(np.bincount(groups), [40] * 5)
    for i, group in enumerate(groups):
        assert (domains[partition.client_indices[i]] == group).all()
        assert (test_domains[indices[i]] == group).all()
    with pytest.raises(ValueError, match="domain ID"):
        build_partition(labels, config, seed=3)
    with pytest.raises(ValueError, match="domain ID"):
        build_local_test_indices(test_labels, partition, 3)
    config.samples_per_client = 21
    with pytest.raises(ValueError, match="capacity"):
        build_partition(labels, config, seed=3, domains=domains)


def test_structured_infeasibility_never_leaks_into_forbidden_blocks() -> None:
    config = DataConfig(num_clients=5, samples_per_client=20)
    labels = np.repeat(np.arange(5), [21, 20, 20, 20, 19])
    with pytest.raises(ValueError, match="pool 4"):
        build_partition(labels, config, seed=2)
    with pytest.raises(ValueError, match="contiguous"):
        build_partition(labels + 1, config, seed=2)
    config.num_clients = 6
    config.samples_per_client = 16
    with pytest.raises(ValueError, match="equal client groups"):
        build_partition(labels, config, seed=2)


def test_shifted_local_evaluation_uses_current_client_profiles() -> None:
    labels = np.tile(np.arange(5), 20)
    partition = build_partition(labels, DataConfig(num_clients=5, samples_per_client=20), seed=17)
    partition.class_profiles = np.eye(5)
    partition.metadata["stress"] = "shift"
    local = build_local_test_indices(labels, partition, seed=17)
    for i, indices in enumerate(local):
        assert (labels[indices] == i).all()
