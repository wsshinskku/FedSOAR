"""FedSOAR soft post-stratification under full and partial participation."""

import numpy as np
import pytest
import torch

from fedsoar.methods.aggregation import aggregate_fedsoar, apply_delta, model_delta


def _updates(values: list[float]) -> list[dict[str, torch.Tensor]]:
    return [{"weight": torch.tensor([value], dtype=torch.float64)} for value in values]


def test_full_participation_reduces_to_population_mean() -> None:
    gamma = np.array([[0.9, 0.1], [0.7, 0.3], [0.2, 0.8], [0.1, 0.9]])
    values = [1.0, 2.0, 7.0, 10.0]
    aggregated, priors = aggregate_fedsoar(
        _updates(values), [0, 1, 2, 3], gamma, gamma.mean(axis=0), [1] * 4, epsilon=0.0
    )
    np.testing.assert_allclose(priors, gamma.mean(axis=0))
    assert aggregated["weight"].item() == pytest.approx(np.mean(values))


def test_nonparticipants_change_the_cluster_shares_and_update() -> None:
    gamma = np.array([[0.99, 0.01], [0.95, 0.05], [0.05, 0.95], [0.01, 0.99]])
    population = gamma.mean(axis=0)
    aggregated, priors = aggregate_fedsoar(
        _updates([0.0, 10.0]), [0, 2], gamma, population, [1, 1], 0.0
    )
    np.testing.assert_allclose(priors, [0.5, 0.5])
    expected = 0.5 * 10 * (0.05 / 1.04 + 0.95 / 0.96)
    assert aggregated["weight"].item() == pytest.approx(expected)
    with pytest.raises(ValueError, match="all clients"):
        aggregate_fedsoar(
            _updates([0.0, 10.0]), [0, 2], gamma, gamma[[0, 2]].mean(axis=0), [1, 1], 0.0
        )


def test_tiny_and_empty_strata_preserve_epsilon_attenuation() -> None:
    gamma = np.array([[1e-12, 1 - 1e-12, 0], [1, 0, 0], [0, 0, 1]])
    priors = gamma.mean(axis=0)
    result, _ = aggregate_fedsoar(_updates([9.0]), [0], gamma, priors, [1], 1e-12)
    expected = 9 * (priors[0] / 2 + priors[1] * (1 - 1e-12))
    assert result["weight"].item() == pytest.approx(expected)
    result, _ = aggregate_fedsoar(_updates([9.0]), [0], gamma, priors, [1], 0)
    assert result["weight"].item() == pytest.approx(6.0)


def test_weighted_population_counts_apply_to_both_aggregation_stages() -> None:
    gamma = np.array([[0.75, 0.25], [0, 1], [0.25, 0.75]])
    sizes = [1, 4, 3]
    inputs = (_updates([10.0, 1.0]), [2, 0], gamma, gamma.mean(axis=0), [3, 1], 0.0)
    with pytest.raises(ValueError, match="population_counts"):
        aggregate_fedsoar(*inputs, sample_weighted=True)
    result, priors = aggregate_fedsoar(*inputs, sample_weighted=True, population_counts=sizes)
    np.testing.assert_allclose(priors, [1.5 / 8, 6.5 / 8])
    expected = priors[0] * (7.5 + 0.75) / 1.5 + priors[1] * (22.5 + 0.25) / 2.5
    assert result["weight"].item() == pytest.approx(expected)
    full, _ = aggregate_fedsoar(
        _updates([10.0, 1.0, 5.0]),
        [2, 0, 1],
        gamma,
        gamma.mean(axis=0),
        [3, 1, 4],
        0.0,
        sample_weighted=True,
    )
    assert full["weight"].item() == pytest.approx((30 + 1 + 20) / 8)


@pytest.mark.parametrize("ids", [[0, 0], [0, -1], [0, 2], [0.0, 1.5]])
def test_invalid_participation_is_rejected(ids) -> None:
    with pytest.raises(ValueError, match="participant"):
        aggregate_fedsoar(_updates([0.0, 1.0]), ids, np.eye(2), np.array([0.5, 0.5]), [1, 1], 0.0)


def test_apply_delta_preserves_integer_state_and_uses_server_step() -> None:
    original = {"a": torch.tensor([1.0]), "b": torch.tensor(10)}
    delta = model_delta({"a": torch.tensor([3.0]), "b": torch.tensor(20)}, original)
    assert set(delta) == {"a"}
    updated = apply_delta(original, delta, server_learning_rate=0.25)
    assert updated["a"].item() == pytest.approx(1.5)
    assert updated["b"].item() == 10
    assert original["a"].item() == 1.0
