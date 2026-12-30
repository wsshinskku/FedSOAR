"""Numerical tests for the lagged, update-supervised relation weight."""

import numpy as np

from fedsoar.methods.relations import RelationEngine


def test_regls_uses_valid_participant_pairs_and_one_projected_step() -> None:
    engine = RelationEngine(6, 1, 0.5, 1e-12, omega=0.7)
    histograms = np.array([[0.9, 0.1], [0.8, 0.2], [0.7, 0.3], [0.3, 0.7], [0.5, 0.5], [0.1, 0.9]])
    engine.discrepancies(histograms, np.array([[0], [1], [2], [3], [4], [12]]))
    cache = engine.graph()
    ids = [3, 1, 0, 4, 2]
    # Participants 3 and 1 point in opposite directions. Client 0 is orthogonal.
    # Client 4 has a zero update, client 2 has a nonfinite norm, and client 5 is absent.
    vectors = np.array([[2, 0], [-3, 0], [0, 4], [0, 0], [1, 1]], dtype=float)
    gram = vectors @ vectors.T
    gram[-1, -1] = np.inf
    pairs = ([3, 3, 1], [1, 0, 0])
    a, b = cache.jsd_scaled[pairs], cache.mmd2_scaled[pairs]
    target = np.array([1.0, 0.5, 0.5])

    def loss(w):
        return np.mean((w * a + (1 - w) * b - target) ** 2) + 0.01 * (w - 0.5) ** 2

    w = engine.omega
    step = engine.fit_regls(ids, gram, 0.05, 0.01)
    assert step is not None and step.pairs == 3
    derivative = (loss(w + 1e-6) - loss(w - 1e-6)) / 2e-6
    np.testing.assert_allclose(step.gradient, derivative, atol=1e-9)
    np.testing.assert_allclose(step.mse_before, loss(w) - 0.01 * (w - 0.5) ** 2)
    np.testing.assert_allclose(engine.omega, w - 0.05 * derivative)
    np.testing.assert_allclose(step.objective_after, loss(engine.omega))


def test_regls_skips_empty_pairs_and_projects_at_both_endpoints() -> None:
    engine = RelationEngine(2, 1, 0.5, 1e-12, omega=0.7)
    engine.discrepancies(np.array([[0.9, 0.1], [0.1, 0.9]]), np.zeros((2, 1)))
    assert engine.fit_regls([1], np.ones((1, 1)), 0.05, 0.01) is None
    assert engine.fit_regls([0, 1], np.diag([1.0, 0.0]), 0.05, 0.01) is None
    assert engine.omega == 0.7
    engine.fit_regls([0, 1], np.ones((2, 2)), 2.0, 0.01)
    assert engine.omega == 0.0
    engine.fit_regls([0, 1], np.array([[1, -1], [-1, 1]]), 2.0, 0.01)
    assert engine.omega == 1.0
