import numpy as np

from fedsoar.methods.relations import (
    RelationEngine,
    calibrate,
    pairwise_jsd,
    pairwise_squared_distance,
)


def test_discrepancies_are_symmetric_finite_and_zero_diagonal() -> None:
    histograms = np.array([[0.8, 0.2], [0.5, 0.5], [0.2, 0.8]])
    features = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 2.0]])
    for matrix in (pairwise_jsd(histograms), pairwise_squared_distance(features)):
        assert np.all(np.isfinite(matrix))
        assert np.allclose(matrix, matrix.T)
        assert np.allclose(np.diag(matrix), 0.0)
        assert np.all(matrix >= 0)


def test_zero_discrepancy_calibration_is_zero() -> None:
    calibrated = calibrate(np.zeros((4, 4)), epsilon=1.0e-12)
    assert np.array_equal(calibrated, np.zeros((4, 4)))


def test_graph_has_exact_directed_topk_and_symmetric_weighted_support() -> None:
    histograms = np.array([[0.7, 0.2, 0.1], [0.6, 0.3, 0.1], [0.1, 0.7, 0.2], [0.2, 0.6, 0.2]])
    rff = np.array([[0.0, 0.0], [0.1, 0.0], [1.0, 0.9], [0.9, 1.0]])
    engine = RelationEngine(4, neighbors=2, temperature=0.5, scale_epsilon=1.0e-12)
    engine.discrepancies(histograms, rff)
    engine.update_omega(learning_rate=0.1, regularization=0.01)
    state = engine.graph()
    assert state.directed_edges.sum() == 8
    assert np.array_equal(state.adjacency > 0, (state.adjacency > 0).T)
    assert np.allclose(state.adjacency, state.adjacency.T)
    assert np.allclose(np.diag(state.adjacency), 0.0)
    assert 0.0 <= engine.omega <= 1.0


def test_gradient_is_one_step_on_the_calibrated_pair_objective() -> None:
    histograms = np.array([[0.9, 0.1], [0.8, 0.2], [0.1, 0.9]])
    rff = np.array([[0.0], [0.5], [1.0]])
    engine = RelationEngine(3, neighbors=1, temperature=0.5, scale_epsilon=1e-12, omega=0.7)
    engine.discrepancies(histograms, rff)
    state = engine.graph()
    upper = np.triu_indices(3, 1)
    m = np.mean(state.jsd_scaled[upper] - state.mmd2_scaled[upper])
    assert np.isclose(engine.mean_difference, m)
    gradient = engine.update_omega(learning_rate=0.05, regularization=0.01)
    assert np.isclose(gradient, m - 0.01 * (1 - 2 * 0.7))
    assert np.isclose(engine.omega, 0.7 - 0.05 * gradient)
    expected = engine.graph().hybrid[upper].mean() - 0.01 * engine.omega * (1 - engine.omega)
    assert np.isclose(engine.objective(0.01), expected)


def test_projected_step_clips_both_endpoints() -> None:
    from fedsoar.methods.relations import projected_hybrid_update

    a = np.array([[0, 1], [1, 0]], dtype=float)
    b = np.zeros_like(a)
    assert projected_hybrid_update(0.5, a, b, 2, 0.01)[0] == 0
    assert projected_hybrid_update(0.5, b, a, 2, 0.01)[0] == 1


def test_summary_uses_global_features_and_smoothed_histogram() -> None:
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    from fedsoar.methods.summaries import RandomFourierFeatures, compute_client_summary

    class FeatureModel(torch.nn.Module):
        def extract_features(self, images):
            assert not self.training
            return images

    inputs = torch.tensor([[1.0, 2.0], [3.0, 5.0], [7.0, 9.0]])
    labels = torch.tensor([0, 2, 2])
    loader = DataLoader(TensorDataset(inputs, labels), batch_size=2)
    rff = RandomFourierFeatures(2, 4, 1, seed=101)
    summary = compute_client_summary(FeatureModel(), loader, rff, 3, 1, torch.device("cpu"))
    np.testing.assert_allclose(summary.label_histogram, np.array([2, 1, 3]) / 6)
    np.testing.assert_allclose(
        summary.rff_mean, rff.transform(inputs).mean(dim=0).numpy(), atol=1e-6
    )
    assert summary.sample_count == 3
