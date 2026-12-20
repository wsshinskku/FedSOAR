"""FedSOAR component ablations and the three structural refresh cadences."""

from pathlib import Path

import numpy as np
import torch

from fedsoar.config import load_config
from fedsoar.federated.server import FedSOARServer

ROOT = Path(__file__).resolve().parents[1]


def test_no_vgae_clusters_raw_node_features_and_reuses_cache(monkeypatch) -> None:
    config = load_config(
        ROOT / "configs" / "smoke.yaml",
        [
            "fedsoar.embedding_mode=summaries",
            "fedsoar.embedding_interval=2",
            "fedsoar.clustering_interval=2",
        ],
    ).fedsoar
    histograms = np.array([[0.8, 0.2], [0.75, 0.25], [0.2, 0.8], [0.25, 0.75]])
    rff_means = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]])
    server = FedSOARServer(config, 4, 4, torch.device("cpu"), seed=0)

    def forbidden_embedding(*args, **kwargs):
        raise AssertionError("the direct-summary ablation must bypass graph embedding")

    monkeypatch.setattr("fedsoar.federated.server.fit_vgae", forbidden_embedding)
    captured = []
    fit = server.gmm.fit

    def capture_gmm_input(features):
        captured.append(features.copy())
        return fit(features)

    monkeypatch.setattr(server.gmm, "fit", capture_gmm_input)
    diagnostics = server.refresh(0, histograms, rff_means)
    expected = np.concatenate([histograms, rff_means], axis=1)
    np.testing.assert_array_equal(captured[0], expected)
    np.testing.assert_array_equal(server.embeddings, expected)
    assert diagnostics.embedding_updated and diagnostics.clustering_updated
    assert diagnostics.vgae_loss is None

    cached = server.responsibilities.copy()
    diagnostics = server.refresh(1, histograms, rff_means * 2)
    np.testing.assert_array_equal(server.embeddings, expected)
    np.testing.assert_array_equal(server.responsibilities, cached)
    assert not diagnostics.embedding_updated and not diagnostics.clustering_updated


def test_server_initialization_and_refresh_order() -> None:
    config = load_config(
        ROOT / "configs" / "smoke.yaml",
        [
            "fedsoar.hybrid_interval=2",
            "fedsoar.embedding_interval=3",
            "fedsoar.clustering_interval=6",
            "fedsoar.initial_omega=0.7",
        ],
    ).fedsoar
    server = FedSOARServer(config, 4, 4, torch.device("cpu"), seed=17)
    assert server.omega == 0.7
    np.testing.assert_allclose(server.responsibilities, np.full((4, 2), 0.5))
    np.testing.assert_allclose(server.mixture_weights, [0.5, 0.5])
    assert server.gmm.estimator.n_init == 5
    assert server.gmm.estimator.init_params == "kmeans"
    assert server.gmm.estimator.covariance_type == "full"

    h = np.array([[0.8, 0.2], [0.75, 0.25], [0.2, 0.8], [0.25, 0.75]])
    phi = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]])
    for t in range(7):
        old_omega = server.omega
        old_embeddings = server.embeddings.copy()
        old_gamma = server.responsibilities.copy()
        info = server.refresh(t, h, phi)
        assert info.omega_updated == (t % 2 == 0)
        assert info.embedding_updated == (t % 3 == 0)
        assert info.clustering_updated == (t % 6 == 0)
        if info.omega_updated:
            gradient = info.mean_difference - config.hybrid_regularization * (1 - 2 * old_omega)
            assert np.isclose(info.omega_gradient, gradient)
            assert np.isclose(server.omega, old_omega - config.hybrid_learning_rate * gradient)
            assert np.isfinite(info.omega_objective)
        else:
            assert info.mean_difference is None and server.omega == old_omega
        if info.embedding_updated:
            graph = server.relation_state
            np.testing.assert_allclose(
                graph.hybrid,
                server.omega * graph.jsd_scaled + (1 - server.omega) * graph.mmd2_scaled,
            )
        else:
            np.testing.assert_array_equal(server.embeddings, old_embeddings)
        if info.clustering_updated:
            np.testing.assert_allclose(server.responsibilities.sum(axis=1), 1)
            np.testing.assert_allclose(server.mixture_weights, server.responsibilities.mean(axis=0))
        else:
            np.testing.assert_array_equal(server.responsibilities, old_gamma)


def test_hard_aggregation_preserves_all_client_shares() -> None:
    config = load_config(
        ROOT / "configs" / "smoke.yaml",
        [
            "fedsoar.hybrid_mode=fixed",
            "fedsoar.initial_omega=0.4",
            "fedsoar.embedding_mode=summaries",
            "fedsoar.hard_memberships=true",
        ],
    ).fedsoar
    server = FedSOARServer(config, 4, 4, torch.device("cpu"), seed=1)
    h = np.array([[0.8, 0.2], [0.75, 0.25], [0.9, 0.1], [0.25, 0.75]])
    phi = np.array([[1, 0], [1, 0], [1, 0], [0, 1]], dtype=np.float64)
    info = server.refresh(0, h, phi)
    assert not info.omega_updated and server.omega == 0.4
    assert np.isin(server.responsibilities, (0, 1)).all()
    np.testing.assert_allclose(np.sort(server.mixture_weights), [0.25, 0.75])
    delta, priors = server.aggregate([{"weight": torch.tensor(4.0)}], [3], [8])
    np.testing.assert_allclose(priors, server.mixture_weights)
    assert np.isclose(delta["weight"].item(), 1.0)
