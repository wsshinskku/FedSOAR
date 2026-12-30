"""Server-side FedSOAR structural refresh and aggregation state."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch

from fedsoar.config import FedSOARConfig
from fedsoar.methods.aggregation import aggregate_fedsoar
from fedsoar.methods.gmm import GMMState, SoftGMM
from fedsoar.methods.relations import RelationEngine, RelationState
from fedsoar.methods.vgae import (
    VariationalGraphAutoencoder,
    fit_vgae,
)


@dataclass(slots=True)
class RefreshDiagnostics:
    omega_updated: bool = False
    embedding_updated: bool = False
    clustering_updated: bool = False
    omega_gradient: float | None = None
    mean_difference: float | None = None
    omega_objective: float | None = None
    graph_omega: float | None = None
    omega_pairs: int | None = None
    omega_mse_before: float | None = None
    omega_at_boundary: bool | None = None
    vgae_loss: float | None = None
    vgae_reconstruction: float | None = None
    vgae_kl: float | None = None
    gmm_wss: float | None = None
    gmm_converged: bool | None = None


def update_gram(updates: Sequence[dict[str, torch.Tensor]]) -> np.ndarray:
    """Dot products of concatenated model deltas, one tensor block at a time."""
    n = len(updates)
    gram = torch.zeros((n, n), dtype=torch.float64)
    if not n:
        return gram.numpy()
    # model_delta already detached the floating-point updates and moved them to CPU.
    for name in updates[0]:
        block = torch.stack([update[name].reshape(-1) for update in updates])
        if block.is_complex():
            block = torch.view_as_real(block).flatten(start_dim=1)
        block = block.double()
        gram.addmm_(block, block.T)
    return gram.numpy()


class FedSOARServer:
    def __init__(
        self,
        config: FedSOARConfig,
        clients: int,
        node_feature_dimension: int,
        device: torch.device,
        seed: int,
    ) -> None:
        self.config = config
        self.clients = clients
        self.device = device
        initial_omega = {
            "regls": config.initial_omega,
            "adaptive": config.initial_omega,
            "fixed": config.initial_omega,
            "jsd_only": 1.0,
            "mmd_only": 0.0,
        }[config.hybrid_mode]
        self.relations = RelationEngine(
            clients=clients,
            neighbors=config.graph_neighbors,
            temperature=config.graph_temperature,
            scale_epsilon=config.scale_epsilon,
            omega=initial_omega,
        )
        self.vgae = VariationalGraphAutoencoder(
            node_feature_dimension,
            config.vgae_hidden_dimension,
            config.embedding_dimension,
        ).to(device)
        self.vgae_optimizer = torch.optim.Adam(self.vgae.parameters(), lr=config.vgae_learning_rate)
        self.gmm = SoftGMM(
            clusters=config.gmm_clusters,
            regularization=config.gmm_reg_covar,
            max_iterations=config.gmm_max_iterations,
            seed=seed,
        )
        self.embeddings = np.zeros((clients, config.embedding_dimension), dtype=np.float64)
        self.responsibilities = np.full((clients, config.gmm_clusters), 1.0 / config.gmm_clusters)
        self.mixture_weights = np.full(config.gmm_clusters, 1.0 / config.gmm_clusters)
        self.relation_state: RelationState | None = None
        self.gmm_state: GMMState | None = None

    @property
    def omega(self) -> float:
        return self.relations.omega

    @property
    def wss(self) -> float | None:
        return None if self.gmm_state is None else self.gmm_state.wss

    def refresh(
        self,
        round_index: int,
        histograms: np.ndarray,
        rff_means: np.ndarray,
    ) -> RefreshDiagnostics:
        cfg = self.config
        diagnostics = RefreshDiagnostics()
        weight_due = round_index % cfg.hybrid_interval == 0
        embedding_due = round_index % cfg.embedding_interval == 0
        clustering_due = round_index % cfg.clustering_interval == 0

        if (weight_due and cfg.hybrid_mode in {"regls", "adaptive"}) or embedding_due:
            self.relations.discrepancies(histograms, rff_means)
        # Preserve the original pre-graph ordering for legacy runs only.
        if weight_due and cfg.hybrid_mode == "adaptive":
            diagnostics.omega_gradient = self.relations.update_omega(
                cfg.hybrid_learning_rate, cfg.hybrid_regularization
            )
            diagnostics.mean_difference = self.relations.mean_difference
            diagnostics.omega_objective = self.relations.objective(cfg.hybrid_regularization)
            diagnostics.omega_updated = True
        if embedding_due:
            diagnostics.graph_omega = self.omega
            self.relation_state = self.relations.graph()
            node_features = np.concatenate([histograms, rff_means], axis=1)
            if cfg.embedding_mode == "vgae":
                self.embeddings, vgae = fit_vgae(
                    self.vgae,
                    self.vgae_optimizer,
                    node_features,
                    self.relation_state.adjacency,
                    cfg.vgae_epochs,
                    cfg.vgae_kl_weight,
                    self.device,
                    positive_weighting=cfg.vgae_positive_weighting,
                    add_self_loops=cfg.vgae_self_loops,
                )
                diagnostics.vgae_loss = vgae.loss
                diagnostics.vgae_reconstruction = vgae.reconstruction
                diagnostics.vgae_kl = vgae.kl
            elif cfg.embedding_mode == "summaries":
                # The no-VGAE ablation fits the GMM directly on cached summaries.
                self.embeddings = node_features.copy()
            else:
                raise ValueError("embedding_mode must be vgae or summaries")
            diagnostics.embedding_updated = True
        if clustering_due:
            self.gmm_state = self.gmm.fit(self.embeddings)
            if cfg.hard_memberships:
                responsibilities = np.eye(cfg.gmm_clusters)[
                    self.gmm_state.responsibilities.argmax(axis=1)
                ]
                differences = self.embeddings[:, None, :] - self.gmm_state.means[None, :, :]
                hard_wss = float(
                    np.sum(responsibilities * np.sum(differences * differences, axis=2))
                )
                self.gmm_state = GMMState(
                    responsibilities=responsibilities,
                    mixture_weights=responsibilities.mean(axis=0),
                    means=self.gmm_state.means,
                    covariances=self.gmm_state.covariances,
                    wss=hard_wss,
                    converged=self.gmm_state.converged,
                    iterations=self.gmm_state.iterations,
                )
            self.responsibilities = self.gmm_state.responsibilities
            self.mixture_weights = self.gmm_state.mixture_weights
            diagnostics.clustering_updated = True
            diagnostics.gmm_wss = self.gmm_state.wss
            diagnostics.gmm_converged = self.gmm_state.converged
        return diagnostics

    def fit_after_aggregation(
        self,
        round_index: int,
        updates: Sequence[dict[str, torch.Tensor]],
        participant_ids: Sequence[int],
        diagnostics: RefreshDiagnostics,
    ) -> None:
        """Fit the scalar for future graphs without rebuilding current memberships."""
        cfg = self.config
        if cfg.hybrid_mode != "regls" or round_index % cfg.hybrid_interval:
            return
        # Keep the historical full-cache statistic for trace comparisons only.
        diagnostics.mean_difference = self.relations.mean_difference
        diagnostics.omega_pairs = 0
        if len(updates) < 2:
            return
        fit = self.relations.fit_regls(
            participant_ids,
            update_gram(updates),
            cfg.hybrid_learning_rate,
            cfg.hybrid_regularization,
        )
        if fit is None:
            return
        diagnostics.omega_updated = True
        diagnostics.omega_pairs = fit.pairs
        diagnostics.omega_gradient = fit.gradient
        diagnostics.omega_mse_before = fit.mse_before
        diagnostics.omega_objective = fit.objective_after
        diagnostics.omega_at_boundary = self.omega in (0.0, 1.0)

    def aggregate(
        self,
        updates: Sequence[dict[str, torch.Tensor]],
        participant_ids: Sequence[int],
        sample_counts: Sequence[int],
        *,
        population_counts: Sequence[int] | None = None,
    ) -> tuple[dict[str, torch.Tensor], np.ndarray]:
        return aggregate_fedsoar(
            updates=updates,
            participant_ids=participant_ids,
            responsibilities=self.responsibilities,
            mixture_weights=self.mixture_weights,
            sample_counts=sample_counts,
            epsilon=self.config.aggregation_epsilon,
            sample_weighted=self.config.sample_weighted_updates,
            population_counts=population_counts,
        )

    def state_dict(self) -> dict[str, Any]:
        gmm_state = None
        if self.gmm_state is not None:
            gmm_state = asdict(self.gmm_state)
            gmm_state = {
                key: torch.from_numpy(value) if isinstance(value, np.ndarray) else value
                for key, value in gmm_state.items()
            }
        return {
            "omega": self.omega,
            "vgae": self.vgae.state_dict(),
            "vgae_optimizer": self.vgae_optimizer.state_dict(),
            "embeddings": torch.from_numpy(self.embeddings),
            "responsibilities": torch.from_numpy(self.responsibilities),
            "mixture_weights": torch.from_numpy(self.mixture_weights),
            "gmm_state": gmm_state,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.relations.omega = float(state["omega"])
        self.vgae.load_state_dict(state["vgae"])
        self.vgae_optimizer.load_state_dict(state["vgae_optimizer"])
        self.embeddings = state["embeddings"].cpu().numpy()
        self.responsibilities = state["responsibilities"].cpu().numpy()
        self.mixture_weights = state["mixture_weights"].cpu().numpy()
        if state.get("gmm_state") is not None:
            gmm_state = {
                key: value.cpu().numpy() if torch.is_tensor(value) else value
                for key, value in state["gmm_state"].items()
            }
            self.gmm_state = GMMState(**gmm_state)
