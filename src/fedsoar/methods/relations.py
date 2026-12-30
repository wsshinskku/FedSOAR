"""FedSOAR calibrated hybrid discrepancies and top-k graph."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(slots=True)
class RelationState:
    jsd: np.ndarray
    mmd2: np.ndarray
    jsd_scaled: np.ndarray
    mmd2_scaled: np.ndarray
    hybrid: np.ndarray
    similarity: np.ndarray
    directed_edges: np.ndarray
    adjacency: np.ndarray


@dataclass(frozen=True, slots=True)
class RegLSFit:
    pairs: int
    gradient: float
    mse_before: float
    objective_after: float


def pairwise_jsd(histograms: np.ndarray) -> np.ndarray:
    histograms = np.asarray(histograms, dtype=np.float64)
    if histograms.ndim != 2:
        raise ValueError("histograms must be a two-dimensional array")
    if not np.isfinite(histograms).all() or np.any(histograms <= 0):
        raise ValueError("JSD expects strictly positive smoothed histograms")
    histograms = histograms / histograms.sum(axis=1, keepdims=True)
    left = histograms[:, None, :]
    right = histograms[None, :, :]
    midpoint = 0.5 * (left + right)
    divergence = 0.5 * np.sum(left * (np.log(left) - np.log(midpoint)), axis=2)
    divergence += 0.5 * np.sum(right * (np.log(right) - np.log(midpoint)), axis=2)
    divergence = np.maximum(0.5 * (divergence + divergence.T), 0.0)
    np.fill_diagonal(divergence, 0.0)
    return divergence


def pairwise_squared_distance(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("RFF means must be a finite two-dimensional array")
    norms = np.sum(values * values, axis=1, keepdims=True)
    distances = norms + norms.T - 2.0 * (values @ values.T)
    distances = np.maximum(0.5 * (distances + distances.T), 0.0)
    np.fill_diagonal(distances, 0.0)
    return distances


def calibrate(discrepancy: np.ndarray, epsilon: float) -> np.ndarray:
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("calibration epsilon must be positive")
    clients = discrepancy.shape[0]
    if clients < 2:
        return np.zeros_like(discrepancy, dtype=np.float64)
    maximum = float(np.max(discrepancy[np.triu_indices(clients, k=1)]))
    scaled = discrepancy / (maximum + epsilon)
    np.fill_diagonal(scaled, 0.0)
    return scaled


def projected_hybrid_update(
    omega: float,
    jsd_scaled: np.ndarray,
    mmd2_scaled: np.ndarray,
    learning_rate: float,
    regularization: float,
) -> tuple[float, float]:
    upper = np.triu_indices(jsd_scaled.shape[0], k=1)
    mean_difference = float(np.mean(jsd_scaled[upper] - mmd2_scaled[upper]))
    gradient = mean_difference - regularization * (1.0 - 2.0 * omega)
    updated = float(np.clip(omega - learning_rate * gradient, 0.0, 1.0))
    return updated, gradient


def topk_adjacency(
    hybrid: np.ndarray, neighbors: int, temperature: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("graph temperature must be positive")
    clients = hybrid.shape[0]
    if hybrid.shape != (clients, clients):
        raise ValueError("hybrid discrepancy must be square")
    if not 1 <= neighbors < clients:
        raise ValueError("neighbors must be in [1, clients-1]")
    similarity = np.exp(-hybrid / temperature)
    np.fill_diagonal(similarity, 0.0)
    ranking_values = similarity.copy()
    np.fill_diagonal(ranking_values, -np.inf)
    order = np.argsort(-ranking_values, axis=1, kind="stable")[:, :neighbors]
    directed = np.zeros((clients, clients), dtype=bool)
    directed[np.arange(clients)[:, None], order] = True
    support = directed | directed.T
    adjacency = np.where(support, similarity, 0.0)
    np.fill_diagonal(adjacency, 0.0)
    return similarity, directed, adjacency


class RelationEngine:
    def __init__(
        self,
        clients: int,
        neighbors: int,
        temperature: float,
        scale_epsilon: float,
        omega: float = 0.5,
    ) -> None:
        self.clients = clients
        if not 1 <= neighbors < clients or not 0 <= omega <= 1:
            raise ValueError("invalid neighborhood size or initial dual-scale weight")
        self.neighbors = neighbors
        self.temperature = temperature
        self.scale_epsilon = scale_epsilon
        self.omega = float(omega)
        self._jsd_scaled: np.ndarray | None = None
        self._mmd2_scaled: np.ndarray | None = None

    def discrepancies(self, histograms: np.ndarray, rff_means: np.ndarray) -> None:
        if histograms.shape[0] != self.clients or rff_means.shape[0] != self.clients:
            raise ValueError("summary cache does not contain the configured client count")
        self.jsd = pairwise_jsd(histograms)
        self.mmd2 = pairwise_squared_distance(rff_means)
        self._jsd_scaled = calibrate(self.jsd, self.scale_epsilon)
        self._mmd2_scaled = calibrate(self.mmd2, self.scale_epsilon)

    @property
    def mean_difference(self) -> float:
        """Pair mean m of the calibrated JSD minus squared MMD."""
        if self._jsd_scaled is None or self._mmd2_scaled is None:
            raise RuntimeError("compute discrepancies before measuring pair differences")
        upper = np.triu_indices(self.clients, k=1)
        return float(np.mean(self._jsd_scaled[upper] - self._mmd2_scaled[upper]))

    def objective(self, regularization: float) -> float:
        """Evaluate the legacy mean-discrepancy objective after projection."""
        if self._mmd2_scaled is None:
            raise RuntimeError("compute discrepancies before evaluating the objective")
        mean_b = float(self._mmd2_scaled[np.triu_indices(self.clients, k=1)].mean())
        return (
            mean_b
            + self.omega * self.mean_difference
            - regularization * self.omega * (1 - self.omega)
        )

    def update_omega(self, learning_rate: float, regularization: float) -> float:
        if self._jsd_scaled is None or self._mmd2_scaled is None:
            raise RuntimeError("compute discrepancies before updating omega")
        self.omega, gradient = projected_hybrid_update(
            self.omega,
            self._jsd_scaled,
            self._mmd2_scaled,
            learning_rate,
            regularization,
        )
        return gradient

    def fit_regls(
        self,
        participant_ids: Sequence[int],
        gram: np.ndarray,
        learning_rate: float,
        regularization: float,
    ) -> RegLSFit | None:
        """Take one projected step using the current participants' update Gram matrix."""
        if self._jsd_scaled is None or self._mmd2_scaled is None:
            raise RuntimeError("compute discrepancies before fitting omega")
        ids = np.asarray(participant_ids)
        gram = np.asarray(gram, dtype=np.float64)
        if ids.ndim != 1 or gram.shape != (ids.size, ids.size):
            raise ValueError("participant IDs must align with the update Gram matrix")
        if ids.size < 2:
            return None
        if (
            ids.dtype.kind not in "iu"
            or (ids < 0).any()
            or (ids >= self.clients).any()
            or np.unique(ids).size != ids.size
        ):
            raise ValueError("participant IDs must be distinct integer population indices")

        # Filter invalid updates before dividing. Each unordered pair contributes once.
        squared_norms = np.diag(gram)
        valid = np.flatnonzero(np.isfinite(squared_norms) & (squared_norms > 0))
        i, j = np.triu_indices(valid.size, k=1)
        i, j = valid[i], valid[j]
        finite = np.isfinite(gram[i, j])
        i, j = i[finite], j[finite]
        if not i.size:
            return None
        cosine = gram[i, j] / np.sqrt(squared_norms[i]) / np.sqrt(squared_norms[j])
        target = (1.0 - np.clip(cosine, -1.0, 1.0)) / 2.0

        # The calibration spans the whole cache. Only the loss uses participant pairs.
        pair = (ids[i], ids[j])
        b = self._mmd2_scaled[pair]
        x = self._jsd_scaled[pair] - b
        residual = b + self.omega * x - target
        gradient = 2.0 * float(np.mean(x * residual)) + 2.0 * regularization * (self.omega - 0.5)
        self.omega = float(np.clip(self.omega - learning_rate * gradient, 0.0, 1.0))
        mse_after = float(np.mean((b + self.omega * x - target) ** 2))
        return RegLSFit(
            pairs=int(i.size),
            gradient=gradient,
            mse_before=float(np.mean(residual**2)),
            objective_after=mse_after + regularization * (self.omega - 0.5) ** 2,
        )

    def graph(self) -> RelationState:
        if self._jsd_scaled is None or self._mmd2_scaled is None:
            raise RuntimeError("compute discrepancies before building a graph")
        hybrid = self.omega * self._jsd_scaled + (1.0 - self.omega) * self._mmd2_scaled
        similarity, directed, adjacency = topk_adjacency(hybrid, self.neighbors, self.temperature)
        return RelationState(
            jsd=self.jsd,
            mmd2=self.mmd2,
            jsd_scaled=self._jsd_scaled,
            mmd2_scaled=self._mmd2_scaled,
            hybrid=hybrid,
            similarity=similarity,
            directed_edges=directed,
            adjacency=adjacency,
        )
