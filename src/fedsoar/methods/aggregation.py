"""FedSOAR population shares and participant-only soft cluster updates."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import torch

TensorMap = Mapping[str, torch.Tensor]


def model_delta(
    local_state: TensorMap,
    global_state: TensorMap,
) -> dict[str, torch.Tensor]:
    delta: dict[str, torch.Tensor] = {}
    for name, global_value in global_state.items():
        if global_value.is_floating_point() or global_value.is_complex():
            delta[name] = local_state[name].detach().cpu() - global_value.detach().cpu()
    return delta


def aggregate_fedsoar(
    updates: Sequence[TensorMap],
    participant_ids: Sequence[int],
    responsibilities: np.ndarray,
    mixture_weights: np.ndarray,
    sample_counts: Sequence[int],
    epsilon: float,
    sample_weighted: bool = False,
    *,
    population_counts: Sequence[int] | None = None,
) -> tuple[dict[str, torch.Tensor], np.ndarray]:
    """Project cached population shares onto the participating update tensors.

    For each participant i the coefficient is the sum over k of
    pi[k] * Gamma[i,k] / (sum_{j in S} Gamma[j,k] + epsilon). A cluster
    missing from S contributes zero. No second normalization redistributes
    its share or cancels the stabilizer. In the unequal-size extension,
    multiply each membership by its client's sample count in both the
    population shares and the participant averages.
    """
    gamma = np.asarray(responsibilities, dtype=np.float64)
    if gamma.ndim != 2 or not all(gamma.shape) or not np.isfinite(gamma).all():
        raise ValueError("expected a finite, nonempty client-by-cluster matrix")
    if (gamma < 0).any() or not np.allclose(gamma.sum(axis=1), 1, atol=1e-6, rtol=0):
        raise ValueError("each membership row must be a probability vector")
    if not np.isfinite(epsilon) or epsilon < 0:
        raise ValueError("epsilon must be finite and nonnegative")
    ids = np.asarray(participant_ids)
    n_clients, clusters = gamma.shape
    if not updates or ids.shape != (len(updates),) or ids.dtype.kind not in "iu":
        raise ValueError("updates and integer participant IDs must be non-empty and aligned")
    if (ids < 0).any() or (ids >= n_clients).any() or np.unique(ids).size != ids.size:
        raise ValueError("participant IDs must be distinct and in range")
    counts = np.asarray(sample_counts, dtype=np.float64)
    if counts.shape != ids.shape or not np.isfinite(counts).all() or (counts <= 0).any():
        raise ValueError("expected one positive sample count per participant")

    priors = np.asarray(mixture_weights, dtype=np.float64)
    if priors.shape != (clusters,) or not np.allclose(priors, gamma.mean(axis=0)):
        raise ValueError("cached mixture shares must match all clients' memberships")
    contribution = gamma[ids]
    if sample_weighted:
        if population_counts is None:
            if len(ids) != n_clients:
                raise ValueError("partial sample weighting requires population_counts")
            population_counts = counts[np.argsort(ids)]
        sizes = np.asarray(population_counts, dtype=np.float64)
        if sizes.shape != (n_clients,) or not np.isfinite(sizes).all() or (sizes <= 0).any():
            raise ValueError("expected one positive sample count per population member")
        if not np.array_equal(sizes[ids], counts):
            raise ValueError("participant sample counts disagree with the population")
        priors = np.average(gamma, axis=0, weights=sizes)
        contribution *= counts[:, None]

    denominators = contribution.sum(axis=0) + epsilon
    fractions = np.divide(
        contribution, denominators, out=np.zeros_like(contribution), where=denominators > 0
    )
    # Collapse the cluster sum before touching large tensors. This needs
    # only M tensor additions for each named parameter, independent of K.
    weights = (fractions @ priors).tolist()
    if any(update.keys() != updates[0].keys() for update in updates):
        raise ValueError("participant updates must contain the same tensor names")
    result: dict[str, torch.Tensor] = {}
    for name, tensor in updates[0].items():
        accumulator = torch.zeros_like(tensor)
        for weight, update in zip(weights, updates, strict=True):
            if update[name].shape != tensor.shape:
                raise ValueError(f"participant tensor shapes differ for {name}")
            accumulator.add_(update[name], alpha=weight)
        result[name] = accumulator
    return result, priors


aggregate_fedhydra = aggregate_fedsoar


def apply_delta(
    global_state: TensorMap,
    delta: TensorMap,
    server_learning_rate: float,
) -> dict[str, torch.Tensor]:
    updated: dict[str, torch.Tensor] = {}
    for name, value in global_state.items():
        value = value.detach().cpu()
        if name in delta:
            updated[name] = value + delta[name] * server_learning_rate
        else:
            updated[name] = value.clone()
    return updated
