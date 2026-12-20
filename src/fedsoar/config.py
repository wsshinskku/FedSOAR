"""Typed configuration loading with recursive YAML inheritance."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(slots=True)
class ExperimentConfig:
    name: str = "fedsoar"
    output_dir: str = "runs"
    seed: int = 0
    device: str = "auto"
    deterministic: bool = True


@dataclass(slots=True)
class DataConfig:
    name: str = "cifar100"
    root: str = "data"
    download: bool = True
    num_clients: int = 200
    clients_per_round: int = 20
    partition: str = "structured"
    alpha: float = 0.3
    samples_per_client: int | None = None
    min_samples_per_client: int = 16
    num_workers: int = 4
    image_size: int = 32
    structured_groups: int = 5
    stress: str = "none"
    domain_shift_strength: float = 0.15


@dataclass(slots=True)
class ModelConfig:
    name: str = "mobilenet_v2_small"
    width_multiplier: float = 0.5
    dropout: float = 0.2


@dataclass(slots=True)
class FederatedConfig:
    rounds: int = 300
    local_epochs: int = 5
    batch_size: int = 32
    learning_rate: float = 0.01
    momentum: float = 0.9
    weight_decay: float = 1.0e-4
    server_learning_rate: float = 1.0
    method: str = "fedsoar"
    eval_every: int = 1
    checkpoint_every: int = 20
    bootstrap_summaries: bool = True
    summary_batch_size: int = 128
    max_summary_samples: int | None = None
    amp: bool = True


@dataclass(slots=True)
class FedSOARConfig:
    rff_dimension: int = 256
    rff_gamma: float = 1.0
    normalize_features: bool = False
    hybrid_mode: str = "adaptive"
    embedding_dimension: int = 16
    vgae_hidden_dimension: int = 64
    vgae_epochs: int = 50
    vgae_learning_rate: float = 0.01
    vgae_kl_weight: float = 1.0
    vgae_positive_weighting: bool = False
    vgae_self_loops: bool = True
    embedding_mode: str = "vgae"
    gmm_clusters: int = 5
    gmm_max_iterations: int = 100
    gmm_reg_covar: float = 1.0e-6
    hard_memberships: bool = False
    graph_neighbors: int = 20
    histogram_beta: float = 1.0
    graph_temperature: float = 0.5
    hybrid_regularization: float = 0.01
    hybrid_learning_rate: float = 0.05
    hybrid_interval: int = 5
    embedding_interval: int = 10
    clustering_interval: int = 20
    scale_epsilon: float = 1.0e-12
    aggregation_epsilon: float = 1.0e-12
    sample_weighted_updates: bool = False
    initial_omega: float = 0.5


# Keep the original class name importable for existing user code.
FedHyDRAConfig = FedSOARConfig


@dataclass(slots=True)
class Config:
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    federated: FederatedConfig = field(default_factory=FederatedConfig)
    fedsoar: FedSOARConfig = field(default_factory=FedSOARConfig)

    @property
    def fedhydra(self) -> FedSOARConfig:
        """Legacy configuration attribute."""
        return self.fedsoar

    @fedhydra.setter
    def fedhydra(self, value: FedSOARConfig) -> None:
        self.fedsoar = value

    def to_dict(self) -> dict[str, Any]:
        return canonical_config_dict(asdict(self))

    def validate(self) -> None:
        d, f, h = self.data, self.federated, self.fedhydra
        if d.num_clients < 2:
            raise ValueError("data.num_clients must be at least 2")
        if not 1 <= d.clients_per_round <= d.num_clients:
            raise ValueError("data.clients_per_round must be in [1, data.num_clients]")
        if d.partition not in {"iid", "dirichlet", "structured"}:
            raise ValueError("data.partition must be iid, dirichlet, or structured")
        if d.partition == "dirichlet" and d.alpha <= 0:
            raise ValueError("data.alpha must be positive")
        if d.min_samples_per_client < 1 or d.image_size < 1 or d.num_workers < 0:
            raise ValueError(
                "min_samples_per_client and image_size must be positive; num_workers cannot be negative"
            )
        if not 0 <= d.domain_shift_strength <= 1:
            raise ValueError("domain_shift_strength must be in [0, 1]")
        if d.samples_per_client is not None and d.samples_per_client < d.min_samples_per_client:
            raise ValueError("samples_per_client must meet the configured minimum")
        if d.partition == "structured" and (
            not 2 <= d.structured_groups <= d.num_clients or d.num_clients % d.structured_groups
        ):
            raise ValueError("Structured partitions need equal-size groups")
        if d.stress not in {"none", "replacement", "shift", "ood"}:
            raise ValueError("Expected none, replacement, shift or ood")
        if d.stress != "none" and d.partition != "structured":
            raise ValueError("Stress tests require a structured partition")
        if d.name == "digits_five" and (
            d.partition != "dirichlet"
            or d.num_clients % 5
            or d.image_size != 28
            or d.domain_shift_strength
        ):
            raise ValueError(
                "Digits-Five requires five equal client groups, Dirichlet splits, RGB 28 and no shift"
            )
        if f.rounds < 1 or f.local_epochs < 1 or f.batch_size < 1:
            raise ValueError("rounds, local_epochs, and batch_size must be positive")
        if f.learning_rate <= 0 or f.server_learning_rate <= 0:
            raise ValueError("local and server learning rates must be positive")
        if f.momentum < 0 or f.weight_decay < 0:
            raise ValueError("Momentum and weight decay cannot be negative")
        if f.method != "fedsoar":
            raise ValueError("Only FedSOAR is implemented")
        if f.summary_batch_size < 1 or (
            f.max_summary_samples is not None and f.max_summary_samples < 1
        ):
            raise ValueError("Summary batch size and optional sample limit must be positive")
        if not 0 <= self.experiment.seed < 2**32:
            raise ValueError("Use a nonnegative 32-bit seed")
        for section in (d, f, h, self.model):
            if any(isinstance(x, float) and not math.isfinite(x) for x in asdict(section).values()):
                raise ValueError("Settings must be finite")
        if self.model.width_multiplier <= 0 or not 0 <= self.model.dropout < 1:
            raise ValueError(
                "model width_multiplier must be positive and dropout must be in [0, 1)"
            )
        if f.eval_every < 1 or f.checkpoint_every < 1:
            raise ValueError("evaluation and checkpoint intervals must be positive")
        positive = {
            "rff_dimension": h.rff_dimension,
            "embedding_dimension": h.embedding_dimension,
            "vgae_hidden_dimension": h.vgae_hidden_dimension,
            "vgae_epochs": h.vgae_epochs,
            "gmm_clusters": h.gmm_clusters,
            "graph_neighbors": h.graph_neighbors,
            "hybrid_interval": h.hybrid_interval,
            "embedding_interval": h.embedding_interval,
            "clustering_interval": h.clustering_interval,
        }
        for name, value in positive.items():
            if value < 1:
                raise ValueError(f"fedsoar.{name} must be positive")
        if h.gmm_clusters > d.num_clients:
            raise ValueError("gmm_clusters cannot exceed num_clients")
        if h.graph_neighbors >= d.num_clients:
            raise ValueError("graph_neighbors must be smaller than num_clients")
        if h.clustering_interval < h.embedding_interval:
            raise ValueError("clustering_interval must be >= embedding_interval")
        if h.histogram_beta <= 0 or h.graph_temperature <= 0:
            raise ValueError("histogram_beta and graph_temperature must be positive")
        if h.rff_gamma <= 0 or h.hybrid_learning_rate <= 0:
            raise ValueError("rff_gamma and hybrid_learning_rate must be positive")
        if h.hybrid_regularization <= 0 or h.scale_epsilon <= 0:
            raise ValueError("hybrid_regularization and scale_epsilon must be positive")
        if h.aggregation_epsilon < 0 or h.gmm_reg_covar < 0:
            raise ValueError("aggregation_epsilon and gmm_reg_covar cannot be negative")
        if h.gmm_max_iterations < 1:
            raise ValueError("gmm_max_iterations must be positive")
        if not 0 <= h.initial_omega <= 1:
            raise ValueError("initial_omega must lie in [0, 1]")
        if h.hybrid_interval > h.embedding_interval:
            raise ValueError("hybrid_interval must be <= embedding_interval")
        if h.hybrid_mode not in {"adaptive", "fixed", "jsd_only", "mmd_only"}:
            raise ValueError("fedsoar.hybrid_mode must be adaptive, fixed, jsd_only, or mmd_only")
        if h.embedding_mode not in {"vgae", "summaries"}:
            raise ValueError("fedsoar.embedding_mode must be vgae or summaries")
        if not 0 < h.vgae_learning_rate or not 0 <= h.vgae_kl_weight:
            raise ValueError("invalid VGAE optimization settings")


_SECTIONS = {
    "experiment": ExperimentConfig,
    "data": DataConfig,
    "model": ModelConfig,
    "federated": FederatedConfig,
    "fedsoar": FedSOARConfig,
}


def canonical_config_dict(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize naming aliases without changing scientific settings.

    Normalize each YAML file before inheritance is merged so that a legacy child
    can override a renamed parent, and vice versa. This also lets checkpoint
    validation compare old and new configurations without relaxing its checks.
    """

    normalized = dict(raw)
    if "fedhydra" in normalized:
        if "fedsoar" in normalized:
            raise ValueError("use only one of the fedsoar and legacy fedhydra sections per file")
        normalized["fedsoar"] = normalized.pop("fedhydra")
    federated = normalized.get("federated")
    if isinstance(federated, dict) and federated.get("method") == "fedhydra":
        normalized["federated"] = {**federated, "method": "fedsoar"}
    return normalized


def _deep_merge(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _load_yaml_tree(path: Path, seen: set[Path] | None = None) -> dict[str, Any]:
    path = path.resolve()
    seen = set() if seen is None else seen
    if path in seen:
        raise ValueError(f"cyclic configuration inheritance at {path}")
    seen.add(path)
    with path.open("r", encoding="utf-8") as stream:
        raw = yaml.safe_load(stream) or {}
    if not isinstance(raw, dict):
        raise TypeError(f"configuration root must be a mapping: {path}")
    raw = canonical_config_dict(raw)
    base_name = raw.pop("_base_", None)
    if base_name is None:
        return raw
    base_path = (path.parent / str(base_name)).resolve()
    return _deep_merge(_load_yaml_tree(base_path, seen), raw)


def _set_nested(mapping: dict[str, Any], dotted_key: str, value: Any) -> None:
    keys = dotted_key.split(".")
    if len(keys) < 2:
        raise ValueError(f"override must use section.key syntax: {dotted_key}")
    cursor = mapping
    for key in keys[:-1]:
        child = cursor.setdefault(key, {})
        if not isinstance(child, dict):
            raise ValueError(f"cannot set nested override below {key}")
        cursor = child
    cursor[keys[-1]] = value


def load_config(path: str | Path, overrides: list[str] | None = None) -> Config:
    """Load a config file and optional ``section.key=value`` overrides."""

    raw = _load_yaml_tree(Path(path))
    for expression in overrides or []:
        if "=" not in expression:
            raise ValueError(f"override must be key=value: {expression}")
        key, encoded = expression.split("=", 1)
        if key.startswith("fedhydra."):
            key = "fedsoar." + key.removeprefix("fedhydra.")
        _set_nested(raw, key, yaml.safe_load(encoded))
    raw = canonical_config_dict(raw)

    unknown_sections = set(raw) - set(_SECTIONS)
    if unknown_sections:
        raise KeyError(f"unknown configuration sections: {sorted(unknown_sections)}")

    sections: dict[str, Any] = {}
    for name, section_type in _SECTIONS.items():
        values = raw.get(name, {})
        if not isinstance(values, dict):
            raise TypeError(f"configuration section {name} must be a mapping")
        known = set(section_type.__dataclass_fields__)
        unknown = set(values) - known
        if unknown:
            raise KeyError(f"unknown keys in {name}: {sorted(unknown)}")
        sections[name] = section_type(**values)

    config = Config(**sections)
    config.validate()
    return config
