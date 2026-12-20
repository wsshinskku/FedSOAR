"""Legacy import aliases for the single FedSOAR implementation."""

import sys
from importlib import import_module

from fedsoar import Config, FedHyDRAConfig, FedSOARConfig, __version__, load_config

__all__ = ["Config", "FedHyDRAConfig", "FedSOARConfig", "__version__", "load_config"]
for _name in (
    "config",
    "utils",
    "data",
    "data.datasets",
    "data.partition",
    "methods",
    "methods.aggregation",
    "methods.gmm",
    "methods.relations",
    "methods.summaries",
    "methods.vgae",
    "models",
    "models.mobilenet",
    "evaluation",
    "evaluation.metrics",
    "federated",
    "federated.client",
    "federated.server",
    "federated.trainer",
):
    _module = import_module("fedsoar." + _name)
    sys.modules[f"{__name__}.{_name}"] = _module
    if "." not in _name:
        globals()[_name] = _module
