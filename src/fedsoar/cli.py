"""Command-line interface."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from fedsoar.config import load_config
from fedsoar.data import build_datasets
from fedsoar.data.protocol import Protocol
from fedsoar.federated import FederatedTrainer
from fedsoar.utils import atomic_json_dump, configure_logging


def _parser(prog: str = "fedsoar") -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=prog)
    parser.add_argument("--verbose", action="store_true")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser("train", help="run a federated experiment")
    train.add_argument("--config", required=True, type=Path)
    train.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    train.add_argument("--run-dir", type=Path)
    train.add_argument("--resume", type=Path)

    inspect = subparsers.add_parser("inspect-partition", help="summarize a partition")
    inspect.add_argument("--config", required=True, type=Path)
    inspect.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    export = subparsers.add_parser(
        "partition",
        help="write disjoint training, local test and participation indices without training",
    )
    export.add_argument("--config", required=True, type=Path)
    export.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    export.add_argument("--output", required=True, type=Path)
    return parser


def main(argv: list[str] | None = None, *, prog: str = "fedsoar") -> int:
    parser = _parser(prog=prog)
    args = parser.parse_args(argv)
    configure_logging(args.verbose)
    config = load_config(args.config, args.set)
    if args.command == "train":
        trainer = FederatedTrainer(config, run_dir=args.run_dir, resume=args.resume)
        print(json.dumps(trainer.run(), indent=2))
        return 0
    if args.command in {"inspect-partition", "partition"}:
        if (
            args.command == "partition"
            and args.output.exists()
            and (not args.output.is_dir() or any(args.output.iterdir()))
        ):
            parser.error("Use a new or empty partition output directory")
        bundle = build_datasets(config.data, config.experiment.seed)
        protocol = Protocol.build(config, bundle)
        partition = protocol.training
        if args.command == "partition":
            protocol.save(args.output)
            atomic_json_dump(config.to_dict(), args.output / "config.json")
        sizes = np.asarray([len(indices) for indices in partition.client_indices])
        report = {
            "dataset": config.data.name,
            "metadata": {
                k: v
                for k, v in partition.metadata.items()
                if k not in {"realized_class_histograms", "group_assignments", "domain_ids"}
            },
            "local_test_samples": sum(len(row) for row in protocol.heldout),
            "full_test_samples": len(bundle.test),
            "rounds": len(protocol.schedule),
            "clients_per_round": config.data.clients_per_round,
            "scenario": config.data.stress,
            "client_size_min": int(sizes.min()),
            "client_size_max": int(sizes.max()),
            "assigned_unique_samples": int(
                np.unique(np.concatenate(partition.client_indices)).size
            ),
            "domain_membership_shape": list(partition.domain_memberships.shape),
        }
        print(json.dumps(report, indent=2))
        return 0
    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
