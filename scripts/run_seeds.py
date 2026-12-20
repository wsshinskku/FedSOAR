"""Train FedSOAR sequentially across a contiguous block of run seeds."""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/cifar100.yaml"))
    parser.add_argument("--start", type=int, default=0, help="First run seed (default 0)")
    parser.add_argument("--count", type=int, default=50, help="Number of runs (default 50)")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without training")
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    if args.start < 0 or args.start + args.count > 2**32:
        parser.error("run seeds must fit in an unsigned 32-bit integer")
    for seed in range(args.start, args.start + args.count):
        command = [
            sys.executable,
            "-m",
            "fedsoar",
            "train",
            "--config",
            str(args.config),
            "--set",
            f"experiment.seed={seed}",
        ]
        print(shlex.join(command), flush=True)
        if not args.dry_run:
            subprocess.run(command, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
