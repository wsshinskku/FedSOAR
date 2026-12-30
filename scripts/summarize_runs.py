"""Summarize completed FedSOAR seeds with sample SD and Student t intervals.

Accuracy is a fraction in the JSON output and a percentage in the printed table.
Missing metrics are excluded separately. Each seed contributes at most once per
experiment and method.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import t

Metrics = dict[str, float | None]
Stats = dict[str, float | int | None]


def statistic(values: list[float | None]) -> Stats:
    observed = np.asarray([v for v in values if v is not None], dtype=np.float64)
    n = len(observed)
    mean = float(observed.mean()) if n else None
    sd = float(observed.std(ddof=1)) if n > 1 else None
    half = float(t.ppf(0.975, n - 1) * sd / math.sqrt(n)) if sd is not None else None
    return {
        "n": n,
        "mean": mean,
        "std": sd,
        "ci95_half_width": half,
        "ci95_low": mean - half if half is not None else None,
        "ci95_high": mean + half if half is not None else None,
    }


def _metrics(summary: dict[str, Any], path: Path) -> Metrics:
    curve = summary.get("curve") or {}
    metrics = {
        "balanced_accuracy": curve.get("final"),
        "local_accuracy": summary.get("local_accuracy"),
        "convergence_round": curve.get("convergence_round_90pct_final"),
        "mean_round_seconds": summary.get("mean_round_seconds"),
    }
    for key, value in metrics.items():
        if value is None:
            continue
        if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{path} has invalid {key}")
        if key.endswith("accuracy") and value > 1:
            raise ValueError(f"{path} requires {key} in [0, 1]")
    return metrics


def aggregate_runs(root: Path, experiment: str | None = None) -> dict[str, Any]:
    groups: dict[tuple[str, str], dict[int, Metrics]] = defaultdict(dict)
    modes: dict[tuple[str, str], str] = {}
    for path in sorted(root.rglob("summary.json")):
        summary = json.loads(path.read_text(encoding="utf-8"))
        name = summary.get("experiment")
        if experiment and name != experiment:
            continue
        method = summary.get("method", "fedsoar")
        seed = summary.get("seed")
        if not name or not method or type(seed) is not int:
            raise ValueError(f"{path} needs a run name, method and integer seed")
        mode = summary.get("hybrid_mode", "unspecified")
        if modes.setdefault((name, method), mode) != mode:
            raise ValueError(f"mixed hybrid modes for {name}/{method}. Use separate experiments.")
        metrics = _metrics(summary, path)
        records = groups[(name, method)]
        if seed in records and records[seed] != metrics:
            raise ValueError(f"conflicting summaries for {name}/{method}, seed {seed}")
        records[seed] = metrics
    if not groups:
        raise ValueError("No matching summary.json files found")

    result = {}
    for (name, method), records in sorted(groups.items()):
        result[f"{name}:{method}"] = {
            "experiment": name,
            "method": method,
            "hybrid_mode": modes[name, method],
            "seeds": sorted(records),
            "accuracy_unit": "fraction",
            **{
                key: statistic([record[key] for record in records.values()])
                for key in next(iter(records.values()))
            },
        }
    return result


def _cell(stats: Stats, scale: int = 1) -> str:
    if not stats["n"]:
        return "—"
    mean = f"{stats['mean'] * scale:.3f}"
    if stats["n"] == 1:
        return f"{mean} (n=1)"
    return (
        f"{mean} ± {stats['std'] * scale:.3f} "
        f"[{stats['ci95_low'] * scale:.3f}, {stats['ci95_high'] * scale:.3f}] "
        f"(n={stats['n']})"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs"))
    parser.add_argument("--experiment", help="Optional exact experiment name")
    parser.add_argument("--output", type=Path, help="Optional aggregate JSON path")
    args = parser.parse_args()
    try:
        aggregate = aggregate_runs(args.root, args.experiment)
    except ValueError as error:
        parser.error(str(error))
    print("Mean ± sample SD [95% CI]\n")
    print(
        "| Experiment | Method | Seeds | Balanced accuracy (%) | Local accuracy (%) | Convergence | Time/round (s) |"
    )
    print("|---|---|---:|---:|---:|---:|---:|")
    for group in aggregate.values():
        print(
            f"| {group['experiment']} | {group['method']} | {len(group['seeds'])} | "
            f"{_cell(group['balanced_accuracy'], 100)} | {_cell(group['local_accuracy'], 100)} | "
            f"{_cell(group['convergence_round'])} | {_cell(group['mean_round_seconds'])} |"
        )
    if args.output:
        if args.output.name == "summary.json":
            parser.error("Choose a distinct aggregate filename to preserve per-seed summary.json")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(aggregate, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
