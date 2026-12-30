"""Checks for sequential launches and per-metric run counts."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _run(name, *args, check=True):
    return subprocess.run(
        [sys.executable, str(SCRIPTS / name), *args], capture_output=True, text=True, check=check
    )


def test_seed_launcher() -> None:
    default = _run("run_seeds.py", "--dry-run").stdout.splitlines()
    assert len(default) == 50
    assert default[0].endswith("experiment.seed=0")
    assert default[-1].endswith("experiment.seed=49")
    commands = _run(
        "run_seeds.py",
        "--config",
        "configs/smoke.yaml",
        "--start",
        "7",
        "--count",
        "2",
        "--dry-run",
    ).stdout.splitlines()
    assert len(commands) == 2
    for i, cmd in enumerate(commands):
        assert f"-m fedsoar train --config configs/smoke.yaml --set experiment.seed={7 + i}" in cmd


@pytest.mark.parametrize(
    "flag,number", [("--start", "-1"), ("--count", "0"), ("--start", "4294967295")]
)
def test_seed_range_is_validated_before_launch(flag: str, number: str) -> None:
    result = _run("run_seeds.py", flag, number, "--dry-run", check=False)
    assert result.returncode != 0 and not result.stdout


def _write(path, seed, **values):
    path.mkdir()
    (path / "summary.json").write_text(
        json.dumps({"experiment": "demo", "method": "fedsoar", "seed": seed, **values}),
        encoding="utf-8",
    )


def test_metrics_are_fractions_with_per_metric_sample_sizes(tmp_path: Path) -> None:
    _write(tmp_path / "first", 7, curve={"final": 0.4}, local_accuracy=0.3)
    _write(tmp_path / "copy", 7, curve={"final": 0.4}, local_accuracy=0.3)
    _write(tmp_path / "second", 8, curve={"final": 0.6}, local_accuracy=None)
    target = tmp_path / "aggregate.json"
    table = _run("summarize_runs.py", "--root", tmp_path, "--output", target).stdout
    stats = json.loads(target.read_text(encoding="utf-8"))["demo:fedsoar"]
    assert stats["seeds"] == [7, 8]
    assert stats["balanced_accuracy"]["n"] == 2
    assert stats["balanced_accuracy"]["mean"] == pytest.approx(0.5)
    assert stats["balanced_accuracy"]["ci95_half_width"] == pytest.approx(1.27062047)
    assert stats["local_accuracy"]["mean"] == pytest.approx(0.3)
    assert stats["local_accuracy"]["n"] == 1
    assert stats["local_accuracy"]["ci95_low"] is None
    assert stats["local_accuracy"]["std"] is None
    assert stats["mean_round_seconds"]["n"] == 0
    assert stats["mean_round_seconds"]["mean"] is None
    assert "50.000" in table and "30.000 (n=1)" in table


def test_conflicting_repeated_seed_rejected(tmp_path: Path) -> None:
    _write(tmp_path / "first", 7, local_accuracy=0.3)
    _write(tmp_path / "second", 7, local_accuracy=0.8)
    result = _run("summarize_runs.py", "--root", tmp_path, check=False)
    assert result.returncode != 0
    assert "conflicting summaries" in result.stderr


def test_legacy_and_regls_summaries_never_pool_silently(tmp_path: Path) -> None:
    _write(tmp_path / "old", 7, local_accuracy=0.3)
    _write(tmp_path / "new", 8, local_accuracy=0.8, hybrid_mode="regls")
    result = _run("summarize_runs.py", "--root", tmp_path, check=False)
    assert result.returncode != 0
    assert "mixed hybrid modes" in result.stderr
