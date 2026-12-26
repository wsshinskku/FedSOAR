"""The standalone exporter and the actual training path share a single data protocol."""

import json
from pathlib import Path

import numpy as np
import pytest

from fedsoar.cli import main
from fedsoar.config import load_config
from fedsoar.federated import FederatedTrainer

ROOT = Path(__file__).resolve().parents[1]
SMOKE = ROOT / "configs/smoke.yaml"


def test_standalone_export_is_the_trainer_split(tmp_path):
    export, training = tmp_path / "export", tmp_path / "training"
    argv = ["partition", "--config", str(SMOKE), "--output", str(export)]
    assert main(argv) == 0
    assert not (export / "checkpoints").exists()
    trainer = FederatedTrainer(load_config(SMOKE), run_dir=training)
    for name in ("partition", "participation", "local_test", "stress", "config"):
        assert (export / f"{name}.json").read_bytes() == (training / f"{name}.json").read_bytes()
    with pytest.raises(SystemExit):
        main(argv)
    assert np.array_equal(trainer.schedule, json.loads((export / "participation.json").read_text()))
    summary = trainer.run()
    assert 0 <= summary["local_accuracy"] <= 1
    assert all("mean_difference" in row for row in trainer.round_times)
    assert all(row["mean_difference"] is not None for row in trainer.round_times)


def test_only_one_training_method():
    with pytest.raises(ValueError, match="Only FedSOAR"):
        load_config(SMOKE, ["federated.method=unavailable"])


def test_stress_export_contains_shifted_evaluation(tmp_path):
    settings = ["federated.rounds=101", "data.stress=shift", "data.samples_per_client=20"]
    args = ["partition", "--config", str(SMOKE), "--output", str(tmp_path)]
    for item in settings:
        args.extend(["--set", item])
    main(args)
    plan = json.loads((tmp_path / "stress.json").read_text())
    assert plan["events"][0]["round"] == 101
    indices = plan["events"][0]["local_test_indices"]
    assert len(indices) == 4 and len(set(np.concatenate(indices))) == 48
