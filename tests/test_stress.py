"""Check identity rotation, adjacent mass exchanges and training-only OOD injection."""

import json

import numpy as np
import pytest
import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor

from fedsoar.config import DataConfig
from fedsoar.data.partition import build_local_test_indices, build_partition
from fedsoar.data.stress import StressPlan


def make_plan(mode, budget=20, classes=10):
    config = DataConfig(stress=mode, samples_per_client=budget, image_size=8, download=False)
    labels = np.repeat(np.arange(classes), config.num_clients * budget // classes)
    partition = build_partition(labels, config, seed=8)
    return StressPlan(config, labels, partition, seed=8)


def test_replacement_preserves_active_dataset_and_changes_only_incoming_slots():
    plan = make_plan("replacement")
    base, slots = plan.advance(19)
    assert not slots
    changed, slots = plan.advance(20)
    assert len(slots) == 40
    assert set(plan.active_ids[slots]) == set(range(200, 240))
    assert set(plan.inactive_ids) == set(slots)
    np.testing.assert_array_equal(np.bincount(plan.groups[slots]), np.full(5, 8))
    for i in range(200):
        same = np.array_equal(changed.client_indices[i], base.client_indices[i])
        assert same == (i not in slots)
        for block in plan.blocks:
            old = np.isin(plan.labels[base.client_indices[i]], block).sum()
            new = np.isin(plan.labels[changed.client_indices[i]], block).sum()
            assert old == new
    changed.validate(len(plan.labels), 20)
    assert not plan.advance(21)[1]
    plan.advance(40)
    assert len(set(plan.active_ids)) == 200
    assert len(set(plan.active_ids).intersection(plan.inactive_ids)) == 0
    assert set(plan.active_ids).union(plan.inactive_ids) == set(range(240))


@pytest.mark.parametrize(("budget", "classes"), [(20, 10), (250, 100), (500, 200)])
def test_shift_moves_five_percent_to_adjacent_blocks_and_stops(budget, classes):
    plan = make_plan("shift", budget, classes)
    original, _ = plan.advance(99)
    previous = np.zeros((200, budget), dtype=bool)
    for step, index in enumerate((100, 125, 150, 175), start=1):
        shifted, slots = plan.advance(index)
        assert not slots
        assert shifted.metadata["shift_fraction"] == step / 20
        changed = np.asarray(original.client_indices) != np.asarray(shifted.client_indices)
        assert not np.any(previous & ~changed)
        assert changed.sum() == 200 * budget * step // 20
        assert np.max(np.abs(changed.sum(axis=1) - budget * step / 20)) <= 0.5
        dest = plan.sample_blocks[np.asarray(shifted.client_indices)]
        assert np.all(np.abs(dest - plan.groups[:, None])[changed] == 1)
        source = plan.sample_blocks[np.asarray(original.client_indices)]
        assert np.all(dest[changed] != source[changed])
        assert np.allclose(
            np.abs(original.class_profiles - shifted.class_profiles).sum(axis=1),
            2 * changed.sum(axis=1) / budget,
        )
        shifted.validate(len(plan.labels), budget)
        previous = changed
    assert plan.advance(299)[0] is shifted


@pytest.mark.parametrize("mode", ["shift", "replacement", "none"])
def test_export_and_resume_recreate_the_same_partitions(mode):
    plan = make_plan(mode)
    split, _ = plan.advance(0)
    exported = json.loads(json.dumps(plan.to_jsonable(182)))
    assert plan.partition is split
    assert exported["pool_size"] == (240 if mode == "replacement" else 200)
    replay = np.stack(split.client_indices)
    for event in exported["events"]:
        replay[event["slots"]] = event["client_indices"]
        current, _ = plan.advance(event["round"] - 1)
        np.testing.assert_equal(replay, current.client_indices)
    resumed = make_plan(mode)
    recovered, slots = resumed.advance(181)
    assert not slots
    np.testing.assert_equal(replay, recovered.client_indices)
    np.testing.assert_equal(plan.active_ids, resumed.active_ids)
    assert plan.advance(0)[0] is split


def test_ood_is_applied_to_selected_clients_only_and_rounding_is_reproducible(monkeypatch):
    plan = make_plan("ood")

    def fake_svhn(root, split, download):
        assert split == "train" and not download
        return [(Image.new("RGB", (32, 32), "white"), 999)]

    monkeypatch.setattr("fedsoar.data.stress.SVHN", fake_svhn)
    assert len(plan.ood_clients) == 40
    selected = plan.ood_clients[0]
    unaffected = next(i for i in range(200) if i not in plan.ood_clients)
    assert not plan.to_jsonable(150)["events"]
    assert plan.to_jsonable(151)["events"][0]["slots"] == plan.ood_clients
    assert plan.batch_transform(selected, 149, to_tensor) is None
    assert plan.batch_transform(unaffected, 150, to_tensor) is None

    def epoch():
        inject = plan.batch_transform(selected, 150, to_tensor)
        outputs = []
        for _ in range(5):
            x, y = inject(torch.zeros(32, 3, 8, 8), torch.full((32,), -1))
            assert 1 <= int((y >= 0).sum()) <= 2
            assert (y < 10).all()
            assert x[y >= 0].eq(1).all() and x[y < 0].eq(0).all()
            outputs.append(y)
        return torch.cat(outputs)

    labels = epoch()
    assert int((labels >= 0).sum()) == 8
    assert torch.equal(labels, epoch())


def test_shift_exports_updated_local_tests_without_affecting_training():
    plan = make_plan("shift")
    test_labels = np.tile(np.arange(10), 200)
    with_test = plan.to_jsonable(300, test_labels=test_labels)
    no_test = plan.to_jsonable(300)
    assert [ev["round"] for ev in with_test["events"]] == [101, 126, 151, 176]
    for event, plain in zip(with_test["events"], no_test["events"], strict=True):
        current, _ = plan.advance(event["round"] - 1)
        held_out = event.pop("local_test_indices")
        assert event == plain
        np.testing.assert_array_equal(held_out, build_local_test_indices(test_labels, current, 8))
        np.testing.assert_array_equal(np.sort(np.ravel(held_out)), np.arange(len(test_labels)))
