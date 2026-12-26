"""Deterministic replacement, label-shift and out-of-domain training schedules.

Round indices are zero-based in code and one-based in exported plans. Event
sizes and timing follow the paper. Exchanges are matched between paired clients,
replaced clients keep their slot index, and fractional examples are rounded.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torchvision.datasets import SVHN

from fedsoar.config import DataConfig
from fedsoar.data.partition import Partition, build_local_test_indices

BatchTransform = Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]


class StressPlan:
    """Track active slots and reconstruct their assignments from an initial split."""

    def __init__(
        self, config: DataConfig, labels: np.ndarray, partition: Partition, seed: int
    ) -> None:
        self.config, self.seed = config, seed
        self.mode = config.stress
        if self.mode not in {"none", "shift", "ood", "replacement"}:
            raise ValueError(f"unknown stress scenario {self.mode!r}")
        if self.mode != "none" and config.partition != "structured":
            raise ValueError("stress scenarios require a structured partition")
        self._base = partition
        self.labels = np.asarray(labels)
        self.n, classes = partition.class_profiles.shape
        self.groups = partition.domain_memberships.argmax(axis=1)
        self.blocks = np.array_split(np.arange(classes), partition.domain_memberships.shape[1])
        block_ids = np.repeat(np.arange(len(self.blocks)), [len(b) for b in self.blocks])
        self.sample_blocks = block_ids[self.labels]
        self.count = max(1, round(self.n / 5))
        self.ood_clients = (
            sorted(self._rng(1).choice(self.n, self.count, replace=False).tolist())
            if self.mode == "ood"
            else []
        )
        self._svhn: SVHN | None = None
        self._reset()

    def _rng(self, *keys: int) -> np.random.Generator:
        return np.random.default_rng([self.seed, 404, *keys])

    def _reset(self) -> None:
        self._last = -1
        self.partition = self._base
        self.active_ids = np.arange(self.n)
        self.inactive_ids = (
            np.arange(self.n, self.n + self.count)
            if self.mode == "replacement"
            else np.empty(0, dtype=np.int64)
        )

    def _events(self, rounds: int) -> range:
        if self.mode == "replacement":
            return range(20, rounds, 20)
        if self.mode == "shift":
            return range(100, min(rounds, 200), 25)
        return range(0)

    def _update(self, indices: list[np.ndarray], profiles: np.ndarray) -> None:
        realized = np.stack(
            [np.bincount(self.labels[ix], minlength=profiles.shape[1]) / len(ix) for ix in indices]
        )
        metadata = {
            **self._base.metadata,
            "stress": self.mode,
            "realized_class_histograms": realized.tolist(),
            "target_realized_l1_mean": float(np.abs(profiles - realized).sum(axis=1).mean()),
        }
        self.partition = Partition(indices, self._base.domain_memberships, profiles, metadata)
        self.partition.validate(len(self.labels), self.config.min_samples_per_client)

    def _replace(self, index: int) -> list[int]:
        """Redistribute only retiring clients' records within each group and block."""
        rng = self._rng(2, index)
        indices = self.partition.client_indices.copy()
        replaced: list[int] = []
        # Reserve positions stay in the same group when identities rotate.
        for group, reserve in enumerate(np.array_split(np.arange(self.count), len(self.blocks))):
            if not len(reserve):
                continue
            slots = rng.choice(np.flatnonzero(self.groups == group), len(reserve), replace=False)
            replaced.extend(slots.tolist())
            self.active_ids[slots], self.inactive_ids[reserve] = (
                self.inactive_ids[reserve],
                self.active_ids[slots],
            )
            pool = np.stack([indices[i] for i in slots])
            blocks = self.sample_blocks[pool]
            for block in np.unique(blocks):
                mask = blocks == block
                pool[mask] = rng.permutation(pool[mask])
            for i, ix in zip(slots, pool, strict=True):
                indices[i] = np.sort(ix)
        self._update(indices, self._base.class_profiles)
        return sorted(replaced)

    def _shift(self, step: int) -> None:
        """Exchange cumulative 5% quotas without reusing examples across clients.

        For A/B and D/E, each client trades its own block for its neighbor's.
        Clients within C pair up and exchange B for D, or D for B. Both blocks
        are adjacent to C. This avoids a wrap-around between A and E.
        """
        rng = self._rng(3)
        groups = [
            rng.permutation(np.flatnonzero(self.groups == g)) for g in range(len(self.blocks))
        ]
        pairs = []
        if len(groups) == 5:
            center = groups[2]
            if len(center) % 2:
                raise ValueError("label shift requires an even number of group C clients")
            pairs.append((center[::2], center[1::2], 1, 3))
            edges = (0, 3)
        elif len(groups) % 2 == 0:
            edges = range(0, len(groups), 2)
        else:
            raise ValueError("label shift requires five or an even number of groups")
        pairs.extend((groups[g], groups[g + 1], g, g + 1) for g in edges)
        indices = [ix.copy() for ix in self._base.client_indices]
        profiles = self._base.class_profiles.copy()
        for left, right, a, b in pairs:
            for j, (i, k) in enumerate(zip(left, right, strict=True)):
                # Alternate rounding for half records, e.g. 12.5 of 250.
                budget = len(indices[i])
                count = (step * budget + 10 * (j % 2)) // 20
                loc_i = rng.permutation(np.flatnonzero(self.sample_blocks[indices[i]] == a))[:count]
                loc_k = rng.permutation(np.flatnonzero(self.sample_blocks[indices[k]] == b))[:count]
                if min(len(loc_i), len(loc_k)) < count:
                    raise ValueError("insufficient source block samples for requested shift")
                indices[i][loc_i], indices[k][loc_k] = indices[k][loc_k], indices[i][loc_i]
                for block, sign in ((self.blocks[a], -1), (self.blocks[b], 1)):
                    delta = sign * count / budget / len(block)
                    profiles[i, block] += delta
                    profiles[k, block] -= delta
        profiles = np.maximum(profiles, 0)
        profiles /= profiles.sum(axis=1, keepdims=True)
        self._update(indices, profiles)
        self.partition.metadata["shift_fraction"] = step / 20

    def advance(self, round_index: int) -> tuple[Partition, list[int]]:
        """Replay missing events on resume. Return only this round's incoming slots."""
        if round_index < 0:
            raise ValueError("round_index must be nonnegative")
        if round_index < self._last:
            self._reset()
        replaced = []
        for index in self._events(round_index + 1):
            if index <= self._last:
                continue
            if self.mode == "replacement":
                slots = self._replace(index)
                if index == round_index:
                    replaced = slots
            else:
                self._shift((index - 100) // 25 + 1)
        self._last = round_index
        return self.partition, replaced

    def to_jsonable(self, rounds: int, *, test_labels: np.ndarray | None = None) -> dict[str, Any]:
        """Export changes to the base partition without reading images or moving time."""
        plan = StressPlan(self.config, self.labels, self._base, self.seed)
        events = []
        for index in plan._events(rounds):
            partition, slots = plan.advance(index)
            changed = slots or list(range(self.n))
            event = {
                "round": index + 1,
                "slots": changed,
                "client_indices": [partition.client_indices[i].tolist() for i in changed],
            }
            if self.mode == "replacement":
                event.update(
                    active_ids=plan.active_ids.tolist(), inactive_ids=plan.inactive_ids.tolist()
                )
            else:
                event.update(shift_fraction=partition.metadata["shift_fraction"])
                if test_labels is not None:
                    heldout = build_local_test_indices(test_labels, partition, self.seed)
                    event["local_test_indices"] = [ix.tolist() for ix in heldout]
            events.append(event)
        if self.mode == "ood" and rounds > 150:
            events.append({"round": 151, "slots": self.ood_clients, "svhn_fraction": 0.05})
        return {
            "scenario": self.mode,
            "seed": self.seed,
            "initial_active_ids": list(range(self.n)),
            "pool_size": self.n + len(self.inactive_ids),
            "events": events,
        }

    def batch_transform(
        self, client_id: int, round_index: int, transform: Callable[..., torch.Tensor]
    ) -> BatchTransform | None:
        """Return an OOD training hook for this client and round, if applicable."""
        if round_index < 150 or client_id not in self.ood_clients:
            return None
        if self._svhn is None:
            root = Path(self.config.root).expanduser() / "svhn"
            self._svhn = SVHN(str(root), split="train", download=self.config.download)
        source = self._svhn
        rng = self._rng(4, round_index, client_id)
        # A random initial phase and a carried remainder keep cumulative error
        # below one example for short or incomplete batches.
        remainder = int(rng.integers(20))
        size = self.config.image_size

        def inject(images: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            nonlocal remainder
            count, remainder = divmod(len(labels) + remainder, 20)
            for pos in rng.choice(len(labels), count, replace=False):
                image, _ = source[int(rng.integers(len(source)))]
                images[pos] = transform(image.convert("RGB").resize((size, size)))
                labels[pos] = int(rng.integers(self._base.class_profiles.shape[1]))
            return images, labels

        return inject
