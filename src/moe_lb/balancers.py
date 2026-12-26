"""Expert placement policies.

A placement is a boolean matrix ``[experts, devices]``, true where a device holds
a copy. Before each step a balancer sees the token counts of the earlier steps of
its layer and returns the placement to use. The simulator charges every copy that
appears between two placements as a migration.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from .forecast import Forecast, LastWindow

Placement = np.ndarray  # bool [experts, devices]


class Balancer(Protocol):
    name: str

    def placement(self, history: np.ndarray, num_devices: int) -> Placement:
        """``history`` is ``[steps so far, experts]``."""
        ...

    def lose_device(self, device: int, history: np.ndarray) -> None:
        """``device`` is gone. Later calls to ``placement`` pass one device fewer."""
        ...


def round_robin(num_experts: int, num_devices: int) -> Placement:
    p = np.zeros((num_experts, num_devices), dtype=bool)
    p[np.arange(num_experts), np.arange(num_experts) % num_devices] = True
    return p


def slots_per_device(num_experts: int, num_devices: int, extra_slots: int) -> int:
    return -(-(num_experts + extra_slots) // num_devices)


def expert_device_tokens(counts: np.ndarray, placement: Placement) -> np.ndarray:
    """Tokens each device processes for each expert, split equally over copies.

    ``placement`` may carry leading batch dimensions: ``[..., experts, devices]``.
    """
    copies = placement.sum(axis=-1)
    if (copies == 0).any():
        raise ValueError("placement leaves an expert without a device")
    return (counts / copies)[..., None] * placement


def add_replicas(counts: np.ndarray, placement: Placement, extra_slots: int) -> Placement:
    """Give each spare slot to the expert with the most tokens per copy.

    The copy goes to the least loaded device with a free slot that lacks it.
    """
    p = placement.copy()
    cap = slots_per_device(*p.shape, extra_slots)
    for _ in range(extra_slots):
        loads = expert_device_tokens(counts, p).sum(axis=0)
        open_slot = ~p & (p.sum(axis=0) < cap)
        per_copy = np.where(open_slot.any(axis=1), counts / p.sum(axis=1), -1.0)
        e = int(np.argmax(per_copy))
        if per_copy[e] < 0:
            break
        p[e, np.argmin(np.where(open_slot[e], loads, np.inf))] = True
    return p


def pack(counts: np.ndarray, num_devices: int, extra_slots: int = 0) -> Placement:
    """Place every copy from scratch, largest first, on the least loaded device.

    Copy counts are fixed first, giving each spare slot to the expert with the most
    tokens per copy. Devices hold at most ``slots_per_device`` copies.
    """
    num_experts = len(counts)
    copies = np.ones(num_experts, dtype=np.int64)
    for _ in range(extra_slots):
        per_copy = np.where(copies < num_devices, counts / copies, -1.0)
        e = int(np.argmax(per_copy))
        if per_copy[e] < 0:
            break
        copies[e] += 1
    cap = slots_per_device(num_experts, num_devices, extra_slots)
    p = np.zeros((num_experts, num_devices), dtype=bool)
    loads = np.zeros(num_devices)
    # Experts with several copies go first among equals: they have fewer choices.
    for e in np.lexsort((-copies, -(counts / copies))):
        for _ in range(copies[e]):
            free = ~p[e] & (p.sum(axis=0) < cap)
            if not free.any():
                break  # the remaining slots are on devices that already hold e
            d = int(np.argmin(np.where(free, loads, np.inf)))
            p[e, d] = True
            loads[d] += counts[e] / copies[e]
    return p


def relabel(new: Placement, old: Placement) -> Placement:
    """Rename the devices of ``new`` so that few copies have to move from ``old``.

    Devices are interchangeable, so matching each new device to the old device it
    overlaps most (greedily) changes migration but not balance.
    """
    overlap = new.T.astype(np.int64) @ old.astype(np.int64)
    out = np.zeros_like(new)
    for _ in range(new.shape[1]):
        nd, od = np.unravel_index(int(np.argmax(overlap)), overlap.shape)
        out[:, od] = new[:, nd]
        overlap[nd, :] = -1
        overlap[:, od] = -1
    return out


def rehome(placement: Placement, device: int, counts: np.ndarray) -> Placement:
    """Drop ``device`` and give every expert that lived only there a new one.

    Heaviest first, each to the device with the least load by ``counts``. Everything that
    survived stays where it is.
    """
    p = np.delete(placement, device, axis=1)
    copies = np.maximum(p.sum(axis=1), 1)
    loads = (counts / copies) @ p
    orphans = np.flatnonzero(~p.any(axis=1))
    for e in orphans[np.argsort(-counts[orphans], kind="stable")]:
        d = int(np.argmin(loads))
        p[e, d] = True
        loads[d] += counts[e]
    return p


class Placed:
    """Shared state: starts round-robin, and rehomes orphaned experts when a device is lost."""

    _current: Placement | None = None

    def _start(self, history: np.ndarray, num_devices: int) -> bool:
        """Create the first placement. True if there was none."""
        if self._current is not None:
            return False
        self._current = round_robin(history.shape[1], num_devices)
        return True

    def lose_device(self, device: int, history: np.ndarray) -> None:
        self._current = rehome(self._current, device, history[-8:].mean(axis=0))


class Static(Placed):
    """Round-robin, one copy each, never moves. The baseline."""

    name = "static"

    def placement(self, history: np.ndarray, num_devices: int) -> Placement:
        self._start(history, num_devices)
        return self._current

    def lose_device(self, device: int, history: np.ndarray) -> None:
        # It never looks at load, so orphans are dealt out by number of experts held.
        self._current = rehome(self._current, device, np.ones(history.shape[1]))


class Replicate(Placed):
    """Static until ``warmup`` steps are seen, then adds replicas once and freezes."""

    def __init__(self, extra_slots: int, warmup: int = 8) -> None:
        self.extra_slots, self.warmup = extra_slots, warmup
        self.name = f"replicate(+{extra_slots})"

    def placement(self, history: np.ndarray, num_devices: int) -> Placement:
        self._start(history, num_devices)
        if len(history) == self.warmup:
            self._current = add_replicas(history.mean(axis=0), self._current, self.extra_slots)
        return self._current


class Rebalance(Placed):
    """Repacks every ``every`` steps from the forecast load.

    It moves whether or not the move pays for itself.
    """

    def __init__(self, extra_slots: int = 0, every: int = 8, forecast: Forecast | None = None):
        self.extra_slots, self.every = extra_slots, every
        self.forecast = forecast or LastWindow()
        self.name = f"rebalance(+{extra_slots},every={every})"

    def placement(self, history: np.ndarray, num_devices: int) -> Placement:
        if not self._start(history, num_devices) and len(history) % self.every == 0:
            counts = history[-self.forecast.span(history) :].mean(axis=0)
            self._current = relabel(pack(counts, num_devices, self.extra_slots), self._current)
        return self._current


def eplb_pack(counts: np.ndarray, num_devices: int, extra_slots: int) -> Placement:
    """The global policy of DeepSeek's EPLB (https://github.com/deepseek-ai/EPLB).

    Every device holds the same number of copies, so spare slots are rounded up to fill
    the devices. Two copies of an expert may land on one device, which wastes a slot.
    """
    num_experts = len(counts)
    slots = slots_per_device(num_experts, num_devices, extra_slots)
    copies = np.ones(num_experts, dtype=np.int64)
    expert_of = list(range(num_experts))
    for _ in range(slots * num_devices - num_experts):
        e = int(np.argmax(counts / copies))
        copies[e] += 1
        expert_of.append(e)
    size = (counts / copies)[expert_of]
    p = np.zeros((num_experts, num_devices), dtype=bool)
    loads, held = np.zeros(num_devices), np.zeros(num_devices, dtype=np.int64)
    for i in np.argsort(-size, kind="stable"):
        d = int(np.argmin(np.where(held < slots, loads, np.inf)))
        p[expert_of[i], d] = True
        loads[d] += size[i]
        held[d] += 1
    return p


class Eplb(Placed):
    """EPLB run on a period, as vLLM and SGLang do. The existing tool to beat."""

    def __init__(self, extra_slots: int = 0, every: int = 8, window: int = 8) -> None:
        self.extra_slots, self.every, self.window = extra_slots, every, window
        self.name = f"eplb(+{extra_slots},every={every})"

    def placement(self, history: np.ndarray, num_devices: int) -> Placement:
        if not self._start(history, num_devices) and len(history) % self.every == 0:
            counts = history[-self.window :].mean(axis=0)
            self._current = eplb_pack(counts, num_devices, self.extra_slots)
        return self._current


class Oracle(Placed):
    """Repacks before every step from that step's own counts, and pays for the moves.

    Not available to a real system. It shows the imbalance that perfect prediction
    leaves behind.
    """

    def __init__(self, future: np.ndarray, extra_slots: int = 0) -> None:
        self.future, self.extra_slots = future, extra_slots
        self.name = f"oracle(+{extra_slots})"

    def placement(self, history: np.ndarray, num_devices: int) -> Placement:
        new = pack(self.future[len(history)], num_devices, self.extra_slots)
        self._current = new if self._current is None else relabel(new, self._current)
        return self._current
