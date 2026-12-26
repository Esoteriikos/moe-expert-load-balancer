"""Discrete-step simulator for expert placement over a load tensor.

Each step of each layer: ask the balancer for a placement, charge the weights that
have to move, then charge every device its compute and its share of the all-to-all.
The step lasts as long as the slowest device. Layers run one after another.

Tokens start evenly spread over devices. A token stays put if its device holds a
copy of its expert, otherwise it goes to one of the copies, chosen evenly.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .balancers import Balancer, Placement, expert_device_tokens
from .costs import DeviceCosts, ExpertShape


def device_compute_s(
    counts: np.ndarray, placement: Placement, shape: ExpertShape, dev: DeviceCosts
) -> np.ndarray:
    """Compute seconds per device for one layer and step.

    Like the two functions below, accepts a batch of placements ``[..., experts, devices]``.
    """
    tokens = expert_device_tokens(counts, placement)
    return (tokens > 0).sum(axis=-2) * dev.per_expert_s(shape) + tokens.sum(
        axis=-2
    ) * dev.per_token_s(shape)


def device_transfer_s(
    counts: np.ndarray, placement: Placement, shape: ExpertShape, dev: DeviceCosts
) -> np.ndarray:
    """All-to-all seconds per device: dispatch to the experts, then combine back."""
    n = placement.shape[-1]
    remote = 1 - placement.sum(axis=-1) / n  # share of an expert's tokens starting elsewhere
    received = (expert_device_tokens(counts, placement) * remote[..., None]).sum(axis=-2)
    sent = ((counts / n)[:, None] * ~placement).sum(axis=-2)
    one_way = np.maximum(received, sent) * shape.activation_bytes / dev.link_bytes_per_s
    return 2 * (one_way + dev.link_latency_s)


def device_step_s(
    counts: np.ndarray, placement: Placement, shape: ExpertShape, dev: DeviceCosts
) -> np.ndarray:
    """Compute plus transfer seconds per device, without migration."""
    return device_compute_s(counts, placement, shape, dev) + device_transfer_s(
        counts, placement, shape, dev
    )


def migration(
    old: Placement, new: Placement, shape: ExpertShape, dev: DeviceCosts
) -> tuple[float, int]:
    """(stall seconds, bytes moved). Devices receive in parallel; dropping is free.

    An expert with no copy left in ``old`` is read from host memory instead of the link.
    """
    arriving = new & ~old
    alive = old.any(axis=1)
    from_link = arriving[alive].sum(axis=0) * shape.weight_bytes
    from_host = arriving[~alive].sum(axis=0) * shape.weight_bytes
    seconds = from_link / dev.link_bytes_per_s + from_host / dev.host_bytes_per_s
    return float(seconds.max()), int(arriving.sum()) * shape.weight_bytes


@dataclass
class SimResult:
    """Per-step, per-layer arrays ``[steps, layers]`` for one policy."""

    compute_s: np.ndarray  # of the slowest device
    transfer_s: np.ndarray  # of the slowest device
    migration_s: np.ndarray
    imbalance: np.ndarray  # busiest device's tokens over the mean
    bytes_moved: np.ndarray
    dropped: np.ndarray
    assignments: int

    @property
    def steps_s(self) -> np.ndarray:
        """Seconds of each step, all layers."""
        return (self.compute_s + self.transfer_s + self.migration_s).sum(axis=1)

    @property
    def step_s(self) -> float:
        """Mean seconds per step, all layers."""
        return float(self.steps_s.mean())

    @property
    def dropped_fraction(self) -> float:
        return float(self.dropped.sum() / self.assignments)

    def summary(self) -> dict[str, float]:
        steps = len(self.compute_s)
        return {
            "step_s": self.step_s,
            "compute_s": float(self.compute_s.sum() / steps),
            "transfer_s": float(self.transfer_s.sum() / steps),
            "migration_s": float(self.migration_s.sum() / steps),
            "imbalance": float(self.imbalance.mean()),
            "moved_mb_per_step": float(self.bytes_moved.sum() / steps / 1e6),
            "dropped_fraction": self.dropped_fraction,
        }


def simulate(
    loads: np.ndarray,
    make_balancer: Callable[[int], Balancer],
    shape: ExpertShape,
    dev: DeviceCosts,
    num_devices: int,
    capacity_factor: float | None = None,
    lose: tuple[int, int] | None = None,
    lag: int = 0,
) -> SimResult:
    """Replay ``loads`` ``[steps, layers, experts]``; one fresh balancer per layer.

    ``capacity_factor`` caps every expert at that multiple of the mean expert load
    of the step and drops the excess. ``lose = (step, device)`` takes a device away before
    that step; experts that lived only there are reloaded from host memory.
    With ``lag``, each placement is chosen from counts that end that many steps earlier, as
    when decisions are computed in the background.
    """
    steps, layers, _ = loads.shape
    compute, transfer, stall, imbalance = (np.zeros((steps, layers)) for _ in range(4))
    moved, dropped = np.zeros((steps, layers), dtype=np.int64), np.zeros((steps, layers))
    for layer in range(layers):
        balancer = make_balancer(layer)
        previous: Placement | None = None
        devices = num_devices
        for s in range(steps):
            at = (s, layer)
            if lose and s == lose[0]:
                balancer.lose_device(lose[1], loads[:s, layer])
                previous = np.delete(previous, lose[1], axis=1)
                devices -= 1
            placement = balancer.placement(loads[: max(s - lag, 0), layer], devices)
            # The first placement is model loading, not migration.
            if previous is not None and placement is not previous:
                stall[at], moved[at] = migration(previous, placement, shape, dev)
            previous = placement
            counts = loads[at].astype(np.float64)
            if capacity_factor is not None:
                kept = np.minimum(counts, np.floor(capacity_factor * counts.mean()))
                dropped[at] = (counts - kept).sum()
                counts = kept
            c = device_compute_s(counts, placement, shape, dev)
            t = device_transfer_s(counts, placement, shape, dev)
            slowest = int(np.argmax(c + t))
            compute[at], transfer[at] = c[slowest], t[slowest]
            tokens = expert_device_tokens(counts, placement).sum(axis=0)
            imbalance[at] = tokens.max() / tokens.mean()
    return SimResult(compute, transfer, stall, imbalance, moved, dropped, int(loads.sum()))
