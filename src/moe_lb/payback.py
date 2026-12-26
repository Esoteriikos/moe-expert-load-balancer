"""Move an expert only when the time it saves pays for the transfer.

Starting from the current placement, the policy looks at changes that relieve the
slowest device, one copy or one swap at a time, and scores each by

    predicted step time * horizon + stall to get there from the current placement

It takes the best change while that score keeps falling, so every copy that moves has
earned its own transfer. Staying put is always a candidate and often wins.

The horizon is how many steps the saving is expected to last: as long as the load has
already held, which is the span the forecast found.
"""

from __future__ import annotations

import numpy as np

from .balancers import Placement, round_robin, slots_per_device
from .costs import DeviceCosts, ExpertShape
from .forecast import Forecast, SinceShift
from .sim import device_step_s


def relieving_changes(
    placement: Placement, counts: np.ndarray, seconds: np.ndarray, slots: int, targets: int = 8
) -> np.ndarray:
    """Placements one change away that may relieve the slowest device.

    ``seconds`` is the step time of each device. For every expert on the slowest one and
    each of the ``targets`` fastest devices without it: copy it into a free slot,
    move it into a free slot, copy it over a redundant copy, or swap it with a lighter
    expert.
    """
    copies = placement.sum(axis=1)
    load = counts / copies
    held = placement.sum(axis=0)
    changes = []

    def change(add: list[tuple[int, int]], drop: list[tuple[int, int]]) -> None:
        p = placement.copy()
        for e, d in drop:
            p[e, d] = False
        for e, d in add:
            p[e, d] = True
        changes.append(p)

    slowest = int(np.argmax(seconds))
    for d in np.argsort(seconds, kind="stable")[:targets]:
        if d == slowest:
            continue
        here = np.flatnonzero(placement[:, slowest] & ~placement[:, d])
        there = np.flatnonzero(placement[:, d] & ~placement[:, slowest])
        redundant = np.flatnonzero(placement[:, d] & (copies > 1))
        for e in here:
            if held[d] < slots:
                change([(e, d)], [])
                change([(e, d)], [(e, slowest)])
            if len(redundant):
                change([(e, d)], [(redundant[np.argmin(load[redundant])], d)])
            for f in there[load[there] < load[e]]:
                change([(e, d), (f, slowest)], [(e, slowest), (f, d)])
    return np.array(changes)


class Payback:
    """Changes the placement only where the forecast saving exceeds the transfer.

    Checked before every step; there is no rebalancing period to choose.
    """

    def __init__(
        self,
        shape: ExpertShape,
        dev: DeviceCosts,
        extra_slots: int = 0,
        forecast: Forecast | None = None,
    ) -> None:
        self.shape, self.dev, self.extra_slots = shape, dev, extra_slots
        self.forecast = forecast or SinceShift()
        self.name = f"payback(+{extra_slots})"
        self._current: Placement | None = None

    def placement(self, history: np.ndarray, num_devices: int) -> Placement:
        if self._current is None:
            self._current = round_robin(history.shape[1], num_devices)
        if len(history):
            horizon = self.forecast.span(history)
            self._current = self._improve(history[-horizon:].mean(axis=0), horizon)
        return self._current

    def _improve(self, counts: np.ndarray, horizon: int) -> Placement:
        start = best = self._current
        slots = slots_per_device(*start.shape, self.extra_slots)
        copy_s = self.shape.weight_bytes / self.dev.link_bytes_per_s
        seconds = device_step_s(counts, start, self.shape, self.dev)
        score = seconds.max() * horizon
        while True:
            options = relieving_changes(best, counts, seconds, slots)
            if not len(options):
                return best
            option_s = device_step_s(counts, options, self.shape, self.dev)
            stall = (options & ~start).sum(axis=1).max(axis=1) * copy_s
            scores = option_s.max(axis=1) * horizon + stall
            i = int(np.argmin(scores))
            if scores[i] >= score * (1 - 1e-9):
                return best
            best, seconds, score = options[i], option_s[i], scores[i]
