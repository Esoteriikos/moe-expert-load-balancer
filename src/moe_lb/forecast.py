"""Load forecasts: which past steps say something about the next ones.

A forecast is the mean count per expert over the most recent ``span`` steps. A short
span follows shifts quickly but is noisy; a long one is steady but stale after a shift.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np


class Forecast(Protocol):
    def span(self, history: np.ndarray) -> int:
        """How many of the latest rows of ``history`` ``[steps, experts]`` to average."""
        ...


class LastWindow:
    """A fixed number of steps."""

    def __init__(self, window: int = 8) -> None:
        self.window = window

    def span(self, history: np.ndarray) -> int:
        return min(self.window, len(history))


class SinceShift:
    """Everything since the load last shifted, up to ``longest`` steps.

    Starts from the latest ``shortest`` steps and doubles the span while the older half
    looks like the newer one: a two-sample z-score per expert, squared and averaged over
    experts, is about 1 without a shift and grows with one.
    """

    def __init__(self, shortest: int = 2, longest: int = 64, threshold: float = 3.0) -> None:
        self.shortest, self.longest, self.threshold = shortest, longest, threshold

    def span(self, history: np.ndarray) -> int:
        recent = history[-self.longest :].astype(np.float64)
        n = min(self.shortest, len(recent))
        if len(recent) <= n:
            return n
        jitter = step_jitter(recent)
        while n < len(recent):
            new, old = recent[-n:], recent[-2 * n : -n]
            a, b = new.mean(axis=0), old.mean(axis=0)
            level = (a + b) / 2
            variance = (level + jitter * level**2) * (1 / len(new) + 1 / len(old))
            if ((a - b) ** 2 / np.maximum(variance, 1e-12)).mean() > self.threshold:
                break
            n += len(old)
        return n


def step_jitter(history: np.ndarray) -> float:
    """Relative variance between steps beyond counting noise, one value for all experts.

    Taken from the differences of consecutive steps. A shift spoils only the one
    difference that spans it, which the median ignores.
    """
    new, old = history[1:], history[:-1]
    level = (new + old) / 2
    excess = ((new - old) ** 2 / 2 - level).sum(axis=1) / np.maximum((level**2).sum(axis=1), 1)
    return max(float(np.median(excess)), 0.0)
