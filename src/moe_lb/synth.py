"""Generated load tensors with known skew, for tests and for sweeps over skew.

Every token picks ``top_k`` distinct experts, as a router does, so no expert can
receive more than one assignment per token. Experts are drawn in proportion to a
popularity ``rank ** -alpha``: ``alpha = 0`` is even routing, ``alpha = 1`` is strong
skew.
"""

from __future__ import annotations

import numpy as np

# Named loads: arguments for synthetic_loads.
LOADS: dict[str, dict] = {
    "steady": {},
    "noisy": {"noise": 0.3},
    "drift": {"drift_every": 32},
    "noisy-drift": {"drift_every": 32, "noise": 0.3},
}


def popularity(num_experts: int, alpha: float) -> np.ndarray:
    p = np.arange(1, num_experts + 1, dtype=np.float64) ** -alpha
    return p / p.sum()


def synthetic_loads(
    steps: int,
    layers: int,
    num_experts: int,
    tokens_per_step: int,
    top_k: int,
    alpha: float,
    drift_every: int = 0,
    noise: float = 0.0,
    burst: tuple[int, int] | None = None,
    seed: int = 0,
) -> np.ndarray:
    """Counts ``[steps, layers, experts]``.

    ``drift_every`` reassigns which experts are popular every so many steps.
    ``noise`` multiplies popularity by a fresh log-normal factor with this sigma each
    step, as when a batch holds a few long documents. ``burst = (first, length)`` sends
    every token of those steps to one otherwise unpopular expert.
    """
    rng = np.random.default_rng(seed)
    base = popularity(num_experts, alpha)
    loads = np.zeros((steps, layers, num_experts), dtype=np.int64)
    for layer in range(layers):
        p = rng.permutation(base)
        for s in range(steps):
            if drift_every and s and s % drift_every == 0:
                p = rng.permutation(base)
            now = p * rng.lognormal(0.0, noise, num_experts) if noise else p.copy()
            if burst and burst[0] <= s < sum(burst):
                now[np.argmin(p)] = np.inf
            # The first top_k arrivals of independent exponential clocks with rates
            # `now` are a draw without replacement in proportion to `now`.
            clocks = rng.standard_exponential((tokens_per_step, num_experts), dtype=np.float32)
            picks = np.argpartition(clocks / now.astype(np.float32), top_k - 1, axis=1)[:, :top_k]
            loads[s, layer] = np.bincount(picks.reshape(-1), minlength=num_experts)
    return loads
