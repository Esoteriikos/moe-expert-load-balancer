"""Generated load tensors with known skew, for tests and for sweeps over skew.

Expert popularity follows ``p(rank) ~ rank ** -alpha``: ``alpha = 0`` is even
routing, ``alpha = 1`` is strong skew. ``drift_every`` reassigns which experts are
popular every so many steps, so a placement chosen once goes stale.

Assignments are drawn independently, so one token can land on the same expert
twice. That affects only the generated loads, never recorded traces.
"""

from __future__ import annotations

import numpy as np


def zipf_probs(num_experts: int, alpha: float) -> np.ndarray:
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
    seed: int = 0,
) -> np.ndarray:
    """Counts ``[steps, layers, experts]`` summing to ``tokens_per_step * top_k``."""
    rng = np.random.default_rng(seed)
    base = zipf_probs(num_experts, alpha)
    loads = np.zeros((steps, layers, num_experts), dtype=np.int64)
    for layer in range(layers):
        p = rng.permutation(base)
        for s in range(steps):
            if drift_every and s and s % drift_every == 0:
                p = rng.permutation(base)
            loads[s, layer] = rng.multinomial(tokens_per_step * top_k, p)
    return loads
