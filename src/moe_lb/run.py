"""Run every balancer over one load tensor and say what skew cost and what came back."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from . import balancers as B
from .balancers import Balancer
from .costs import DeviceCosts, ExpertShape
from .forecast import LastWindow, SinceShift
from .payback import Payback
from .sim import simulate


@dataclass(frozen=True)
class RunConfig:
    num_devices: int = 4
    extra_slots: int = 4
    every: int = 8
    window: int = 8
    capacity_factor: float = 1.25


def policies(
    shape: ExpertShape, dev: DeviceCosts, cfg: RunConfig
) -> dict[str, Callable[[], Balancer]]:
    """Every policy that keeps all tokens and sees only the past, by name.

    ``dev`` is what the payback policies believe the hardware costs. Policies with
    ``+forecast`` average the load since it last shifted, the others a fixed window.
    """
    x, window = cfg.extra_slots, LastWindow(cfg.window)
    return {
        "static": B.Static,
        "replicate": lambda: B.Replicate(x, warmup=cfg.window),
        "eplb": lambda: B.Eplb(x, cfg.every, cfg.window),
        "rebalance": lambda: B.Rebalance(0, cfg.every, window),
        "rebalance+replicas": lambda: B.Rebalance(x, cfg.every, window),
        "rebalance+forecast": lambda: B.Rebalance(x, cfg.every, SinceShift()),
        "payback": lambda: Payback(shape, dev, x, window),
        "payback+forecast": lambda: Payback(shape, dev, x, SinceShift()),
    }


def even_loads(loads: np.ndarray) -> np.ndarray:
    """The same token counts spread equally over the experts."""
    return np.broadcast_to(loads.mean(axis=2, keepdims=True), loads.shape)


def compare(
    loads: np.ndarray, shape: ExpertShape, dev: DeviceCosts, cfg: RunConfig
) -> list[dict[str, float | str]]:
    """One row per policy, ``static`` first, then three references: ``oracle``, ``drop``
    and ``even`` last.

    ``even`` is static placement on even routing, so without skew. Every row carries
    ``vs_static`` (step time ratio) and ``recovered``, the share of the static-to-even gap
    that was closed.
    """

    def run(make, load=loads, **kw):
        return simulate(load, make, shape, dev, cfg.num_devices, **kw).summary()

    rows = {name: run(lambda _, m=make: m()) for name, make in policies(shape, dev, cfg).items()}
    rows["oracle"] = run(lambda layer: B.Oracle(loads[:, layer], cfg.extra_slots))
    rows["drop"] = run(lambda _: B.Static(), capacity_factor=cfg.capacity_factor)
    rows["even"] = run(lambda _: B.Static(), even_loads(loads))
    static, even = rows["static"]["step_s"], rows["even"]["step_s"]
    gap = static - even
    for r in rows.values():
        r["vs_static"] = r["step_s"] / static
        # Below a 0.1% gap there is no skew worth recovering and the ratio is noise.
        r["recovered"] = (static - r["step_s"]) / gap if gap > 1e-3 * static else float("nan")
    return [{"policy": name, **r} for name, r in rows.items()]


def lost_to_skew(rows: list[dict[str, float | str]]) -> float:
    """Fraction of throughput static placement loses against even routing."""
    return 1 - rows[-1]["step_s"] / rows[0]["step_s"]


def format_table(rows: list[dict[str, float | str]]) -> str:
    head = ["policy", "us/step", "vs static", "recovered", "compute", "transfer", "migration"]
    head += ["imbalance", "MB moved/step", "dropped"]
    cells = [head]
    for r in rows:
        cells.append(
            [
                str(r["policy"]),
                f"{r['step_s'] * 1e6:.1f}",
                f"{r['vs_static']:.3f}",
                "-" if np.isnan(r["recovered"]) else f"{r['recovered']:.0%}",
                *(f"{r[k] * 1e6:.1f}" for k in ("compute_s", "transfer_s", "migration_s")),
                f"{r['imbalance']:.2f}",
                f"{r['moved_mb_per_step']:.1f}",
                f"{r['dropped_fraction']:.1%}",
            ]
        )
    width = [max(len(row[i]) for row in cells) for i in range(len(head))]
    return "\n".join(
        "  ".join(c.ljust(w) if i == 0 else c.rjust(w) for i, (c, w) in enumerate(zip(row, width)))
        for row in cells
    )
