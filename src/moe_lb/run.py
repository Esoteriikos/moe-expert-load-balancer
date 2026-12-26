"""Run every balancer over one load tensor and say what skew cost and what came back."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import balancers as B
from .costs import DeviceCosts, ExpertShape
from .forecast import LastWindow, SinceShift
from .payback import Payback
from .sim import simulate

# Row order of compare(). Unlike the balancer names these do not carry settings.
POLICIES = (
    "static",
    "replicate",
    "eplb",
    "rebalance",
    "rebalance+replicas",
    "rebalance+forecast",
    "payback",
    "payback+forecast",
    "oracle",
    "drop",
    "even",
)


@dataclass(frozen=True)
class RunConfig:
    num_devices: int = 4
    extra_slots: int = 4
    every: int = 8
    window: int = 8
    capacity_factor: float = 1.25


def compare(
    loads: np.ndarray, shape: ExpertShape, dev: DeviceCosts, cfg: RunConfig
) -> list[dict[str, float | str]]:
    """One summary per balancer, ``static`` first and ``even`` last.

    The balancers with ``+forecast`` average the load since it last shifted; the others
    average a fixed window. ``even`` replays the same token counts spread equally over the
    experts, which is static placement without skew. Every row carries ``vs_static`` (step
    time ratio) and ``recovered``, the share of the static-to-even gap that was closed.
    """

    def run(make, load=loads, **kw):
        return simulate(load, make, shape, dev, cfg.num_devices, **kw).summary()

    x = cfg.extra_slots
    rows = [
        run(lambda _: B.Static()),
        run(lambda _: B.Replicate(x, warmup=cfg.window)),
        run(lambda _: B.Eplb(x, cfg.every, cfg.window)),
        run(lambda _: B.Rebalance(0, cfg.every, LastWindow(cfg.window))),
        run(lambda _: B.Rebalance(x, cfg.every, LastWindow(cfg.window))),
        run(
            lambda _: B.Rebalance(x, cfg.every, SinceShift()),
            name=f"rebalance(+{x},every={cfg.every},forecast)",
        ),
        run(
            lambda _: Payback(shape, dev, x, LastWindow(cfg.window)),
            name=f"payback(+{x})",
        ),
        run(
            lambda _: Payback(shape, dev, x, SinceShift()),
            name=f"payback(+{x},forecast)",
        ),
        run(lambda layer: B.Oracle(loads[:, layer], x)),
        run(
            lambda _: B.Static(),
            capacity_factor=cfg.capacity_factor,
            name=f"drop(cf={cfg.capacity_factor:g})",
        ),
        run(
            lambda _: B.Static(),
            np.broadcast_to(loads.mean(axis=2, keepdims=True), loads.shape),
            name="even",
        ),
    ]
    static, even = rows[0]["step_s"], rows[-1]["step_s"]
    gap = static - even
    for policy, r in zip(POLICIES, rows, strict=True):
        r["policy"] = policy
        r["vs_static"] = r["step_s"] / static
        # Below a 0.1% gap there is no skew worth recovering and the ratio is noise.
        r["recovered"] = (static - r["step_s"]) / gap if gap > 1e-3 * static else float("nan")
    return rows


def lost_to_skew(rows: list[dict[str, float | str]]) -> float:
    """Fraction of throughput static placement loses against even routing."""
    return 1 - rows[-1]["step_s"] / rows[0]["step_s"]


def format_table(rows: list[dict[str, float | str]]) -> str:
    head = ["balancer", "us/step", "vs static", "recovered", "compute", "transfer", "migration"]
    head += ["imbalance", "MB moved/step", "dropped"]
    cells = [head]
    for r in rows:
        cells.append(
            [
                str(r["balancer"]),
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
