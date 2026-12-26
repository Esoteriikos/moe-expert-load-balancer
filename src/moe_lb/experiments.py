"""The experiments behind the files in ``results/``."""

from __future__ import annotations

import csv
import itertools
import platform
import time
from collections.abc import Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .balancers import Static
from .costs import H100, ExpertShape, device_costs
from .run import RunConfig, compare, even_loads, lost_to_skew, policies
from .sim import SimResult, simulate
from .synth import LOADS, synthetic_loads
from .trace import Trace

# Generated loads use the shape of Granite 3.1 1B-A400M, the default model to trace.
SYNTHETIC_SHAPE = ExpertShape(hidden=1024, intermediate=512)
SYNTHETIC_TOP_K = 8
SYNTHETIC_EXPERTS = 32
SYNTHETIC_LAYERS = 2


@dataclass(frozen=True)
class Recorded:
    """Loads from a recorded trace."""

    path: Path

    def load(self, tokens: int) -> Iterator[tuple[str, np.ndarray, ExpertShape]]:
        t = Trace.read(self.path)
        shape = ExpertShape(t.meta.hidden_size, t.meta.expert_intermediate_size)
        yield f"{t.meta.model} {t.meta.texts}", t.loads(tokens), shape


@dataclass(frozen=True)
class Generated:
    """Generated loads, one per seed. ``name`` is a key of :data:`LOADS`."""

    alpha: float
    name: str
    seeds: int = 3
    steps: int = 96

    def load(
        self, tokens: int, burst: tuple[int, int] | None = None
    ) -> Iterator[tuple[str, np.ndarray, ExpertShape]]:
        for seed in range(self.seeds):
            loads = synthetic_loads(
                self.steps,
                SYNTHETIC_LAYERS,
                SYNTHETIC_EXPERTS,
                tokens,
                SYNTHETIC_TOP_K,
                self.alpha,
                burst=burst,
                seed=seed,
                **LOADS[self.name],
            )
            source = f"generated alpha={self.alpha:g} {self.name} seed={seed}"
            yield source, loads, SYNTHETIC_SHAPE


Source = Recorded | Generated


def _parallel(job, args: Iterable[tuple]) -> list[dict]:
    with ProcessPoolExecutor() as pool:
        return [row for rows in pool.map(job, *zip(*args)) for row in rows]


def run_sweep(
    sources: list[Source],
    tokens_per_step: Iterable[int],
    devices: Iterable[int],
    device: Iterable[str],
    every: Iterable[int],
) -> list[dict]:
    """:func:`compare` over every combination."""
    return _parallel(
        _sweep_job, itertools.product(sources, tokens_per_step, devices, device, every)
    )


def _config(num_devices: int, every: int = 8) -> RunConfig:
    # One replica slot per device; the fixed window covers one period, at most 8 steps.
    return RunConfig(num_devices, extra_slots=num_devices, every=every, window=min(every, 8))


def _sweep_job(source: Source, tokens: int, n: int, device: str, every: int) -> list[dict]:
    out = []
    for name, loads, shape in source.load(tokens):
        rows = compare(loads, shape, device_costs(device), _config(n, every))
        setting = {
            "source": name,
            "steps": len(loads),
            "tokens_per_step": tokens,
            "devices": n,
            "device": device,
            "every": every,
            "lost_to_skew": lost_to_skew(rows),
        }
        out += [{**setting, **r} for r in rows]
    return out


def run_stress(
    sources: list[Source], tokens_per_step: Iterable[int], devices: Iterable[int], device: str
) -> list[dict]:
    """Every policy under a lost device, late decisions, bursts and wrong hardware figures."""
    return _parallel(_stress_job, itertools.product(sources, tokens_per_step, devices, [device]))


def _stress_job(source: Source, tokens: int, n: int, device: str) -> list[dict]:
    believed = device_costs(device)
    cfg = _config(n)
    out = []

    def record(scenario: str, name: str, loads: np.ndarray, shape, actual=believed, **kw):
        event = len(loads) // 2

        def row(policy: str, r: SimResult, static_s: float) -> dict:
            t = r.steps_s
            return {
                "scenario": scenario,
                "source": name,
                "steps": len(loads),
                "tokens_per_step": tokens,
                "devices": n,
                "device": device,
                "policy": policy,
                "step_s": r.step_s,
                "vs_static": r.step_s / static_s,
                "before_s": float(t[event - 8 : event].mean()),
                "stall_s": float(r.migration_s[event].sum()),
                "next_16_s": float(t[event : event + 16].mean()),
                "last_16_s": float(t[-16:].mean()),
            }

        static_s = 0.0
        for policy, make in policies(shape, believed, cfg).items():
            r = simulate(loads, lambda _, m=make: m(), shape, actual, n, **kw)
            static_s = static_s or r.step_s  # static comes first
            out.append(row(policy, r, static_s))
        r = simulate(even_loads(loads), lambda _: Static(), shape, actual, n, **kw)
        out.append(row("even", r, static_s))

    for name, loads, shape in source.load(tokens):
        record("device lost", name, loads, shape, lose=(len(loads) // 2, 0))
        record("8 steps late", name, loads, shape, lag=8)
        for label, change in (("half", 0.5), ("double", 2.0)):
            link = replace(believed, link_fraction=believed.link_fraction * change)
            record(f"link {label}", name, loads, shape, actual=link)
            compute = replace(believed, flops_fraction=believed.flops_fraction * change)
            record(f"compute {label}", name, loads, shape, actual=compute)
    if isinstance(source, Generated):
        for length in (4, 32):
            for name, loads, shape in source.load(tokens, burst=(source.steps // 2, length)):
                record(f"burst {length} steps", name, loads, shape)
    return out


def run_decision_time(
    sizes: Iterable[tuple[int, int]] = ((32, 4), (64, 8), (128, 16), (256, 32)), steps: int = 96
) -> list[dict]:
    """Wall time per placement decision for one layer, on this machine."""
    out = []
    for experts, n in sizes:
        loads = synthetic_loads(
            steps, 1, experts, 4096, SYNTHETIC_TOP_K, alpha=0.8, **LOADS["noisy-drift"]
        )[:, 0]
        # Every step, so that each call to the periodic policies repacks.
        cfg = replace(_config(n, every=1), window=8)
        for policy in ("eplb", "rebalance+replicas", "payback+forecast"):
            balancer = policies(SYNTHETIC_SHAPE, H100, cfg)[policy]()
            ms = []
            for s in range(steps):
                start = time.perf_counter()
                balancer.placement(loads[:s], n)
                ms.append((time.perf_counter() - start) * 1e3)
            out.append(
                {
                    "source": "generated alpha=0.8 noisy-drift seed=0",
                    "experts": experts,
                    "devices": n,
                    "policy": policy,
                    "decisions": steps - 1,
                    "median_ms": float(np.median(ms[1:])),
                    "p99_ms": float(np.percentile(ms[1:], 99)),
                    "machine": f"{platform.system()} {platform.machine()}",
                    "python": platform.python_version(),
                    "numpy": np.__version__,
                }
            )
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in row.items()})
