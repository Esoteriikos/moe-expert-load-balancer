"""Check predicted step times against the real expert weights running on CUDA.

Takes the layer of a trace whose routing is most skewed, loads that layer's experts,
and times it under three placements over recorded token counts. Two modes:

- one process: each device's share runs in turn on one GPU, and the slowest share is
  compared with predicted compute. No transfer is involved.
- ``torchrun`` with one GPU per device: every rank holds its own experts and the
  tokens really cross the link through ``all_to_all_single``, there and back. The
  slowest rank is compared with predicted compute plus transfer.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from .balancers import Placement, add_replicas, pack, round_robin
from .costs import DeviceCosts, ExpertShape
from .sim import device_compute_s, device_transfer_s
from .trace import Trace


def split_evenly(total: int, parts: int, first: int = 0) -> np.ndarray:
    """``total`` as ``parts`` integers that differ by at most one, extras from ``first``."""
    out = np.full(parts, total // parts)
    out[(first + np.arange(total % parts)) % parts] += 1
    return out


def exchange_plan(counts: np.ndarray, placement: Placement) -> np.ndarray:
    """Whole tokens ``[source, destination, expert]`` under the simulator's token flow.

    Tokens start evenly spread over devices, stay if their device holds the expert, and
    otherwise split evenly over its copies.
    """
    num_experts, n = placement.shape
    plan = np.zeros((n, n, num_experts), dtype=np.int64)
    for e in range(num_experts):
        holders = np.flatnonzero(placement[e])
        for src, tokens in enumerate(split_evenly(int(counts[e]), n, first=e)):
            if placement[e, src]:
                plan[src, src, e] = tokens
            else:
                plan[src, holders, e] = split_evenly(tokens, len(holders), first=src)
    return plan


def expert_forward(x: torch.Tensor, gate_up: torch.Tensor, down: torch.Tensor) -> torch.Tensor:
    gate, up = F.linear(x, gate_up).chunk(2, dim=-1)
    return F.linear(F.silu(gate) * up, down)


def run_experts(
    x: torch.Tensor, tokens: list[int], gate_up: torch.Tensor, down: torch.Tensor
) -> torch.Tensor:
    """``x`` holds ``tokens[e]`` rows for each expert ``e``, in expert order."""
    parts = x.split(tokens)
    return torch.cat(
        [expert_forward(p, gate_up[e], down[e]) for e, p in enumerate(parts) if len(p)] or [x]
    )


class Exchange:
    """One rank's step: dispatch, experts, combine.

    Sizes and the regrouping index are worked out once, outside the timed call.
    """

    def __init__(self, plan: np.ndarray, rank: int, gate_up: torch.Tensor, down: torch.Tensor):
        self.gate_up, self.down = gate_up, down
        self.send = plan[rank].sum(axis=1).tolist()
        self.recv = plan[:, rank].sum(axis=1).tolist()
        self.tokens = plan[:, rank].sum(axis=0).tolist()
        # Arrivals are ordered by (source, expert); experts want them grouped by expert.
        experts = np.arange(plan.shape[2])
        expert_of = np.concatenate([np.repeat(experts, row) for row in plan[:, rank]])
        self.order = torch.from_numpy(np.argsort(expert_of, kind="stable")).to(down.device)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """``x`` holds this rank's tokens by (destination, expert); so does the result."""
        arrived = x.new_empty(sum(self.recv), x.shape[1])
        dist.all_to_all_single(arrived, x, self.recv, self.send)
        y = run_experts(arrived[self.order], self.tokens, self.gate_up, self.down)
        back = torch.empty_like(y)
        back[self.order] = y
        out = torch.empty_like(x)
        dist.all_to_all_single(out, back, self.send, self.recv)
        return out


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def median_s(work: Callable[[], object], device: torch.device, repeats: int) -> float:
    """Median wall time of ``work`` after three warm-up runs."""
    times = []
    for i in range(repeats + 3):
        if dist.is_initialized():
            dist.barrier()
        _sync(device)
        start = time.perf_counter()
        work()
        _sync(device)
        if i >= 3:
            times.append(time.perf_counter() - start)
    return float(np.median(times))


def measure(
    counts: np.ndarray,
    placement: Placement,
    gate_up: torch.Tensor,
    down: torch.Tensor,
    repeats: int,
) -> float:
    """Seconds of the slowest device for one step of one layer."""
    plan = exchange_plan(counts, placement)
    device, dtype, hidden = down.device, down.dtype, down.shape[1]
    with torch.inference_mode():
        if dist.is_initialized():
            rank = dist.get_rank()
            x = torch.randn(int(plan[rank].sum()), hidden, device=device, dtype=dtype)
            step = Exchange(plan, rank, gate_up, down)
            mine = median_s(lambda: step(x), device, repeats)
            slowest = torch.tensor([mine], device=device)
            dist.all_reduce(slowest, dist.ReduceOp.MAX)
            return float(slowest)
        shares = []
        for tokens in plan.sum(axis=0).tolist():
            x = torch.randn(sum(tokens), hidden, device=device, dtype=dtype)
            shares.append(
                median_s(lambda x=x, t=tokens: run_experts(x, t, gate_up, down), device, repeats)
            )
        return max(shares)


def validate(
    trace: Trace,
    layer: int,
    gate_up: torch.Tensor,
    down: torch.Tensor,
    dev: DeviceCosts,
    num_devices: int,
    tokens_per_step: int,
    steps: int,
    repeats: int,
) -> dict:
    """Measure and predict ``steps`` evenly chosen steps of trace layer ``layer``."""
    loads = trace.loads(tokens_per_step)[:, layer]
    shape = ExpertShape(down.shape[1], down.shape[2], down.element_size())
    with_transfer = dist.is_initialized()
    cases: list[dict] = []
    base: dict = {}
    for s in np.unique(np.linspace(0, len(loads) - 1, steps).astype(int)):
        counts = loads[s]
        static = round_robin(len(counts), num_devices)
        placements = {
            "static": static,
            "packed": pack(counts, num_devices),
            "replicated": add_replicas(counts, static, num_devices),
        }
        for name, p in placements.items():
            predicted = device_compute_s(counts, p, shape, dev)
            if with_transfer:
                predicted = predicted + device_transfer_s(counts, p, shape, dev)
            case = {
                "step": int(s),
                "placement": name,
                "measured_s": measure(counts, p, gate_up, down, repeats),
                "predicted_s": float(predicted.max()),
            }
            if p is static:
                base = case
            for kind in ("measured", "predicted"):
                case[f"{kind}_ratio"] = case[f"{kind}_s"] / base[f"{kind}_s"]
            cases.append(case)

    def error(kind: str, rows: list[dict]) -> dict[str, float]:
        e = [abs(r[f"predicted_{kind}"] / r[f"measured_{kind}"] - 1) for r in rows]
        return {"mean": float(np.mean(e)), "max": float(np.max(e))}

    return {
        "includes_transfer": with_transfer,
        "model": trace.meta.model,
        "texts": trace.meta.texts,
        "model_layer": trace.meta.layer_indices[layer],
        "num_devices": num_devices,
        "tokens_per_step": tokens_per_step,
        "repeats": repeats,
        "ratio_error": error("ratio", [c for c in cases if c["placement"] != "static"]),
        "absolute_error": error("s", cases),
        "cases": cases,
    }


def most_skewed_layer(trace: Trace, tokens_per_step: int) -> int:
    loads = trace.loads(tokens_per_step)
    return int((loads.max(axis=2) / loads.mean(axis=2)).mean(axis=0).argmax())


def validate_on_cuda(
    trace: Trace, dev: DeviceCosts, num_devices: int, tokens_per_step: int, steps: int, repeats: int
) -> dict | None:
    """Entry point for the CLI. Returns the report on rank 0 and None elsewhere."""
    from transformers import AutoModelForCausalLM

    from .tracing import moe_layers

    ranks = int(os.environ.get("WORLD_SIZE", 1))
    if ranks > 1 and ranks != num_devices:
        raise ValueError(f"--devices is {num_devices} but torchrun started {ranks} processes")
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    if ranks > 1:
        dist.init_process_group("nccl", device_id=device)
    try:
        layer = most_skewed_layer(trace, tokens_per_step)
        model = AutoModelForCausalLM.from_pretrained(trace.meta.model, dtype=torch.bfloat16)
        experts = moe_layers(model)[trace.meta.layer_indices[layer]][1]
        gate_up, down = experts.gate_up_proj.data.to(device), experts.down_proj.data.to(device)
        del model
        report = validate(
            trace, layer, gate_up, down, dev, num_devices, tokens_per_step, steps, repeats
        )
        if ranks > 1 and dist.get_rank() != 0:
            return None
        return {
            "gpu": torch.cuda.get_device_name(device),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            **report,
        }
    finally:
        if ranks > 1:
            dist.destroy_process_group()
