"""Cost model constants: expert shape, device compute, memory and link.

Peaks are NVIDIA's published figures. Achieved rates are a fraction of peak, and
those fractions are assumptions: ``moe-lb validate`` is what tests them.

Sources:

- H100 SXM: 1,979 TFLOPS BF16 with sparsity, so 989.5 dense; 3.35 TB/s memory;
  900 GB/s NVLink. https://www.nvidia.com/en-us/data-center/h100/
- A100 80GB SXM: 624 TFLOPS BF16 with sparsity, 312 dense; 2,039 GB/s memory;
  600 GB/s NVLink. https://www.nvidia.com/en-us/data-center/a100/
- NVLink totals count both directions: 25 GB/s each way per link, 18 links on H100
  and 12 on A100, so 450 and 300 GB/s each way.
  https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/
- Host memory is reached over PCIe x16: Gen5, 128 GB/s on H100; Gen4, 64 GB/s on A100.
  Totals count both directions, so 64 and 32 GB/s each way. Same pages as above.
- Quantum-2 InfiniBand: 400 Gb/s per port, 50 GB/s each way.
  https://www.nvidia.com/en-us/networking/quantum2/
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path


@dataclass(frozen=True)
class ExpertShape:
    """A gated feed-forward expert: up, gate and down projections."""

    hidden: int
    intermediate: int
    dtype_bytes: int = 2

    @property
    def flops_per_token(self) -> int:
        # Three hidden x intermediate products, two FLOPs per multiply-add.
        return 6 * self.hidden * self.intermediate

    @property
    def weight_bytes(self) -> int:
        return 3 * self.hidden * self.intermediate * self.dtype_bytes

    @property
    def activation_bytes(self) -> int:
        """Bytes one token occupies in each direction of the all-to-all."""
        return self.hidden * self.dtype_bytes


@dataclass(frozen=True)
class DeviceCosts:
    """Published peaks and the fraction of each that is achieved."""

    name: str
    peak_flops: float
    peak_memory_bytes_per_s: float
    peak_link_bytes_per_s: float  # each way
    flops_fraction: float = 0.5
    memory_fraction: float = 0.8
    link_fraction: float = 0.7
    link_latency_s: float = 20e-6  # per collective; assumed
    peak_host_bytes_per_s: float = 64e9  # host memory to device

    @property
    def link_bytes_per_s(self) -> float:
        return self.peak_link_bytes_per_s * self.link_fraction

    @property
    def host_bytes_per_s(self) -> float:
        return self.peak_host_bytes_per_s * self.link_fraction

    def per_token_s(self, shape: ExpertShape) -> float:
        return shape.flops_per_token / (self.peak_flops * self.flops_fraction)

    def per_expert_s(self, shape: ExpertShape) -> float:
        """Reading an expert's weights once per step, paid if it gets any token."""
        return shape.weight_bytes / (self.peak_memory_bytes_per_s * self.memory_fraction)


H100 = DeviceCosts("h100-nvlink", 989.5e12, 3.35e12, 450e9)
A100 = DeviceCosts("a100-nvlink", 312e12, 2.039e12, 300e9, peak_host_bytes_per_s=32e9)
PRESETS = {
    d.name: d for d in (H100, replace(H100, name="h100-ib", peak_link_bytes_per_s=50e9), A100)
}


def device_costs(name: str) -> DeviceCosts:
    """A preset by name, or a JSON file holding the :class:`DeviceCosts` fields."""
    if name in PRESETS:
        return PRESETS[name]
    if Path(name).is_file():
        return DeviceCosts(**json.loads(Path(name).read_text()))
    raise ValueError(f"unknown device {name!r}; use one of {sorted(PRESETS)} or a JSON file")
