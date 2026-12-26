"""Routing trace format and the load tensor derived from it.

A trace is a parquet file with one row per token: its sequence, its position and
the experts it was routed to in every MoE layer (``layers * top_k`` ids, layer
major). Schema metadata records the model, expert shape and text source, so a
trace can be replayed without the model.

The simulator consumes the load tensor ``[steps, layers, experts]``: how many
tokens each expert receives in each step.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

META_KEY = b"moe_lb"


@dataclass
class TraceMeta:
    model: str
    num_experts: int
    top_k: int
    hidden_size: int
    expert_intermediate_size: int
    texts: str
    layer_indices: list[int]  # position of each traced MoE layer in the model
    created: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def num_layers(self) -> int:
        return len(self.layer_indices)


@dataclass
class Trace:
    meta: TraceMeta
    seq: np.ndarray  # [tokens]
    pos: np.ndarray  # [tokens]
    experts: np.ndarray  # int16 [tokens, layers, top_k]

    def __post_init__(self) -> None:
        want = (len(self.seq), self.meta.num_layers, self.meta.top_k)
        if self.experts.shape != want:
            raise ValueError(f"experts has shape {self.experts.shape}, expected {want}")
        if self.experts.size and not (
            self.experts.min() >= 0 and self.experts.max() < self.meta.num_experts
        ):
            raise ValueError("expert id outside [0, num_experts)")

    def __len__(self) -> int:
        return len(self.seq)

    def write(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        flat = pa.array(self.experts.astype(np.int16).reshape(-1))
        width = self.meta.num_layers * self.meta.top_k
        table = pa.table(
            {
                "seq": pa.array(self.seq.astype(np.int32)),
                "pos": pa.array(self.pos.astype(np.int32)),
                "experts": pa.FixedSizeListArray.from_arrays(flat, width),
            }
        ).replace_schema_metadata({META_KEY: json.dumps(asdict(self.meta)).encode()})
        pq.write_table(table, path, compression="zstd")

    @classmethod
    def read(cls, path: str | Path) -> Trace:
        table = pq.read_table(path)
        raw = (table.schema.metadata or {}).get(META_KEY)
        if raw is None:
            raise ValueError(f"{path} has no moe_lb metadata; not a routing trace")
        meta = TraceMeta(**json.loads(raw))
        flat = table.column("experts").combine_chunks().flatten().to_numpy()
        return cls(
            meta=meta,
            seq=table.column("seq").to_numpy(),
            pos=table.column("pos").to_numpy(),
            experts=flat.reshape(-1, meta.num_layers, meta.top_k),
        )

    def loads(self, tokens_per_step: int, order: str = "sequential", seed: int = 0) -> np.ndarray:
        """Token counts per (step, layer, expert).

        ``sequential`` batches consecutive tokens, as in prefill. ``shuffled`` draws
        each step from all sequences, as in a decode batch over many requests.
        A final partial step is dropped so every step has the same token count.
        """
        steps = len(self) // tokens_per_step
        if steps == 0:
            raise ValueError(f"trace has {len(self)} tokens, fewer than one step")
        experts = self.experts
        if order == "shuffled":
            experts = experts[np.random.default_rng(seed).permutation(len(self))]
        elif order != "sequential":
            raise ValueError(f"unknown order {order!r}")
        layers, num_experts = self.meta.num_layers, self.meta.num_experts
        picks = experts[: steps * tokens_per_step].reshape(steps, tokens_per_step, layers, -1)
        cell = (
            np.arange(steps)[:, None, None, None] * layers + np.arange(layers)[None, None, :, None]
        ) * num_experts + picks
        counts = np.bincount(cell.reshape(-1), minlength=steps * layers * num_experts)
        return counts.reshape(steps, layers, num_experts)
