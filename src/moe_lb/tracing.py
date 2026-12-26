"""Record routing traces from a transformers MoE by hooking its routers.

In transformers 5 every MoE block (Granite-MoE, OLMoE, Mixtral, Qwen3-MoE) routes
through a ``*TopKRouter`` module that returns ``(logits, weights, expert ids)`` and
keeps its experts in one module with ``gate_up_proj [E, 2I, H]`` and
``down_proj [E, H, I]``. The hook stores the ids the model used.
"""

from __future__ import annotations

import re
from datetime import date

import numpy as np
import torch
import transformers
from torch import nn

from .trace import Trace, TraceMeta

TEXTS = {
    "wikitext2": ("Salesforce/wikitext", "wikitext-2-raw-v1", "train"),
    "imdb": ("stanfordnlp/imdb", None, "train"),
}


def moe_layers(model: nn.Module) -> dict[int, tuple[nn.Module, nn.Module]]:
    """Layer index to (router, experts) for every MoE block, in model order."""
    found = {}
    for name, block in model.named_modules():
        router = next(
            (m for m in block.children() if type(m).__name__.endswith("TopKRouter")), None
        )
        experts = getattr(block, "experts", None)
        if router is not None and hasattr(experts, "gate_up_proj"):
            layer = re.search(r"\blayers\.(\d+)\b", name)
            if layer:
                found[int(layer[1])] = (router, experts)
    if not found:
        raise ValueError(f"{type(model).__name__} has no MoE block this package can trace")
    return dict(sorted(found.items()))


def token_chunks(texts: str, tokenizer, sequences: int, seq_len: int) -> torch.Tensor:
    """The first ``sequences * seq_len`` tokens of a public text set, ``[sequences, seq_len]``."""
    from datasets import load_dataset

    path, config, split = TEXTS[texts]
    need = sequences * seq_len
    ids: list[int] = []
    for row in load_dataset(path, config, split=split, streaming=True):
        if row["text"].strip():
            ids += tokenizer(row["text"], add_special_tokens=False)["input_ids"]
        if len(ids) >= need:
            return torch.tensor(ids[:need]).reshape(sequences, seq_len)
    raise ValueError(f"{texts} has {len(ids)} tokens, fewer than the {need} requested")


def alternate(sets: list[torch.Tensor], block: int) -> torch.Tensor:
    """``block`` sequences from each set in turn, so the routed load shifts between them."""
    blocks = [s.split(block) for s in sets]
    return torch.cat([b for turn in zip(*blocks, strict=True) for b in turn])


def trace_model(
    model: nn.Module, tokens: torch.Tensor, model_name: str, texts: str, batch_size: int = 8
) -> Trace:
    """Run ``tokens`` ``[sequences, seq_len]`` through ``model`` and record every router."""
    layers = moe_layers(model)
    picks: dict[int, list[np.ndarray]] = {i: [] for i in layers}

    def record(layer: int):
        def hook(_module, _args, output) -> None:
            ids = output[2]
            picks[layer].append(ids.reshape(-1, ids.shape[-1]).to(torch.int16).cpu().numpy())

        return hook

    handles = [router.register_forward_hook(record(i)) for i, (router, _) in layers.items()]
    device = next(model.parameters()).device
    try:
        with torch.inference_mode():
            for batch in tokens.split(batch_size):
                # The decoder alone: vocabulary logits play no part in routing.
                model.base_model(batch.to(device), use_cache=False)
    finally:
        for h in handles:
            h.remove()

    experts = np.stack([np.concatenate(picks[i]) for i in layers], axis=1)
    num_experts, double_inter, hidden = next(iter(layers.values()))[1].gate_up_proj.shape
    sequences, seq_len = tokens.shape
    meta = TraceMeta(
        model=model_name,
        num_experts=num_experts,
        top_k=experts.shape[2],
        hidden_size=hidden,
        expert_intermediate_size=double_inter // 2,
        texts=texts,
        layer_indices=list(layers),
        created=date.today().isoformat(),
        extra={
            "sequences": sequences,
            "seq_len": seq_len,
            "dtype": str(next(model.parameters()).dtype),
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        },
    )
    seq = np.repeat(np.arange(sequences), seq_len)
    return Trace(meta, seq, np.tile(np.arange(seq_len), sequences), experts)


def record(
    model_name: str, texts: list[str], sequences: int, seq_len: int, batch_size: int, block: int
) -> Trace:
    """Load ``model_name`` on the GPU in BF16 and trace it over ``texts``.

    With several text sets, each supplies an equal share of ``sequences``, ``block`` at a
    time.
    """
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_name)
    share = sequences // len(texts)
    tokens = alternate([token_chunks(t, tokenizer, share, seq_len) for t in texts], block)
    model = transformers.AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16)
    return trace_model(model.to("cuda").eval(), tokens, model_name, "+".join(texts), batch_size)
