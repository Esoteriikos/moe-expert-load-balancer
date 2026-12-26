# moe-expert-load-balancer

Replays routing traces from mixture-of-experts models to answer: when some experts get more tokens than others, how much throughput is lost, and how much do expert replication and rebalancing win back after paying to move the weights?

## Quickstart

Compare the placement policies on generated loads (Python 3.12+, [uv](https://docs.astral.sh/uv/)):

```bash
git clone https://github.com/Esoteriikos/moe-expert-load-balancer
cd moe-expert-load-balancer
uv run moe-lb run --alpha 1
```

`--alpha` sets the skew: 0 is even routing, 1 is strong. The command prints the share of throughput that static placement loses to skew. Below that is a table with one row per policy: step time, the share of the loss it recovers, and what it spent on compute, transfer and moving weights.

On a CUDA machine, record a trace from a real model and replay that instead:

```bash
uv sync --group gpu
uv run --no-sync moe-lb trace
uv run --no-sync moe-lb run --trace data/traces/granite-3.1-1b-a400m-base_wikitext2.parquet
```

`moe-lb trace` runs [Granite 3.1 1B-A400M](https://huggingface.co/ibm-granite/granite-3.1-1b-a400m-base) (24 layers, 32 experts, 8 per token) over 262,144 tokens of WikiText-2. Choose another model with `--model`; Granite-MoE, OLMoE, Mixtral and Qwen3-MoE are supported.

## Results

The commands behind every row, in order, are in [`docs/gpu-runbook.md`](docs/gpu-runbook.md).

### Predicted against measured step time

`moe-lb validate` times the real expert weights of the most skewed layer under three placements and compares them with the prediction.

| Mode | Ratio error | Step time error | Hardware | Commit |
|---|---|---|---|---|
| Compute, one GPU | | | | |
| Compute and NCCL all-to-all, four GPUs | | | | |

### Throughput under skew

Step time relative to static placement on 4 H100s over NVLink, 4,096 tokens per step.

| Trace | Lost to skew | Replicate | Rebalance | Rebalance with replicas | Trace hardware | Commit |
|---|---|---|---|---|---|---|
| Granite 1B-A400M, WikiText-2 | | | | | | |
| Granite 1B-A400M, IMDB | | | | | | |
| OLMoE 1B-7B, WikiText-2 | | | | | | |
| OLMoE 1B-7B, IMDB | | | | | | |

## Design

The hard problem is deciding which experts to copy or move from the routing seen so far, when every move stalls the step it happens in.

- **Every move is paid for.** Each policy is charged for the weights it moves, so its score is what is left after the bill.
- **Real routing.** Traces store the expert ids the model used, read from its own router modules, for Granite-MoE, OLMoE, Mixtral and Qwen3-MoE.
- **Published hardware figures.** Every peak in the cost model has a source in [`costs.py`](src/moe_lb/costs.py), and `moe-lb validate` measures predictions against the GPU, including the NCCL all-to-all.
- **Near-optimal packing without a solver.** Greedy packing is checked against a lower bound that includes the slots per device.
- **Fewer moves for the same balance.** Devices are interchangeable, so a new placement is matched to the old one before any move is charged.

[`docs/writeup.md`](docs/writeup.md) has the full cost model, the alternatives tried, and the trade-offs.

## Licence

MIT. See [LICENSE](LICENSE).
