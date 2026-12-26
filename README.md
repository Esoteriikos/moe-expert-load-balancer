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

### Predicted against measured step time

`moe-lb validate` times the real expert weights of the most skewed layer under three placements and compares them with the prediction. Error is the mean over cases.

| Mode | Ratio error | Step time error | Hardware | Commit |
|---|---|---|---|---|
| Compute, one GPU | | | | |
| Compute and NCCL all-to-all, four GPUs | | | | |

```bash
# Compute, one GPU
uv run --no-sync moe-lb validate --trace data/traces/granite-3.1-1b-a400m-base_wikitext2.parquet \
  --device h100-nvlink --out results/validation_1gpu.json

# Compute and NCCL all-to-all, four GPUs
uv run --no-sync torchrun --nproc-per-node 4 --no-python moe-lb validate \
  --trace data/traces/granite-3.1-1b-a400m-base_wikitext2.parquet \
  --device h100-nvlink --devices 4 --out results/validation_4gpu.json
```

Set `--device` to the GPU in use: a preset, or a JSON file with its published peaks (the fields of `DeviceCosts` in [`costs.py`](src/moe_lb/costs.py)).

### Throughput under skew

Step time relative to static placement on 4 H100s over NVLink, 4,096 tokens per step, rebalancing every 8 steps. Lower is better. Static placement is the baseline.

| Trace | Lost to skew | Replicate | Rebalance | Rebalance with replicas | Drop (tokens lost) | Trace hardware | Commit |
|---|---|---|---|---|---|---|---|
| Granite 1B-A400M, WikiText-2 | | | | | | | |
| Granite 1B-A400M, IMDB | | | | | | | |
| OLMoE 1B-7B, WikiText-2 | | | | | | | |
| OLMoE 1B-7B, IMDB | | | | | | | |

```bash
# One trace per row
uv run --no-sync moe-lb trace --texts wikitext2
uv run --no-sync moe-lb trace --texts imdb
uv run --no-sync moe-lb trace --texts wikitext2 --model allenai/OLMoE-1B-7B-0924
uv run --no-sync moe-lb trace --texts imdb --model allenai/OLMoE-1B-7B-0924

# Every row, plus other batch sizes, device counts, links and rebalance periods
uv run --no-sync moe-lb sweep --out results/sweep.csv \
  --trace data/traces/granite-3.1-1b-a400m-base_wikitext2.parquet \
  --trace data/traces/granite-3.1-1b-a400m-base_imdb.parquet \
  --trace data/traces/OLMoE-1B-7B-0924_wikitext2.parquet \
  --trace data/traces/OLMoE-1B-7B-0924_imdb.parquet
```

The sweep also prints how often each policy is slower than static. The table uses the rows with `devices=4`, `device=h100-nvlink`, `tokens_per_step=4096`, `every=8`; columns match the `policy` values, and the dropped share is `dropped_fraction`.

## Design

The hard problem is deciding which experts to copy or move from the routing seen so far, when every move stalls the step it happens in. Moving often tracks the load but can cost more than the imbalance. Moving rarely leaves the placement stale.

**Cost model.** A device's time in a step is the weights it reads, plus its tokens' compute, plus its share of the all-to-all in both directions. The step lasts as long as the slowest device, and weight moves are added on top. Hardware peaks are NVIDIA's published figures, with sources in [`costs.py`](src/moe_lb/costs.py). The fraction of each peak that is achieved is an assumption, which `moe-lb validate` checks.

**Policies.**

- **Static** deals experts round-robin, one copy each, and never moves them.
- **Replicate** watches a few steps, gives spare slots to the hottest experts, then freezes.
- **Rebalance** repacks every few steps from recent load, largest expert first onto the least loaded device.
- **Oracle** repacks each step knowing that step's load. It shows what perfect prediction would leave behind.
- **Drop** keeps static placement and discards tokens over a capacity limit, as in Switch Transformer. It is fast because it does less work, so it is always shown with the share of tokens lost.

**Choices rejected.**

- *Linear programming for placement.* Greedy packing stays within 8% of a lower bound in all but one tested case, where the bound itself is loose. The number of slots per device limits balance more than the packing rule does.
- *Recomputing top-k from router logits when tracing.* The hook stores the expert ids the model used, so ties and model-specific routing are exact.
- *Moving experts without matching devices first.* Devices are interchangeable, so a new placement is renamed to overlap the old one before any move is charged.

## Limits

- Each layer is balanced separately, with the same number of spare slots.
- Weight moves stall the whole step. Overlapping them with compute would make rebalancing cheaper than shown here.
- Rebalancing moves on a fixed period, even when the move will not pay for itself.
- Tokens split evenly over an expert's copies, and start evenly spread over devices.
- The model leaves out the fixed cost of launching GPU kernels, which matters when each expert gets few tokens.
- All devices share one link speed. Mixed networks, such as NVLink inside a node and InfiniBand between nodes, are out of scope.
- With one GPU, validation covers compute only.
- Generated loads draw assignments independently, so a token can pick the same expert twice.
