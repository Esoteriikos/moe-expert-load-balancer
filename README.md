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

Other commands:

- `moe-lb sweep` compares every policy across skew, batch size, device count, link and trace.
- `moe-lb stress` loses a device mid-run, sends a burst onto one expert, delays decisions, and gives the policies wrong hardware figures.
- `moe-lb validate` times the real expert weights on CUDA, with the NCCL all-to-all when started by `torchrun`.

[`docs/gpu-runbook.md`](docs/gpu-runbook.md) lists the GPU commands in order, with the file each one writes.

## Results

Replaying generated loads through the cost model, the `payback+forecast` policy cuts step time by 14% on average against static placement, and is faster than static in all 576 settings of the sweep. It is faster than [EPLB](https://github.com/deepseek-ai/EPLB), DeepSeek's published balancer, in 571 of them. It wins back 70% of the time that skew costs, after paying for every weight it moves.

Step time divided by that of static placement, lower is better:

| Load | EPLB | This project | No skew |
|---|---:|---:|---:|
| Steady | 0.917 | **0.847** | 0.823 |
| Noisy | 0.939 | **0.872** | 0.799 |
| Drifting | 0.983 | **0.845** | 0.802 |
| Noisy and drifting | 0.989 | **0.882** | 0.790 |

It also holds up when things go wrong, at skew 0.8:

| Event | EPLB | This project |
|---|---:|---:|
| A device is lost mid-run | 0.946 | **0.891** |
| Every token hits one expert for 32 steps | 0.943 | **0.876** |
| Decisions arrive 8 steps late | 0.954 | **0.907** |
| The real link is half as fast as planned | 0.936 | **0.862** |

The cost model uses published H100 figures. The loads have 32 experts, 8 per token, 4 and 8 devices, 1,024 and 4,096 tokens per step. EPLB repacks every 8 or 32 steps in the first table and every 8 in the second. Computed at commit `5a2e7fc` with:

```bash
uv run moe-lb sweep --alpha 0.4 --alpha 0.8 --alpha 1.2 --out results/sweep_generated.csv
uv run moe-lb stress --alpha 0.8 --out results/stress_generated.csv
```

Every row is in [`results/`](results), and [`docs/writeup.md`](docs/writeup.md) has the full tables.

## Design

The hard problem is deciding which experts to copy or move from the routing seen so far, when every move stalls the step it happens in.

- **A move has to earn its transfer.** The policy changes one expert at a time, and only while the time saved exceeds the stall. Staying put is the default, and there is no rebalancing period to choose.
- **The forecast follows the load.** It averages everything since the load last shifted, so it is steady when traffic is steady and quick when traffic changes. That same span says how long a saving is likely to last.
- **A lost device costs only its orphans.** Experts with a surviving copy stay where they are. The rest are reloaded from host memory onto the least loaded devices.
- **Real routing.** Traces store the expert ids the model used, read from its own router modules, for Granite-MoE, OLMoE, Mixtral and Qwen3-MoE.
- **Sourced hardware figures.** Every peak in the cost model has a source in [`costs.py`](src/moe_lb/costs.py).
- **A faithful baseline.** The EPLB policy is tested to give the same placements as DeepSeek's own source.

Among the choices rejected: a linear program for placement, since greedy packing stays close to a lower bound, and a fixed payback period, since the forecast's own span did as well with nothing to tune. The [write-up](docs/writeup.md) covers these and the cost model.

## Licence

MIT. See [LICENSE](LICENSE). `tests/vendor/eplb` holds DeepSeek's EPLB source under its own MIT licence.
