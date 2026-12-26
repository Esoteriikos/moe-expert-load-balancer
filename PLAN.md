# Plan: moe-expert-load-balancer

From the roadmap in `Github_Updates/github-roadmap.md`. Standards in `Github_Updates/projects/STANDARDS.md`.

**Key features:** load tracing, expert replication, rebalancing under skew.

## Status

Level 1: the code is complete; the GPU runs are not done yet.

- [x] Simulator, balancers, cost model, tests, CI
- [x] Trace recording from a real MoE on CUDA (`moe-lb trace`)
- [x] Validation against measured GPU step times (`moe-lb validate`)
- [x] Skew sweep command (`moe-lb sweep`)
- [x] README in the standard layout
- [ ] Owner's GPU runs: record traces, validate, sweep, fill the README rows

What has run so far: the unit tests, including trace recording on tiny randomly
initialised models of four families and the token exchange between two gloo
processes. The three commands above have not run on CUDA, so the tests marked `gpu`
are the first thing to run there: `uv run --no-sync pytest -m gpu`.

Level 2 needs the sweep over recorded traces. A sweep over generated loads
(`moe-lb sweep --alpha 0.5 --alpha 1 --steps 96 --drift-every 32`) shows what to look
for. Counting both rebalancing policies, moving on a fixed period was slower than
static placement in 38 of 48 cases at 1,024 tokens per step and 6 of 48 at 4,096: a
move costs the same whatever the batch size, and small batches save less time per
step. A period of 32 steps lost most often because it lined up with the generated
drift, so each new placement was stale on arrival. Those are the cases the level 3
rule has to fix.

## The question

A mixture-of-experts layer sends each token to a few of its experts, and the
experts live on different devices. When the router prefers some experts, the
devices holding them do more work and every other device waits. When routing is
skewed, how much throughput is lost, and how much do expert replication and
periodic rebalancing recover once the cost of moving weights is counted?

Two numbers answer it for any trace:

- **Lost**: `1 - even / static`, where `even` is the step time of the same token
  count spread equally over experts.
- **Recovered**: `(static - balancer) / (static - even)`. It is negative when a
  balancer costs more than the skew it removes.

## The baseline

Static expert parallelism: experts are dealt round-robin over the devices once,
one copy each, and never move. Step time is set by the slowest device.

A second reference is the capacity factor from GShard and Switch Transformer:
each expert accepts at most `CF * tokens * top_k / E` assignments per step and
drops the rest. This bounds step time by discarding work, so it is always
reported next to the fraction dropped.

## The hard problem

Predict the next steps' expert load from the routing seen so far, and decide
which experts to copy or move, when every move is a weight transfer that stalls
the step it happens in. Moving too often costs more than the imbalance. Moving
too rarely leaves the placement behind the workload.

## Design

**System under study.** Expert placement across devices is what the simulator
models. Its inputs are routing traces recorded from real models on a GPU, and its
output is checked against measured GPU step times.

**Traces.** `moe-lb trace` runs a transformers MoE on CUDA over public text
(WikiText-2 or IMDB) and hooks each router module, storing the expert ids the
model itself chose. Default model: `ibm-granite/granite-3.1-1b-a400m-base` (24
layers, 32 experts, top-8). Second model: `allenai/OLMoE-1B-7B-0924` (16 layers,
64 experts, top-8). One parquet row per token holds that token's choices for
every layer; metadata records the model, expert shape, text and library versions.

**Cost model.** For one layer and one step:

    compute(d)  = experts_used(d) * weight_bytes / memory_bandwidth
                + tokens(d) * flops_per_token / flop_rate
    transfer(d) = 2 * (max(sent(d), received(d)) / link_bandwidth + latency)
    step        = max over d of (compute(d) + transfer(d)) + migration stall

The factor 2 is dispatch and combine. The migration stall is the busiest
receiver's new weight bytes over link bandwidth. Constants are NVIDIA's published
peaks (cited in `src/moe_lb/costs.py`) times achieved fractions, which are
assumptions and are what validation tests.

**Balancers.**

1. `static`: the baseline.
2. `replicate`: after a warm-up window, give spare slots to the experts with the
   highest load per copy, then freeze. Isolates what replication alone recovers.
3. `rebalance`: every K steps, repack all copies from the last window by
   longest-processing-time-first bin packing, with or without replica slots, and
   pay for every copy that moves.
4. `drop`: static placement plus a capacity factor.
5. `oracle`: repack each step from that step's own counts. A reference for
   imbalance, and it pays its own migration bill.

**Validation.** `moe-lb validate` runs the real expert weights of the most skewed
layer over recorded token counts under several placements and compares measured
step-time ratios with predicted ones. On one GPU it times each device's share in
turn and compares compute only. Under `torchrun` with one GPU per device it also
performs the real NCCL all-to-all.

## Levels

1. **Works.** One command replays a load through every balancer. Traces are
   recorded and validation runs on a GPU machine. Tests cover known skew. CI green.
2. **Measured.** `moe-lb sweep` over trace sets, batch sizes, device counts and
   rebalance periods, with results in `results/` and the README, including where
   rebalancing loses to its own transfer cost and what dropping discards.
3. **Hard part.** Load prediction beyond the last window, and a rule that moves an
   expert only when the move pays for itself, each shown to help by a test.
4. **Proven.** Device loss mid-run, a burst onto one expert, limits, write-up.

## Decisions

- 2026-12-25: a replicated expert's tokens split equally over its copies, the
  assumption made by DeepSeek's EPLB (https://github.com/deepseek-ai/EPLB).
- 2026-12-25: migration stalls the step in full. Overlapping it with compute is a
  level 3 option.
- 2026-12-25: greedy packing instead of a linear program. Over the cases in
  `tests/test_balancers.py` its busiest device stays within 8% of a lower bound
  that includes the per-device slot limit, and within 17% in one case where that
  bound is loose. A swap pass closed most of the smaller gaps and none of the
  large one, so it was left out. The slot limit matters more than the packing rule: without replica slots, a hot expert must
  share its device with a full set of others, so some imbalance cannot be packed
  away.
- 2026-12-26: traces and validation run the real model on CUDA, and cost
  constants come from published GPU specifications. Replaces the first design,
  which measured both on the development machine.
- 2026-12-26: traces store the router module's own chosen indices, not a top-k
  recomputed from its logits, so ties and model-specific routing are exact.
- 2026-12-26: traces store no router weights. No balancer uses them.
- 2026-12-26: packing uses token counts only. Adding the fixed per-expert cost to
  each job was tried: no change at the default slot settings, and between 5%
  better and 3% worse elsewhere.
