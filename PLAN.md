# Plan: moe-expert-load-balancer

From the roadmap in `Github_Updates/github-roadmap.md`. Standards in `Github_Updates/projects/STANDARDS.md`.

**Key features:** load tracing, expert replication, rebalancing under skew.

## The question

A mixture-of-experts layer sends each token to a few of its experts. Experts
live on different devices. When the router prefers some experts, the devices
holding them do more work and every other device waits. The question: when
routing is skewed, how much throughput is lost, and how much of it do expert
replication and periodic rebalancing recover, once the cost of moving expert
weights is counted?

## The baseline

Static expert parallelism: experts are placed round-robin over the devices
once at start, one copy of each, and never move. This is what Megatron-LM and
DeepSpeed-MoE do by default. Step time is the slowest device's compute plus
its share of the all-to-all transfer.

A second reference point is the capacity factor from GShard and Switch
Transformer: each expert accepts at most `CF * tokens / E` tokens per step and
drops the rest. This bounds step time at the price of dropped tokens, which
is an accuracy cost, so it is reported with the fraction dropped.

## The hard problem

Predicting next-step expert load from the routing trace so far, and deciding
which experts to replicate or move, when every move costs a weight transfer
that stalls the step it happens in. Rebalance too often and the transfers
cost more than the imbalance they remove. Rebalance too rarely and the
placement lags the workload. Replication helps hot experts but costs memory
slots that could hold other experts.

## Why a simulator

There is no GPU on this machine. So the project is a discrete-step simulator
driven by real routing traces, recorded by running a small open MoE on the
CPU and hooking its routers. The simulator's cost model is parameterised by
constants measured on this CPU and by documented GPU constants from public
datasheets, and it is validated against step times measured on the CPU model
with experts pinned to thread groups.

### Trace collection

Model: `ibm-granite/granite-3.1-1b-a400m-base` (1.3 B parameters total,
0.4 B active, 24 layers, 32 experts per layer, top-8). Chosen because it fits
in the 15 GB of RAM on this machine with room to spare. OLMoE-1B-7B (7 B
total) would not. Texts: WikiText-2 test split and a slice of IMDB reviews,
both public and already cached here. Each trace is a parquet file with one
row per (sequence, layer, position, slot) holding the chosen expert id and
its router weight.

### Load and cost model

For a layer and a step (one batch of tokens), the load is the per-expert
token count. A device's time in a step is

    compute(d)  = sum over experts e on d of ( fixed(e) + tokens(e, d) * per_token )
    transfer(d) = max(bytes_sent(d), bytes_received(d)) / link_bandwidth + latency
    step        = max over d of ( compute(d) + transfer(d) ) + migration_stall

`fixed` is the cost of touching an expert at all (reading its weights from
memory once); `per_token` is the expert's FLOPs per token divided by the
device's achieved FLOP rate. When an expert has several replicas, its tokens
are split equally among them. Migration stall is the bytes of expert weights
moved divided by link bandwidth, charged to the step in which the placement
changes.

Constants: measured on this CPU (Intel Core Ultra 7 155U, 12 cores) for the
validation, and for H100 and A100 taken from NVIDIA datasheets with the
sources listed in `src/moe_lb/costs.py`, with an assumed achieved fraction of
peak that is stated next to every GPU number.

### Simulator

N devices, E experts per layer, a placement map from expert to a set of
devices, a trace replayed in steps of B tokens. Each balancer sees the counts
of the steps so far and returns the placement for the next step. The
simulator charges compute, transfer and migration per step and records the
per-step time, the load imbalance (max device load over mean), the bytes
moved and, for capacity dropping, the fraction of tokens dropped.

### Balancers

1. `static`: round-robin, one copy each. The baseline.
2. `replicate`: a budget of R extra expert slots. Greedy: give the next slot
   to the expert whose per-replica load from the last window is highest, on
   the least loaded device that does not already hold it. Replicas are placed
   once from a warm-up window and then kept (this isolates replication from
   rebalancing).
3. `rebalance`: every K steps, re-solve the placement from the last window's
   counts, replicas included, with longest-processing-time-first bin packing
   over devices (an assignment problem solved greedily; an LP is overkill for
   32 experts and a handful of devices). Experts that stay put cost nothing;
   experts that move are charged a migration stall.
4. `drop`: static placement plus a capacity factor. Comparison only, with the
   dropped fraction shown as the accuracy cost.

## Levels

1. **Works.** `uv run moe-lb demo` replays one recorded trace through all four
   balancers on a simulated 4-device machine and prints step time relative to
   static. Traces are recorded by `uv run moe-lb trace`. The simulator's
   skewed-over-balanced step-time ratio is checked against the CPU model with
   experts pinned to thread groups, and the error is written to
   `results/validation.json`. Tests on synthetic traces with known skew.
   CI green.
2. **Measured.** Throughput under skew for each balancer across trace sets and
   device counts, in `results/` and the README, including where rebalancing
   loses to its own transfer cost and where dropping wins on time but loses
   tokens.
3. **Hard part.** Load prediction from the trace (not just last window) and a
   rebalancing rule that decides when a move pays for itself, with tests that
   show each choice helps against the level-2 numbers.
4. **Proven.** Failure cases (a device lost mid-run, a burst of one expert),
   limits, write-up, and a comparison of the simulator against a real
   multi-GPU run if one becomes available.

## Done means

Level 1 is done when a stranger can clone the repo, run one command, and see
step time relative to static for every balancer on a real trace; when
`results/validation.json` reports the simulator's error against the CPU
measurement; when tests pass on synthetic skewed traces; and when CI is
green.

## Decisions

- 2026-12-25: Granite 3.1 1B-A400M over OLMoE because of RAM (15 GB total,
  shared with other work). Recorded in the trace metadata.
- 2026-12-25: equal split of a replicated expert's tokens across replicas.
  Real systems can split unevenly; equal split is what DeepSeek's EPLB
  assumes and keeps the model simple.
- 2026-12-25: migration stall charged in full to the step where the placement
  changes. Overlapping transfer with compute is a level-3 option, stated as a
  limit until then.
- 2026-12-25: greedy LPT bin packing for rebalancing instead of an LP. With
  32 experts and 4 to 8 devices the greedy solution is within a few percent
  of optimal and runs in microseconds.
