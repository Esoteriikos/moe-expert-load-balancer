# Placing mixture-of-experts experts under skewed routing

## Question

A mixture-of-experts layer sends each token to a few of its experts, and the experts live on different devices. When the router prefers some experts, the devices holding them do more work and the rest wait. How much throughput does that cost, and how much do replication and rebalancing win back once moving the weights is paid for?

Two numbers answer it for any load:

- **Lost to skew**: `1 - even / static`, where `even` is the step time of the same token count spread equally over experts.
- **Recovered**: `(static - policy) / (static - even)`. It counts the time spent moving weights.

## Cost model

For one layer and one step:

```
compute(d)  = experts used on d * weight bytes / memory bandwidth
            + tokens on d * FLOPs per token / FLOP rate
transfer(d) = 2 * (max(bytes sent by d, bytes received by d) / link bandwidth + latency)
step        = max over d of (compute(d) + transfer(d)) + migration stall
```

The factor 2 is dispatch and combine. The migration stall is the new weight bytes of the busiest receiver over the link bandwidth. Peaks are NVIDIA's published figures, cited in [`costs.py`](../src/moe_lb/costs.py). Achieved rates are 50% of peak FLOPs, 80% of memory bandwidth, 70% of link bandwidth and 20 microseconds per collective. Those four are settings of the model, and `moe-lb validate` measures the same step on a GPU.

## Baselines

- **Static**: experts dealt round-robin, one copy each, never moved.
- **EPLB**: the global policy of [DeepSeek's load balancer](https://github.com/deepseek-ai/EPLB), run on a fixed period. The version here is tested to give the same placements as DeepSeek's source, which is kept in `tests/vendor/eplb`.
- **Drop**: static placement with a capacity limit, as in GShard and Switch Transformer. It is fast because it discards work, so it is always reported with the share of assignments dropped.
- **Oracle**: repacks every step knowing that step's load, and pays for the moves. It shows what perfect prediction leaves behind when moves are not rationed.

## Forecast: everything since the load last shifted

A placement is chosen for the next steps, so it needs a forecast of their load. The usual choice is the mean of a fixed window. A short window is noisy on a steady load, and a long one is stale after a shift.

[`SinceShift`](../src/moe_lb/forecast.py) starts from the last two steps and doubles the window while its older half looks like its newer half. The test is a squared z-score per expert, averaged over experts. Its noise level comes from the differences between consecutive steps over the last 64 steps, taking the median. A shift affects only one of those differences, so it does not inflate the noise estimate that has to detect it.

## Payback: a move has to earn its transfer

Repacking from scratch moves weights even when the load has barely changed. [`Payback`](../src/moe_lb/payback.py) starts from the current placement instead. It considers the changes that could relieve the slowest device: copy an expert to another device, move it, copy it over a redundant copy, or swap it with a lighter expert. Each is scored by

```
predicted step time * horizon + stall to get there from the current placement
```

It takes the best change while that score keeps falling, so each move is charged for its own transfer and staying put is the default. The horizon is the span the forecast found: a load is expected to last as long as it has already lasted. That leaves no rebalancing period to choose.

## Losing a device

Experts with a surviving copy stay where they are. Experts that lived only on the lost device are read from host memory over PCIe and placed heaviest first on the least loaded device. The step waits for that reload. The policy then continues with one device fewer.

## Rejected

- **Linear programming for placement.** Greedy packing stays within 8% of a lower bound in all but one tested case, where the bound is loose (17%). A swap pass closed most of the small gaps and none of the large one. The number of slots per device limits balance more than the packing rule does: without spare slots, a hot expert has to share its device with a full set of others.
- **Packing on cost instead of tokens.** Adding the fixed cost of touching an expert to each job changed nothing at the default slot settings, and ranged from 5% better to 3% worse elsewhere.
- **Recomputing top-k from router logits when tracing.** The hook stores the ids the model used, so ties and model-specific routing are exact.
- **A minimum confidence for each move.** Requiring the forecast saving to exceed its own step-to-step variation by one or two standard errors helped some loads and hurt others by about 1%.
- **A fixed payback horizon.** Horizons of 16, 32 and 64 steps each suited some drift rates. Using the forecast's own span did as well on average with nothing to tune.

## Results on generated loads

Every step time below is computed by the cost model above with NVIDIA's published H100 figures. The loads are generated by [`synth.py`](../src/moe_lb/synth.py): each token picks 8 distinct experts out of 32 in proportion to `rank ** -alpha`. There are four patterns:

- **steady**: popularity never changes.
- **noisy**: popularity varies by a log-normal factor of sigma 0.3 every step.
- **drift**: popularity is reassigned every 32 steps.
- **noisy-drift**: both.

Expert size is that of Granite 3.1 1B-A400M. Each run has 96 steps and 2 layers, with one spare slot per device. Settings were tuned on seeds 11 and 21 and the results use seeds 0, 1 and 2. All files were made at commit `5a2e7fc` on GitHub Actions by `.github/workflows/results.yml`, which runs:

```bash
uv run moe-lb decision-time --out results/decision_time.csv
uv run moe-lb sweep --alpha 0.4 --alpha 0.8 --alpha 1.2 --out results/sweep_generated.csv
uv run moe-lb stress --alpha 0.8 --out results/stress_generated.csv
uv run python scripts/tables.py results/sweep_generated.csv results/stress_generated.csv
```

### Sweep

Step time divided by that of static placement, over 3 skews, 4 patterns, 3 seeds, 1,024 and 4,096 tokens per step, 4 and 8 devices, NVLink and InfiniBand, and periods of 8 and 32 steps for the policies that use one.

| policy | mean | best | worst | slower than static |
|---|---:|---:|---:|---:|
| static | 1.000 | 1.000 | 1.000 | 0 of 576 |
| replicate | 0.918 | 0.689 | 1.020 | 30 of 576 |
| eplb | 0.957 | 0.682 | 1.224 | 192 of 576 |
| rebalance | 0.967 | 0.729 | 1.194 | 187 of 576 |
| rebalance+replicas | 0.946 | 0.644 | 1.194 | 166 of 576 |
| rebalance+forecast | 0.940 | 0.644 | 1.172 | 151 of 576 |
| payback | 0.872 | 0.605 | 1.000 | 0 of 576 |
| payback+forecast | 0.862 | 0.621 | 0.996 | 0 of 576 |
| oracle | 1.596 | 0.818 | 3.076 | 534 of 576 |
| drop | 0.789 | 0.499 | 0.970 | 0 of 576 |
| even | 0.804 | 0.521 | 0.972 | 0 of 576 |

`even` is the same token count without skew, so 1 minus its value is what skew costs. `oracle` knows each step in advance and repacks for it regardless of the bill. `drop` discards assignments over 1.25 times the mean.

By pattern:

| policy | steady | noisy | drift | noisy-drift |
|---|---:|---:|---:|---:|
| static | 1.000 | 1.000 | 1.000 | 1.000 |
| replicate | 0.872 | 0.877 | 0.957 | 0.965 |
| eplb | 0.917 | 0.939 | 0.983 | 0.989 |
| rebalance | 0.937 | 0.952 | 0.986 | 0.995 |
| rebalance+replicas | 0.908 | 0.926 | 0.973 | 0.975 |
| rebalance+forecast | 0.894 | 0.921 | 0.964 | 0.980 |
| payback | 0.857 | 0.878 | 0.862 | 0.891 |
| payback+forecast | 0.847 | 0.872 | 0.845 | 0.882 |
| oracle | 1.627 | 1.595 | 1.584 | 1.579 |
| drop | 0.798 | 0.785 | 0.792 | 0.781 |
| even | 0.823 | 0.799 | 0.802 | 0.790 |

Each part of the design helps on its own:

- The forecast alone takes repacking with replicas from 0.946 to 0.940.
- The payback rule alone, with a fixed window, takes it to 0.872.
- Both together reach 0.862.

### Stress

Skew 0.8, NVLink, periods of 8 steps, the same patterns, seeds, batch sizes and device counts. The event happens at step 48 of 96.

- **device lost**: one device disappears.
- **8 steps late**: every placement is chosen from counts that end 8 steps earlier.
- **link half**, **compute double** and so on: the real rate differs from the one the policy plans with.
- **burst**: every token of the next 4 or 32 steps picks one expert that was unpopular before.

| policy | device lost | 8 steps late | link half | compute half | link double | compute double | burst 4 steps | burst 32 steps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| static | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| replicate | 0.935 | 0.947 | 0.918 | 0.933 | 0.954 | 0.941 | 0.940 | 0.953 |
| eplb | 0.946 | 0.954 | 0.936 | 0.914 | 0.937 | 0.950 | 0.945 | 0.943 |
| rebalance | 0.951 | 0.964 | 0.952 | 0.931 | 0.946 | 0.960 | 0.957 | 0.955 |
| rebalance+replicas | 0.937 | 0.947 | 0.925 | 0.908 | 0.932 | 0.942 | 0.937 | 0.933 |
| rebalance+forecast | 0.930 | 0.940 | 0.913 | 0.900 | 0.927 | 0.933 | 0.929 | 0.928 |
| payback | 0.897 | 0.914 | 0.874 | 0.879 | 0.909 | 0.903 | 0.899 | 0.892 |
| payback+forecast | 0.891 | 0.907 | 0.862 | 0.869 | 0.902 | 0.894 | 0.889 | 0.876 |
| even | 0.861 | 0.835 | 0.806 | 0.816 | 0.859 | 0.848 | 0.833 | 0.821 |

Device lost, in microseconds for both layers: mean step before the loss, the reload stall, and mean step over the next 16 and the last 16 steps.

| policy | before | stall | next 16 | last 16 |
|---|---:|---:|---:|---:|
| static | 270.671 | 280.868 | 318.030 | 297.967 |
| replicate | 254.417 | 346.697 | 290.962 | 280.484 |
| eplb | 241.726 | 489.914 | 293.747 | 269.690 |
| rebalance | 248.215 | 449.045 | 295.704 | 272.993 |
| rebalance+replicas | 239.742 | 436.224 | 289.092 | 267.741 |
| rebalance+forecast | 237.995 | 427.252 | 287.770 | 266.647 |
| payback | 234.332 | 326.393 | 280.754 | 259.702 |
| payback+forecast | 232.374 | 347.692 | 280.627 | 258.641 |
| even | 221.976 | 280.868 | 278.137 | 260.583 |

### Decision time

Measured wall time to choose a placement for one layer, on an AMD EPYC 9V74 (GitHub Actions, Python 3.13), over 95 decisions on a noisy, drifting load.

| experts | devices | policy | median ms | p99 ms |
|---:|---:|---|---:|---:|
| 32 | 4 | eplb | 0.13 | 0.20 |
| 32 | 4 | rebalance+replicas | 0.28 | 0.54 |
| 32 | 4 | payback+forecast | 1.29 | 6.58 |
| 64 | 8 | eplb | 0.25 | 0.34 |
| 64 | 8 | rebalance+replicas | 0.57 | 0.70 |
| 64 | 8 | payback+forecast | 4.85 | 67.00 |
| 128 | 16 | eplb | 0.50 | 0.58 |
| 128 | 16 | rebalance+replicas | 1.36 | 1.43 |
| 128 | 16 | payback+forecast | 11.75 | 226.03 |
| 256 | 32 | eplb | 1.00 | 1.09 |
| 256 | 32 | rebalance+replicas | 3.95 | 4.04 |
| 256 | 32 | payback+forecast | 26.22 | 1317.62 |

Decisions are meant to run in the background while the model serves. The `8 steps late` column shows the step times when they do.
