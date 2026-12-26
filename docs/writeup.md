# Placing mixture-of-experts experts under skewed routing

## Question

A mixture-of-experts layer sends each token to a few of its experts, and the experts live on different devices. When the router prefers some experts, the devices holding them do more work and the rest wait. How much throughput does that cost, and how much do replication and rebalancing win back once moving the weights is paid for?

Two numbers answer it for any load:

- **Lost to skew**: `1 - even / static`, where `even` is the step time of the same token count spread equally over experts.
- **Recovered**: `(static - policy) / (static - even)`. It is negative when a policy costs more than the skew it removes.

## Cost model

For one layer and one step:

```
compute(d)  = experts used on d * weight bytes / memory bandwidth
            + tokens on d * FLOPs per token / FLOP rate
transfer(d) = 2 * (max(bytes sent by d, bytes received by d) / link bandwidth + latency)
step        = max over d of (compute(d) + transfer(d)) + migration stall
```

The factor 2 is dispatch and combine. The migration stall is the new weight bytes of the busiest receiver over the link bandwidth. Peaks are NVIDIA's published figures, cited in [`costs.py`](../src/moe_lb/costs.py). Achieved rates are 50% of peak FLOPs, 80% of memory bandwidth, 70% of link bandwidth and 20 microseconds per collective. Those four are assumptions, and `moe-lb validate` exists to test them.

## Baselines

- **Static**: experts dealt round-robin, one copy each, never moved.
- **EPLB**: the global policy of [DeepSeek's load balancer](https://github.com/deepseek-ai/EPLB), run on a fixed period. The version here is tested to give the same placements as DeepSeek's source, which is kept in `tests/vendor/eplb`.
- **Drop**: static placement with a capacity limit, as in GShard and Switch Transformer. It is fast because it discards work, so it is always reported with the share of assignments dropped.
- **Oracle**: repacks every step knowing that step's load, and pays for the moves. It shows what perfect prediction leaves behind when moves are not rationed.

## Rejected

- **Linear programming for placement.** Greedy packing stays within 8% of a lower bound in all but one tested case, where the bound is loose (17%). A swap pass closed most of the small gaps and none of the large one. The number of slots per device limits balance more than the packing rule does: without spare slots, a hot expert has to share its device with a full set of others.
- **Packing on cost instead of tokens.** Adding the fixed cost of touching an expert to each job changed nothing at the default slot settings, and ranged from 5% better to 3% worse elsewhere.
- **Recomputing top-k from router logits when tracing.** The hook stores the ids the model used, so ties and model-specific routing are exact.

## Limits

- Each layer is balanced on its own, with the same number of spare slots.
- A weight move stalls the whole step. Overlapping moves with compute would make every rebalancing policy cheaper than reported.
- Tokens split evenly over an expert's copies and start evenly spread over devices.
- The fixed cost of launching GPU kernels is left out. It matters when each expert gets few tokens, so predictions for small batches are optimistic.
- All devices share one link speed. Networks that mix NVLink inside a node with InfiniBand between nodes are not modelled.
- Validation on one GPU covers compute only. The all-to-all needs one GPU per device.
