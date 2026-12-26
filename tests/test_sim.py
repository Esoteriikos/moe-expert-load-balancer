import numpy as np
import pytest

from moe_lb import balancers as B
from moe_lb.costs import PRESETS, DeviceCosts, ExpertShape, device_costs
from moe_lb.forecast import LastWindow
from moe_lb.run import RunConfig, compare, lost_to_skew
from moe_lb.sim import device_compute_s, device_transfer_s, migration, simulate
from moe_lb.synth import popularity, synthetic_loads

SHAPE = ExpertShape(hidden=10, intermediate=10, dtype_bytes=2)  # 600 FLOPs, 600 B, 20 B/token
# Round numbers: 1 s per token, 10 s per expert touched, 1 s per token on the link.
UNIT = DeviceCosts("unit", 600, 60, 20, 1.0, 1.0, 1.0, link_latency_s=0.5)
# Compute only: no weight reads, free link.
COMPUTE = DeviceCosts("compute", 600, 1e30, 1e30, 1.0, 1.0, 1.0, link_latency_s=0.0)


def test_compute_charges_tokens_and_each_expert_touched():
    counts = np.array([4.0, 0.0, 2.0, 1.0])
    p = B.round_robin(4, 2)  # device 0: experts 0, 2; device 1: experts 1, 3
    assert device_compute_s(counts, p, SHAPE, UNIT) == pytest.approx([26.0, 11.0])


def test_transfer_by_hand():
    # Expert 0 lives on device 0 with 4 tokens, half of which start on device 1.
    # Expert 1 lives on device 1 with 2 tokens, one of which starts on device 0.
    p = B.round_robin(2, 2)
    # Device 0 receives 2 and sends 1; device 1 receives 1 and sends 2.
    got = device_transfer_s(np.array([4.0, 2.0]), p, SHAPE, UNIT)
    assert got == pytest.approx([5.0, 5.0])


def test_sent_equals_received_over_all_devices():
    counts = np.random.default_rng(0).integers(0, 99, 16).astype(float)
    p = B.pack(counts, 4, 5)
    remote = 1 - p.sum(axis=1) / 4
    received = (B.expert_device_tokens(counts, p) * remote[:, None]).sum()
    assert received == pytest.approx(((counts / 4)[:, None] * ~p).sum())


def test_an_expert_on_every_device_needs_no_transfer():
    p = np.ones((1, 4), dtype=bool)
    assert device_transfer_s(np.array([8.0]), p, SHAPE, UNIT) == pytest.approx([1.0] * 4)


def test_migration_charges_new_copies_on_the_busiest_receiver():
    old = B.round_robin(4, 2)
    new = old.copy()
    new[[1, 3], 0] = True  # two arrive on device 0
    new[1, 1] = False  # dropping is free
    assert migration(old, new, SHAPE, UNIT) == (2 * 600 / 20, 1200)


def run(loads, make, dev=COMPUTE, **kw):
    return simulate(loads, make, SHAPE, dev, num_devices=4, **kw)


def test_all_tokens_on_one_expert_makes_static_four_times_slower():
    loads = np.zeros((3, 1, 8), dtype=int)
    loads[..., 0] = 80
    static = run(loads, lambda _: B.Static())
    assert static.step_s == pytest.approx(80)
    assert static.imbalance == pytest.approx(4.0)
    rows = compare(loads, SHAPE, COMPUTE, RunConfig(num_devices=4))
    assert lost_to_skew(rows) == pytest.approx(0.75)


def test_static_time_matches_the_known_skew():
    loads = synthetic_loads(200, 1, 8, 512, 4, alpha=1.0, seed=3)
    expected = B.expert_device_tokens(loads[:, 0].mean(axis=0), B.round_robin(8, 4)).sum(axis=0)
    assert run(loads, lambda _: B.Static()).step_s == pytest.approx(expected.max(), rel=0.03)


def test_replication_and_rebalancing_recover_stationary_skew():
    loads = synthetic_loads(64, 2, 32, 1024, 4, alpha=1.0)
    rows = {r["balancer"]: r for r in compare(loads, SHAPE, COMPUTE, RunConfig())}
    assert rows["static"]["recovered"] == 0
    assert rows["even"]["recovered"] == 1
    assert rows["replicate(+4)"]["recovered"] > 0.4
    assert rows["rebalance(+4,every=8)"]["recovered"] > 0.8
    assert rows["oracle(+4)"]["imbalance"] <= rows["rebalance(+4,every=8)"]["imbalance"]


def test_drift_makes_frozen_replicas_stale():
    loads = synthetic_loads(96, 1, 32, 1024, 4, alpha=1.0, drift_every=16)
    frozen = run(loads, lambda _: B.Replicate(4, warmup=8)).imbalance[16:].mean()
    moving = (
        run(loads, lambda _: B.Rebalance(4, every=4, forecast=LastWindow(4))).imbalance[16:].mean()
    )
    assert moving < 0.8 * frozen


def test_rebalancing_loses_when_weights_are_expensive_to_move():
    slow_link = DeviceCosts("slow", 600, 1e30, 1.0, 1.0, 1.0, 1.0, link_latency_s=0.0)
    loads = synthetic_loads(64, 1, 32, 64, 4, alpha=0.5)
    static = run(loads, lambda _: B.Static(), slow_link)
    often = run(loads, lambda _: B.Rebalance(0, every=2, forecast=LastWindow(2)), slow_link)
    assert often.migration_s.sum() > 0
    assert often.step_s > static.step_s


def test_even_routing_reports_nothing_to_recover():
    loads = np.full((16, 1, 32), 128)
    rows = compare(loads, SHAPE, COMPUTE, RunConfig())
    assert lost_to_skew(rows) == 0
    assert all(np.isnan(r["recovered"]) for r in rows)


def test_capacity_factor_drops_exactly_the_excess():
    loads = np.array([[[100, 20, 20, 20]]])  # mean 40, cap 50
    r = run(loads, lambda _: B.Static(), capacity_factor=1.25)
    assert r.dropped_fraction == pytest.approx(50 / 160)
    assert r.step_s == pytest.approx(50)


def test_generated_tokens_pick_distinct_experts():
    loads = synthetic_loads(6, 2, 16, 200, 4, alpha=3.0, burst=(2, 3))
    assert (loads.sum(axis=2) == 200 * 4).all()
    assert loads.max() == 200  # one assignment per token at most
    assert (loads[2:5].max(axis=2) == 200).all()


def test_noise_varies_steps_but_not_the_long_run():
    calm = synthetic_loads(200, 1, 16, 512, 4, alpha=1.0)[:, 0]
    noisy = synthetic_loads(200, 1, 16, 512, 4, alpha=1.0, noise=0.5)[:, 0]
    assert noisy.std(axis=0).mean() > 3 * calm.std(axis=0).mean()
    assert np.array_equal(np.argsort(calm.mean(axis=0))[-3:], np.argsort(noisy.mean(axis=0))[-3:])


def test_popularity():
    assert popularity(8, 0.0) == pytest.approx([1 / 8] * 8)
    assert popularity(3, 1.0) == pytest.approx(np.array([6, 3, 2]) / 11)


def test_device_lookup(tmp_path):
    h100 = PRESETS["h100-nvlink"]
    assert device_costs("h100-nvlink") is h100
    assert h100.link_bytes_per_s == pytest.approx(315e9)
    f = tmp_path / "gpu.json"
    f.write_text(
        '{"name": "x", "peak_flops": 1, "peak_memory_bytes_per_s": 2, "peak_link_bytes_per_s": 3}'
    )
    assert device_costs(str(f)).name == "x"
    with pytest.raises(ValueError, match="unknown device"):
        device_costs("tpu")
