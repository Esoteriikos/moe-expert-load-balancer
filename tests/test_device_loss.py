import numpy as np
import pytest

from moe_lb import balancers as B
from moe_lb.costs import H100, DeviceCosts, ExpertShape
from moe_lb.payback import Payback
from moe_lb.sim import migration, simulate
from moe_lb.synth import synthetic_loads

SHAPE = ExpertShape(1024, 512)


def test_rehome_moves_only_orphans_and_spreads_them():
    p = B.round_robin(8, 4)
    p[0, 1] = True  # expert 0 also lives on device 1
    counts = np.array([10, 10, 10, 10, 80, 10, 10, 10.0])
    after = B.rehome(p, 0, counts)
    before = np.delete(p, 0, axis=1)
    assert after.shape == (8, 3)
    assert (after & before == before).all()
    assert (after & ~before).sum(axis=1).tolist() == [0, 0, 0, 0, 1, 0, 0, 0]


def test_orphans_come_from_host_memory_and_the_rest_over_the_link():
    small = ExpertShape(10, 10)  # 600 bytes
    dev = DeviceCosts("d", 1, 1, 100, peak_host_bytes_per_s=10, link_fraction=1.0)
    old = np.array([[1, 0], [0, 0]], dtype=bool)
    new = np.array([[1, 1], [1, 0]], dtype=bool)
    assert migration(old, new, small, dev) == (pytest.approx(60.0), 1200)
    new = np.array([[1, 1], [0, 1]], dtype=bool)
    assert migration(old, new, small, dev) == (pytest.approx(66.0), 1200)


POLICIES = {
    "static": B.Static,
    "replicate": lambda: B.Replicate(4),
    "eplb": lambda: B.Eplb(4),
    "rebalance": lambda: B.Rebalance(4),
    "payback": lambda: Payback(SHAPE, H100, 4),
}


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("step", [1, 3, 25, 47])
def test_every_policy_survives_losing_any_device(policy, step):
    loads = synthetic_loads(48, 1, 32, 1024, 8, alpha=0.8)
    for device in range(4):
        r = simulate(loads, lambda _: POLICIES[policy](), SHAPE, H100, 4, lose=(step, device))
        assert np.isfinite(r.steps_s).all()
        assert r.migration_s[step] > 0
        assert r.bytes_moved[step] <= 8 * 2 * SHAPE.weight_bytes


def test_the_past_is_unchanged_by_a_later_loss():
    loads = synthetic_loads(32, 1, 32, 1024, 8, alpha=0.8)
    make = lambda _: Payback(SHAPE, H100, 4)  # noqa: E731
    whole = simulate(loads, make, SHAPE, H100, 4).steps_s
    cut = simulate(loads, make, SHAPE, H100, 4, lose=(20, 2)).steps_s
    assert np.array_equal(whole[:20], cut[:20])
    assert cut[20:].mean() > whole[20:].mean()


def test_payback_runs_faster_than_static_after_the_loss():
    loads = synthetic_loads(96, 2, 32, 4096, 8, alpha=0.8)
    static = simulate(loads, lambda _: B.Static(), SHAPE, H100, 4, lose=(48, 0))
    payback = simulate(loads, lambda _: Payback(SHAPE, H100, 4), SHAPE, H100, 4, lose=(48, 0))
    assert payback.steps_s[49:].mean() < 0.95 * static.steps_s[49:].mean()


@pytest.mark.parametrize("policy", POLICIES)
def test_late_decisions_use_only_older_steps(policy):
    loads = synthetic_loads(40, 1, 32, 1024, 8, alpha=0.8)
    changed = loads.copy()
    changed[30:] = loads[30:, :, ::-1]
    make = lambda _: POLICIES[policy]()  # noqa: E731
    a = simulate(loads, make, SHAPE, H100, 4, lag=6)
    b = simulate(changed, make, SHAPE, H100, 4, lag=6)
    # The change at step 30 first reaches a decision at step 37.
    assert np.array_equal(a.bytes_moved[:37], b.bytes_moved[:37])
    assert np.isfinite(a.steps_s).all()
