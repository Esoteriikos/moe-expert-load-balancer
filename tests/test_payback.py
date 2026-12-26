import numpy as np
import pytest

from moe_lb import balancers as B
from moe_lb.costs import H100, DeviceCosts, ExpertShape
from moe_lb.forecast import LastWindow, SinceShift
from moe_lb.payback import Payback, relieving_changes
from moe_lb.sim import device_step_s, simulate
from moe_lb.synth import synthetic_loads

SHAPE = ExpertShape(1024, 512)
LOADS = {
    "steady": {},
    "noisy": {"noise": 0.3},
    "drift": {"drift_every": 32},
    "noisy drift": {"drift_every": 32, "noise": 0.3},
}


def step_s(loads, make):
    return simulate(loads, lambda _: make(), SHAPE, H100, 4).step_s


def test_changes_are_valid():
    rng = np.random.default_rng(0)
    counts = rng.integers(1, 1000, 16).astype(float)
    p = B.pack(counts, 4, 3)
    slots = B.slots_per_device(16, 4, 3)
    options = relieving_changes(p, counts, device_step_s(counts, p, SHAPE, H100), slots)
    assert (options.sum(axis=2) >= 1).all()
    assert (options.sum(axis=1) <= slots).all()
    assert {int((o != p).sum()) for o in options} == {1, 2, 4}  # copy, move or replace, swap


def test_batched_step_times_match_one_at_a_time():
    counts = np.random.default_rng(0).integers(1, 1000, 16).astype(float)
    static = B.round_robin(16, 4)
    options = relieving_changes(static, counts, device_step_s(counts, static, SHAPE, H100), 5)
    batch = device_step_s(counts, options, SHAPE, H100)
    assert batch == pytest.approx(
        np.array([device_step_s(counts, o, SHAPE, H100) for o in options])
    )


def test_moves_when_it_pays_and_only_then():
    """One swap fixes the load. It must happen exactly when the saving covers it."""
    history = np.tile([400, 100, 400, 100], (8, 1))  # round-robin on 2 devices: 800 against 200
    shape = ExpertShape(10, 10)
    for link in np.geomspace(1e-3, 1e6, 40):
        dev = DeviceCosts("d", 600, 1e30, link, 1.0, 1.0, 1.0, link_latency_s=0.0)
        policy = Payback(shape, dev, forecast=LastWindow(8))
        moved = not np.array_equal(policy.placement(history, 2), B.round_robin(4, 2))
        fixed = np.array([[1, 0], [1, 0], [0, 1], [0, 1]], dtype=bool)
        before = device_step_s(history[0], B.round_robin(4, 2), shape, dev).max()
        after = device_step_s(history[0], fixed, shape, dev).max()
        assert moved == ((before - after) * 8 > shape.weight_bytes / link)


@pytest.mark.parametrize("tokens", [1024, 4096])
def test_never_moves_much_on_even_routing(tokens):
    loads = synthetic_loads(96, 1, 32, tokens, 8, alpha=0.0)
    assert step_s(loads, lambda: Payback(SHAPE, H100, 4)) < 1.005 * step_s(loads, B.Static)


@pytest.mark.parametrize("tokens", [1024, 4096])
def test_payback_alone_beats_moving_on_a_period(tokens):
    """Same forecast for both, so only the payback rule differs.

    Faster on average, and no more than 1.5% slower on any one load: with a short fixed
    window it follows some of the noise of large noisy batches.
    """
    ratios = []
    for load in LOADS.values():
        loads = synthetic_loads(96, 1, 32, tokens, 8, alpha=0.8, **load)
        periodic = step_s(loads, lambda: B.Rebalance(4, 8, LastWindow(8)))
        ratios.append(step_s(loads, lambda: Payback(SHAPE, H100, 4, LastWindow(8))) / periodic)
    assert np.mean(ratios) < 0.99
    assert max(ratios) < 1.015


@pytest.mark.parametrize("load", LOADS)
@pytest.mark.parametrize("tokens", [1024, 4096])
def test_both_together_beat_static_and_eplb(load, tokens):
    loads = synthetic_loads(96, 1, 32, tokens, 8, alpha=0.8, **LOADS[load])
    both = step_s(loads, lambda: Payback(SHAPE, H100, 4, SinceShift()))
    assert both < step_s(loads, B.Static)
    assert both < step_s(loads, lambda: B.Eplb(4, 8, 8))
