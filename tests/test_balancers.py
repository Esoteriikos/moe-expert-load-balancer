import numpy as np
import pytest

from moe_lb import balancers as B
from moe_lb.forecast import SinceShift
from moe_lb.synth import popularity


def device_tokens(counts, p):
    return B.expert_device_tokens(counts, p).sum(axis=0)


def lower_bound(counts, p):
    """No placement with these copy counts and full slots can have a smaller maximum.

    The busiest device carries at least the mean, and the device holding the largest
    copy also carries ``slots - 1`` others, at best the smallest ones.
    """
    copies = p.sum(axis=1)
    sizes = np.sort(np.repeat(counts / copies, copies))
    slots = len(sizes) // p.shape[1]
    return max(counts.sum() / p.shape[1], sizes[-1] + sizes[: slots - 1].sum())


@pytest.mark.parametrize("devices", [4, 8])
@pytest.mark.parametrize("extra", [0, 8])
@pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0, 1.5])
def test_pack_is_close_to_the_lower_bound(devices, extra, alpha):
    # The bound ignores that copies of one expert cannot share a device, which makes
    # it loose when strong skew asks for many copies of one expert.
    slack = 1.17 if (devices, extra, alpha) == (8, 8, 1.5) else 1.08
    rng = np.random.default_rng(0)
    for _ in range(50):
        counts = rng.multinomial(4096, popularity(32, alpha)).astype(float)
        p = B.pack(counts, devices, extra)
        assert (p.sum(axis=1) >= 1).all()
        assert (p.sum(axis=0) <= B.slots_per_device(32, devices, extra)).all()
        if p.sum() == 32 + extra:
            assert device_tokens(counts, p).max() <= slack * lower_bound(counts, p)


def test_pack_beats_round_robin_on_skew():
    counts = popularity(32, 1.0) * 10000
    static = device_tokens(counts, B.round_robin(32, 4)).max()
    assert device_tokens(counts, B.pack(counts, 4)).max() < 0.8 * static


def test_pack_never_loses_an_expert_when_slots_are_tight():
    rng = np.random.default_rng(1)
    for _ in range(300):
        experts, devices = int(rng.integers(2, 20)), int(rng.integers(1, 9))
        counts = rng.integers(0, 50, experts).astype(float)
        p = B.pack(counts, devices, int(rng.integers(0, 12)))
        assert (p.sum(axis=1) >= 1).all()


def test_replicas_go_to_the_hottest_expert_and_the_idlest_device():
    counts = np.full(8, 10.0)
    counts[3] = 1000
    counts[1] = 0  # device 1 holds experts 1 and 5, the lightest pair
    p = B.add_replicas(counts, B.round_robin(8, 4), 1)
    assert p[3].tolist() == [False, True, False, True]
    assert p.sum() == 9


def test_replicas_stop_when_every_device_holds_the_expert():
    p = B.add_replicas(np.array([5.0]), B.round_robin(1, 3), 10)
    assert p.sum() == 3


def test_relabel_removes_moves_caused_only_by_device_names():
    old = B.pack(np.random.default_rng(1).random(16), 4, 2)
    assert np.array_equal(B.relabel(old[:, [2, 0, 3, 1]], old), old)


def test_an_expert_without_a_device_is_an_error():
    with pytest.raises(ValueError, match="without a device"):
        B.expert_device_tokens(np.ones(4), np.zeros((4, 2), dtype=bool))


def test_balancers_see_only_the_past():
    """Same history, different future: same placements up to that point."""
    rng = np.random.default_rng(0)
    a = rng.integers(0, 100, (24, 16))
    b = a.copy()
    b[12:] = rng.integers(0, 100, (12, 16))
    for make in (lambda: B.Replicate(4, 4), lambda: B.Rebalance(4, 4, SinceShift())):
        x, y = make(), make()
        for s in range(13):
            assert np.array_equal(x.placement(a[:s], 4), y.placement(b[:s], 4))
