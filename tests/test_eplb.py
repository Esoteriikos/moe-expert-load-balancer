import sys
from pathlib import Path

import numpy as np
import pytest

from moe_lb import balancers as B
from moe_lb.synth import popularity


def upstream(counts, devices, extra):
    torch = pytest.importorskip("torch")
    sys.path.insert(0, str(Path(__file__).parent / "vendor" / "eplb"))
    from eplb import rebalance_experts

    slots = B.slots_per_device(len(counts), devices, extra)
    # Three groups on two nodes do not divide, which selects EPLB's global policy.
    expert_of, _, _ = rebalance_experts(
        torch.tensor(counts)[None], slots * devices, num_groups=3, num_nodes=2, num_gpus=devices
    )
    p = np.zeros((len(counts), devices), dtype=bool)
    for i, e in enumerate(expert_of[0].tolist()):
        p[e, i // slots] = True
    return p


@pytest.mark.parametrize("devices", [4, 8])
@pytest.mark.parametrize("extra", [0, 3, 8])
@pytest.mark.parametrize("alpha", [0.0, 1.0, 2.0])
def test_matches_deepseek_source(devices, extra, alpha):
    rng = np.random.default_rng(0)
    for _ in range(20):
        # Distinct loads: EPLB leaves the order of equal ones to an unstable sort.
        counts = rng.multinomial(1 << 14, popularity(32, alpha)) + rng.permutation(32) / 64
        if len(np.unique(counts)) < 32:
            continue
        assert np.array_equal(B.eplb_pack(counts, devices, extra), upstream(counts, devices, extra))


def test_every_expert_keeps_a_device():
    p = B.eplb_pack(np.arange(33.0), 4, 5)
    assert (p.sum(axis=1) >= 1).all()
    assert (p.sum(axis=0) <= B.slots_per_device(33, 4, 5)).all()
