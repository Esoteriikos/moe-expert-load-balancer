import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import torch.distributed as dist  # noqa: E402
import torch.multiprocessing as mp  # noqa: E402
from click.testing import CliRunner  # noqa: E402

from moe_lb import balancers as B  # noqa: E402
from moe_lb.cli import main  # noqa: E402
from moe_lb.costs import PRESETS  # noqa: E402
from moe_lb.trace import Trace, TraceMeta  # noqa: E402
from moe_lb.validate import (  # noqa: E402
    Exchange,
    exchange_plan,
    most_skewed_layer,
    run_experts,
    split_evenly,
    validate,
)


def test_split_evenly():
    assert split_evenly(10, 4).tolist() == [3, 3, 2, 2]
    assert split_evenly(10, 4, first=3).tolist() == [3, 2, 2, 3]


@pytest.mark.parametrize("extra", [0, 5])
def test_plan_moves_the_tokens_the_simulator_charges_for(extra):
    counts = np.random.default_rng(0).integers(0, 2000, 16)
    p = B.pack(counts, 4, extra)
    plan = exchange_plan(counts, p)
    assert np.array_equal(plan.sum(axis=(0, 1)), counts)
    assert not plan.sum(axis=0)[~p.T].any()  # nothing lands on a device without the expert
    for e in range(16):  # holders keep their own tokens
        for d in np.flatnonzero(p[e]):
            assert plan[d, :, e].sum() == plan[d, d, e]
    # Whole tokens differ from the simulator's fractions by rounding only.
    expected = B.expert_device_tokens(counts, p)
    assert np.abs(plan.sum(axis=0).T - expected).max() <= 4


def weights(experts=6, hidden=8, inter=4):
    g = torch.Generator().manual_seed(0)
    return (
        torch.randn(experts, 2 * inter, hidden, generator=g),
        torch.randn(experts, hidden, inter, generator=g),
    )


def test_run_experts_matches_the_transformers_module():
    transformers = pytest.importorskip("transformers")
    from transformers.models.granitemoe.modeling_granitemoe import GraniteMoeExperts

    config = transformers.GraniteMoeConfig(
        hidden_size=8, intermediate_size=4, num_local_experts=6, num_experts_per_tok=1
    )
    module = GraniteMoeExperts(config)
    module.gate_up_proj.data, module.down_proj.data = weights()
    tokens = [3, 0, 2, 5, 0, 1]
    x = torch.randn(11, 8)
    ids = torch.repeat_interleave(torch.arange(6), torch.tensor(tokens))[:, None]
    with torch.inference_mode():
        expected = module(x, ids, torch.ones(11, 1))
        got = run_experts(x, tokens, module.gate_up_proj, module.down_proj)
    assert torch.allclose(got, expected, atol=1e-5)


def _exchange_worker(rank, init, out_dir):
    dist.init_process_group("gloo", init_method=init, rank=rank, world_size=2)
    counts = np.array([9, 0, 4, 7, 1, 30])
    plan = exchange_plan(counts, B.add_replicas(counts, B.round_robin(6, 2), 2))
    gate_up, down = weights()
    x = torch.randn(int(plan[rank].sum()), 8, generator=torch.Generator().manual_seed(rank))
    got = Exchange(plan, rank, gate_up, down)(x)
    # Without any exchange: this rank's tokens are ordered by (destination, expert).
    parts = x.split(plan[rank].sum(axis=1).tolist())
    direct = [run_experts(p, t.tolist(), gate_up, down) for p, t in zip(parts, plan[rank])]
    ok = torch.allclose(got, torch.cat(direct), atol=1e-5)
    dist.destroy_process_group()
    (out_dir / f"{rank}").write_text(str(ok))


def test_exchange_returns_every_token_to_its_origin(tmp_path):
    init = (tmp_path / "rendezvous").as_uri()
    mp.spawn(_exchange_worker, (init, tmp_path), nprocs=2)
    assert [(tmp_path / str(r)).read_text() for r in range(2)] == ["True", "True"]


def skewed_trace(model="m", layers=2, tokens=512, experts=6):
    rng = np.random.default_rng(0)
    even = rng.integers(0, experts, (tokens, 1, 2))
    hot = np.where(rng.random((tokens, 1, 2)) < 0.6, 0, even)
    picks = np.concatenate([even] * (layers - 1) + [hot], axis=1)
    meta = TraceMeta(model, experts, 2, 8, 4, "generated", list(range(layers)))
    return Trace(meta, np.zeros(tokens), np.arange(tokens), picks)


def test_validate_report():
    trace = skewed_trace()
    assert most_skewed_layer(trace, 128) == 1
    r = validate(trace, 1, *weights(), PRESETS["h100-nvlink"], 2, 128, steps=2, repeats=1)
    assert [c["placement"] for c in r["cases"]] == ["static", "packed", "replicated"] * 2
    assert not r["includes_transfer"]
    assert r["cases"][0]["measured_ratio"] == r["cases"][0]["predicted_ratio"] == 1
    assert all(c["measured_s"] > 0 for c in r["cases"])
    assert set(r["ratio_error"]) == {"mean", "max"}


@pytest.mark.gpu
def test_validate_command(tmp_path):
    model = "ibm-granite/granite-3.1-1b-a400m-base"
    picks = skewed_trace(model, layers=24, tokens=4096, experts=32).experts
    meta = TraceMeta(model, 32, 2, 1024, 512, "generated", list(range(24)))
    Trace(meta, np.zeros(4096), np.arange(4096), picks).write(tmp_path / "t.parquet")
    out = tmp_path / "v.json"
    args = ["validate", "--trace", str(tmp_path / "t.parquet"), "--steps", "1", "--out", str(out)]
    res = CliRunner().invoke(main, args)
    assert res.exit_code == 0, res.output
    assert len(json.loads(out.read_text())["cases"]) == 3
