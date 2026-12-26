import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from moe_lb.trace import Trace, TraceMeta


@pytest.fixture
def trace():
    rng = np.random.default_rng(0)
    tokens, layers, experts, top_k = 30, 2, 8, 3
    picks = rng.random((tokens, layers, experts)).argsort(axis=-1)[..., :top_k]
    meta = TraceMeta("m", experts, top_k, 16, 8, "unit", [0, 2], "2026-01-01", {"seed": 0})
    return Trace(meta, np.repeat(np.arange(3), 10), np.tile(np.arange(10), 3), picks)


def test_parquet_round_trip(trace, tmp_path):
    trace.write(tmp_path / "sub" / "t.parquet")
    back = Trace.read(tmp_path / "sub" / "t.parquet")
    assert back.meta == trace.meta
    for name in ("seq", "pos", "experts"):
        assert np.array_equal(getattr(back, name), getattr(trace, name))


def test_other_parquet_files_are_rejected(tmp_path):
    pq.write_table(pa.table({"a": [1]}), tmp_path / "x.parquet")
    with pytest.raises(ValueError, match="not a routing trace"):
        Trace.read(tmp_path / "x.parquet")


def test_loads_match_a_direct_count(trace):
    loads = trace.loads(7)
    assert loads.shape == (4, 2, 8)  # 30 tokens: four full steps, two tokens left over
    for s in range(4):
        for layer in range(2):
            picks = trace.experts[s * 7 : (s + 1) * 7, layer].reshape(-1)
            assert loads[s, layer].tolist() == [int((picks == e).sum()) for e in range(8)]


def test_shuffling_keeps_totals_and_changes_steps(trace):
    a, b = trace.loads(10), trace.loads(10, "shuffled")
    assert np.array_equal(a.sum(axis=0), b.sum(axis=0))
    assert not np.array_equal(a, b)


def test_bad_input_is_rejected(trace):
    with pytest.raises(ValueError, match="fewer than one step"):
        trace.loads(31)
    with pytest.raises(ValueError, match="outside"):
        Trace(trace.meta, trace.seq, trace.pos, trace.experts + 8)
    with pytest.raises(ValueError, match="shape"):
        Trace(trace.meta, trace.seq, trace.pos, trace.experts[:, :1])
