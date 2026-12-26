import csv
import json

import numpy as np
from click.testing import CliRunner

from moe_lb.cli import main
from moe_lb.run import POLICIES
from moe_lb.trace import Trace, TraceMeta


def invoke(*args):
    return CliRunner().invoke(main, [str(a) for a in args])


def test_run_on_generated_loads(tmp_path):
    out = tmp_path / "r.json"
    res = invoke("run", "--alpha", 1, "--steps", 16, "--layers", 1, "--json", out)
    assert res.exit_code == 0, res.output
    assert "skew costs static placement" in res.output
    report = json.loads(out.read_text())
    assert report["rows"][0]["balancer"] == "static"
    assert 0 < report["lost_to_skew"] < 1


def test_run_on_a_trace(tmp_path):
    picks = np.random.default_rng(0).integers(0, 8, (256, 2, 2))
    meta = TraceMeta("some/model", 8, 2, 64, 32, "unit", [0, 1])
    Trace(meta, np.zeros(256), np.arange(256), picks).write(tmp_path / "t.parquet")
    res = invoke("run", "--trace", tmp_path / "t.parquet", "--tokens-per-step", 16)
    assert res.exit_code == 0, res.output
    assert "some/model on unit" in res.output
    assert "16 steps x 2 layers x 8 experts" in res.output


def test_run_needs_one_source():
    assert invoke("run").exit_code == 2
    assert invoke("run", "--alpha", 1, "--device", "tpu").exit_code == 2


def test_sweep_covers_every_combination(tmp_path):
    picks = np.random.default_rng(0).integers(0, 8, (256, 2, 2))
    meta = TraceMeta("some/model", 8, 2, 64, 32, "unit", [0, 1])
    Trace(meta, np.zeros(256), np.arange(256), picks).write(tmp_path / "t.parquet")
    out = tmp_path / "s.csv"
    args = ["sweep", "--trace", tmp_path / "t.parquet", "--alpha", 1, "--steps", 12, "--out", out]
    args += ["--tokens-per-step", 16, "--tokens-per-step", 32, "--devices", 4]
    args += ["--device", "h100-ib", "--every", 2, "--every", 4]
    res = invoke(*args)
    assert res.exit_code == 0, res.output
    with out.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2 * 2 * 2 * len(POLICIES)  # sources, batch sizes, periods, policies
    assert {r["source"] for r in rows} == {"some/model unit", "generated alpha=1 drift=0"}
    assert all(float(r["vs_static"]) == 1 for r in rows if r["policy"] == "static")
    assert "slower in 0 of 8" in res.output  # static against itself


def test_sweep_needs_a_source():
    assert invoke("sweep").exit_code == 2
