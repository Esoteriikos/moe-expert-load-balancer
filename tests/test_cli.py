import csv
import json

import numpy as np
from click.testing import CliRunner

from moe_lb.cli import main
from moe_lb.trace import Trace, TraceMeta


def invoke(*args):
    return CliRunner().invoke(main, [str(a) for a in args])


def test_run_on_generated_loads(tmp_path):
    out = tmp_path / "r.json"
    res = invoke("run", "--alpha", 1, "--steps", 16, "--layers", 1, "--json", out)
    assert res.exit_code == 0, res.output
    assert "skew costs static placement" in res.output
    report = json.loads(out.read_text())
    assert report["rows"][0]["policy"] == "static"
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


def small_trace(tmp_path):
    picks = np.random.default_rng(0).integers(0, 8, (512, 2, 2))
    meta = TraceMeta("some/model", 8, 2, 64, 32, "unit", [0, 1])
    Trace(meta, np.zeros(512), np.arange(512), picks).write(tmp_path / "t.parquet")
    return tmp_path / "t.parquet"


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


GRID = ["--alpha", 1, "--load", "steady", "--load", "drift", "--seeds", 1, "--steps", 16]
GRID += ["--tokens-per-step", 16, "--devices", 4]


def test_sweep_covers_every_combination(tmp_path):
    out = tmp_path / "s.csv"
    args = ["--trace", small_trace(tmp_path), "--device", "h100-ib", "--every", 2, "--every", 4]
    res = invoke("sweep", *args, *GRID, "--out", out)
    assert res.exit_code == 0, res.output
    rows = read(out)
    assert len(rows) == 3 * 2 * 11  # sources, periods, policies and references
    assert {r["source"] for r in rows} == {
        "some/model unit",
        "generated alpha=1 steady seed=0",
        "generated alpha=1 drift seed=0",
    }
    assert all(float(r["vs_static"]) == 1 for r in rows if r["policy"] == "static")


def test_stress_covers_every_scenario(tmp_path):
    out = tmp_path / "s.csv"
    res = invoke("stress", "--trace", small_trace(tmp_path), *GRID, "--out", out)
    assert res.exit_code == 0, res.output
    seen = {(r["source"].split()[0], r["scenario"]) for r in read(out)}
    always = {
        "device lost",
        "8 steps late",
        "link half",
        "link double",
        "compute half",
        "compute double",
    }
    assert {s for kind, s in seen if kind == "generated"} == always | {
        "burst 4 steps",
        "burst 32 steps",
    }
    assert {s for kind, s in seen if kind == "some/model"} == always
    lost = [r for r in read(out) if r["scenario"] == "device lost" and r["policy"] == "static"]
    assert all(float(r["stall_s"]) > 0 for r in lost)


def test_experiments_need_a_source():
    assert invoke("sweep").exit_code == 2
    assert invoke("stress").exit_code == 2
