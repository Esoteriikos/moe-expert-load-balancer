"""Command line entry point."""

from __future__ import annotations

import json
import subprocess
from dataclasses import asdict
from pathlib import Path

import click

from . import __version__
from .costs import PRESETS, ExpertShape, device_costs
from .experiments import (
    SYNTHETIC_SHAPE,
    SYNTHETIC_TOP_K,
    Generated,
    Recorded,
    run_decision_time,
    run_stress,
    run_sweep,
    write_csv,
)
from .run import RunConfig, compare, format_table, lost_to_skew
from .synth import LOADS, synthetic_loads
from .trace import Trace


def git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


@click.group()
@click.version_option(__version__)
def main() -> None:
    """Compare expert placement policies for mixture-of-experts models."""


@main.command()
@click.option("--trace", type=click.Path(path_type=Path, exists=True), help="Recorded trace.")
@click.option("--alpha", type=float, help="Generate loads with this skew: 0 even, 1 strong.")
@click.option("--drift-every", default=0, show_default=True, help="With --alpha: steps per shift.")
@click.option("--experts", default=32, show_default=True, help="With --alpha.")
@click.option("--layers", default=4, show_default=True, help="With --alpha.")
@click.option("--steps", default=64, show_default=True, help="With --alpha.")
@click.option(
    "--order",
    type=click.Choice(["sequential", "shuffled"]),
    default="sequential",
    show_default=True,
    help="With --trace: how tokens are batched.",
)
@click.option("--seed", default=0, show_default=True)
@click.option("--tokens-per-step", default=4096, show_default=True)
@click.option("--devices", default=4, show_default=True, help="Number of devices.")
@click.option("--device", default="h100-nvlink", show_default=True, help=", ".join(PRESETS))
@click.option("--extra-slots", default=4, show_default=True, help="Replica slots per layer.")
@click.option("--every", default=8, show_default=True, help="Steps between rebalances.")
@click.option("--window", default=8, show_default=True, help="Steps of history used.")
@click.option("--capacity-factor", default=1.25, show_default=True)
@click.option("--json", "json_out", type=click.Path(path_type=Path), help="Also write JSON here.")
def run(
    trace: Path | None,
    alpha: float | None,
    drift_every: int,
    experts: int,
    layers: int,
    steps: int,
    order: str,
    seed: int,
    tokens_per_step: int,
    devices: int,
    device: str,
    extra_slots: int,
    every: int,
    window: int,
    capacity_factor: float,
    json_out: Path | None,
) -> None:
    """Replay one load through every balancer and compare step times."""
    if (trace is None) == (alpha is None):
        raise click.UsageError("give exactly one of --trace and --alpha")
    if trace is not None:
        t = Trace.read(trace)
        loads = t.loads(tokens_per_step, order, seed)
        shape = ExpertShape(t.meta.hidden_size, t.meta.expert_intermediate_size)
        source = f"{t.meta.model} on {t.meta.texts}, {order}"
    else:
        loads = synthetic_loads(
            steps, layers, experts, tokens_per_step, SYNTHETIC_TOP_K, alpha, drift_every, seed
        )
        shape = SYNTHETIC_SHAPE
        source = f"generated loads, alpha={alpha:g}, drift_every={drift_every}, seed={seed}"
    try:
        dev = device_costs(device)
    except ValueError as e:
        raise click.BadParameter(str(e), param_hint="--device") from e
    cfg = RunConfig(devices, extra_slots, every, window, capacity_factor)
    rows = compare(loads, shape, dev, cfg)
    click.echo(source)
    click.echo(
        f"{loads.shape[0]} steps x {loads.shape[1]} layers x {loads.shape[2]} experts, "
        f"{tokens_per_step} tokens/step, {devices} x {dev.name}"
    )
    click.echo(f"skew costs static placement {lost_to_skew(rows):.1%} of its throughput\n")
    click.echo(format_table(rows))
    if json_out:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "source": source,
            "tokens_per_step": tokens_per_step,
            "shape": asdict(shape),
            "device": asdict(dev),
            "config": asdict(cfg),
            "commit": git_commit(),
            "lost_to_skew": lost_to_skew(rows),
            "rows": rows,
        }
        json_out.write_text(json.dumps(report, indent=2) + "\n")
        click.echo(f"\nwrote {json_out}")


def _sources(traces: tuple[Path, ...], alphas: tuple[float, ...], loads: tuple[str, ...], **kw):
    if not traces and not alphas:
        raise click.UsageError("give at least one --trace or --alpha")
    generated = [Generated(a, load, **kw) for a in alphas for load in loads]
    return [Recorded(p) for p in traces] + generated


def _source_options(f):
    for option in reversed(
        [
            click.option(
                "--trace",
                "traces",
                type=click.Path(path_type=Path, exists=True),
                multiple=True,
                help="Recorded trace.",
            ),
            click.option("--alpha", "alphas", type=float, multiple=True, help="Generated load."),
            click.option(
                "--load",
                "loads",
                type=click.Choice(list(LOADS)),
                multiple=True,
                default=tuple(LOADS),
                help="With --alpha: how the load changes over time. Default: all.",
            ),
            click.option("--seeds", default=3, show_default=True, help="With --alpha."),
            click.option("--steps", default=96, show_default=True, help="With --alpha."),
            click.option(
                "--tokens-per-step",
                type=int,
                multiple=True,
                default=(1024, 4096),
                show_default=True,
            ),
            click.option("--devices", type=int, multiple=True, default=(4, 8), show_default=True),
        ]
    ):
        f = option(f)
    return f


@main.command()
@_source_options
@click.option("--device", multiple=True, default=("h100-nvlink", "h100-ib"), show_default=True)
@click.option("--every", type=int, multiple=True, default=(8, 32), show_default=True)
@click.option("--out", type=click.Path(path_type=Path), default=Path("results/sweep.csv"))
def sweep(
    traces, alphas, loads, seeds, steps, tokens_per_step, devices, device, every, out
) -> None:
    """Compare every policy over all combinations of the options, into one CSV.

    Options can be repeated.
    """
    sources = _sources(traces, alphas, loads, seeds=seeds, steps=steps)
    rows = run_sweep(sources, tokens_per_step, devices, device, every)
    write_csv(out, [{**r, "commit": git_commit()} for r in rows])
    ratios: dict[str, list[float]] = {}
    for r in rows:
        ratios.setdefault(r["policy"], []).append(r["vs_static"])
    for policy, x in ratios.items():
        click.echo(
            f"{policy:20} step time vs static: mean {sum(x) / len(x):.3f}, "
            f"range {min(x):.3f} to {max(x):.3f}, slower in {sum(v > 1 for v in x)} of {len(x)}"
        )
    click.echo(f"wrote {out}: {len(rows)} rows")


@main.command()
@_source_options
@click.option("--device", default="h100-nvlink", show_default=True)
@click.option("--out", type=click.Path(path_type=Path), default=Path("results/stress.csv"))
def stress(traces, alphas, loads, seeds, steps, tokens_per_step, devices, device, out) -> None:
    """Lose a device, decide late, burst onto one expert, plan with wrong hardware figures."""
    sources = _sources(traces, alphas, loads, seeds=seeds, steps=steps)
    rows = run_stress(sources, tokens_per_step, devices, device)
    write_csv(out, [{**r, "commit": git_commit()} for r in rows])
    means: dict[tuple[str, str], list[float]] = {}
    for r in rows:
        means.setdefault((r["scenario"], r["policy"]), []).append(r["vs_static"])
    for (scenario, policy), x in means.items():
        click.echo(f"{scenario:18} {policy:20} step time vs static {sum(x) / len(x):.3f}")
    click.echo(f"wrote {out}: {len(rows)} rows")


@main.command("decision-time")
@click.option("--out", type=click.Path(path_type=Path), default=Path("results/decision_time.csv"))
def decision_time(out: Path) -> None:
    """Time how long each policy takes to choose a placement for one layer."""
    rows = run_decision_time()
    write_csv(out, [{**r, "commit": git_commit()} for r in rows])
    for r in rows:
        click.echo(
            f"{r['experts']:4} experts {r['devices']:3} devices {r['policy']:20} "
            f"median {r['median_ms']:.2f} ms, p99 {r['p99_ms']:.2f} ms"
        )
    click.echo(f"wrote {out}")


def require_cuda() -> None:
    try:
        import torch
    except ImportError as e:
        raise click.ClickException("this command needs PyTorch: uv sync --group gpu") from e
    if not torch.cuda.is_available():
        raise click.ClickException("this command needs a CUDA GPU")


@main.command()
@click.option("--model", default="ibm-granite/granite-3.1-1b-a400m-base", show_default=True)
@click.option(
    "--texts",
    type=click.Choice(["wikitext2", "imdb"]),
    multiple=True,
    default=("wikitext2",),
    show_default=True,
    help="Repeat to alternate between text sets.",
)
@click.option("--block", default=64, show_default=True, help="Sequences per turn when alternating.")
@click.option("--sequences", default=512, show_default=True)
@click.option("--seq-len", default=512, show_default=True, help="Tokens per sequence.")
@click.option("--batch-size", default=8, show_default=True, help="Sequences per forward pass.")
@click.option("--out", type=click.Path(path_type=Path), help="Default: data/traces/MODEL_TEXTS.")
def trace(
    model: str,
    texts: tuple[str, ...],
    block: int,
    sequences: int,
    seq_len: int,
    batch_size: int,
    out: Path | None,
) -> None:
    """Run an MoE model on the GPU and record where its routers send every token."""
    require_cuda()
    from .tracing import record

    out = out or Path("data/traces") / f"{model.split('/')[-1]}_{'+'.join(texts)}.parquet"
    t = record(model, list(texts), sequences, seq_len, batch_size, block)
    t.write(out)
    click.echo(f"wrote {out}: {len(t)} tokens, {t.meta.num_layers} MoE layers")


@main.command()
@click.option("--trace", type=click.Path(path_type=Path, exists=True), required=True)
@click.option("--device", default="h100-nvlink", show_default=True, help=", ".join(PRESETS))
@click.option("--devices", default=4, show_default=True, help="Devices to place experts on.")
@click.option("--tokens-per-step", default=4096, show_default=True)
@click.option("--steps", default=8, show_default=True, help="Trace steps to time.")
@click.option("--repeats", default=20, show_default=True, help="Timings per case; median kept.")
@click.option("--out", type=click.Path(path_type=Path), default=Path("results/validation.json"))
def validate(
    trace: Path,
    device: str,
    devices: int,
    tokens_per_step: int,
    steps: int,
    repeats: int,
    out: Path,
) -> None:
    """Time real expert weights on the GPU and compare with the predicted step times.

    Run directly, it compares compute only. Under torchrun with one GPU per device it
    includes the all-to-all:

    torchrun --nproc-per-node 4 --no-python moe-lb validate --trace T --devices 4
    """
    require_cuda()
    from .validate import validate_on_cuda

    try:
        dev = device_costs(device)
        report = validate_on_cuda(Trace.read(trace), dev, devices, tokens_per_step, steps, repeats)
    except ValueError as e:
        raise click.ClickException(str(e)) from e
    if report is None:  # not rank 0
        return
    report = {"commit": git_commit(), "constants": asdict(dev), **report}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    ratio, absolute = report["ratio_error"], report["absolute_error"]
    click.echo(f"{report['gpu']}, transfer included: {report['includes_transfer']}")
    click.echo(f"step time ratio error: mean {ratio['mean']:.1%}, max {ratio['max']:.1%}")
    click.echo(f"step time error: mean {absolute['mean']:.1%}, max {absolute['max']:.1%}")
    click.echo(f"wrote {out}")


if __name__ == "__main__":
    main()
