"""Command line entry point."""

from __future__ import annotations

import csv
import itertools
import json
import subprocess
from dataclasses import asdict
from pathlib import Path

import click

from . import __version__
from .costs import PRESETS, ExpertShape, device_costs
from .run import RunConfig, compare, format_table, lost_to_skew
from .synth import synthetic_loads
from .trace import Trace

# Generated loads use the expert shape of Granite 3.1 1B-A400M, the default trace model.
SYNTHETIC_SHAPE = ExpertShape(hidden=1024, intermediate=512)
SYNTHETIC_TOP_K = 8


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
@click.option("--alpha", type=float, help="Generate loads with this Zipf exponent instead.")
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
        source = f"generated loads, Zipf alpha={alpha:g}, drift_every={drift_every}, seed={seed}"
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


@main.command()
@click.option("--trace", "traces", type=click.Path(path_type=Path, exists=True), multiple=True)
@click.option("--alpha", "alphas", type=float, multiple=True, help="Generated loads.")
@click.option("--drift-every", default=0, show_default=True, help="With --alpha.")
@click.option("--steps", default=128, show_default=True, help="With --alpha.")
@click.option("--tokens-per-step", type=int, multiple=True, default=(1024, 4096), show_default=True)
@click.option("--devices", type=int, multiple=True, default=(4, 8), show_default=True)
@click.option("--device", multiple=True, default=("h100-nvlink", "h100-ib"), show_default=True)
@click.option("--every", type=int, multiple=True, default=(4, 8, 32), show_default=True)
@click.option("--out", type=click.Path(path_type=Path), default=Path("results/sweep.csv"))
def sweep(
    traces: tuple[Path, ...],
    alphas: tuple[float, ...],
    drift_every: int,
    steps: int,
    tokens_per_step: tuple[int, ...],
    devices: tuple[int, ...],
    device: tuple[str, ...],
    every: tuple[int, ...],
    out: Path,
) -> None:
    """Run every balancer over all combinations of the given options, into one CSV.

    Each option can be repeated. Reports how often each balancer is slower than static.
    """
    if not traces and not alphas:
        raise click.UsageError("give at least one --trace or --alpha")
    loaded = [Trace.read(p) for p in traces]
    commit = git_commit()
    records = []
    for tokens in tokens_per_step:
        sources = [
            (
                f"{t.meta.model} {t.meta.texts}",
                t.loads(tokens),
                ExpertShape(t.meta.hidden_size, t.meta.expert_intermediate_size),
            )
            for t in loaded
        ] + [
            (
                f"generated alpha={a:g} drift={drift_every}",
                synthetic_loads(steps, 4, 32, tokens, SYNTHETIC_TOP_K, a, drift_every),
                SYNTHETIC_SHAPE,
            )
            for a in alphas
        ]
        for (source, loads, shape), n, name, k in itertools.product(
            sources, devices, device, every
        ):
            # Replicas get one slot per device; history covers one period, at most 8 steps.
            cfg = RunConfig(num_devices=n, extra_slots=n, every=k, window=min(k, 8))
            rows = compare(loads, shape, device_costs(name), cfg)
            for r in rows:
                records.append(
                    {
                        "source": source,
                        "steps": len(loads),
                        "tokens_per_step": tokens,
                        "devices": n,
                        "device": name,
                        "every": k,
                        "lost_to_skew": lost_to_skew(rows),
                        **r,
                        "commit": commit,
                    }
                )
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, records[0])
        writer.writeheader()
        writer.writerows(records)
    ratios_of: dict[str, list[float]] = {}
    for r in records:
        ratios_of.setdefault(r["policy"], []).append(r["vs_static"])
    for policy, ratios in ratios_of.items():
        slower = sum(x > 1 for x in ratios)
        click.echo(
            f"{policy:20} step time vs static {min(ratios):.2f} to {max(ratios):.2f}, "
            f"slower in {slower} of {len(ratios)}"
        )
    click.echo(f"wrote {out}: {len(records)} rows")


def require_cuda() -> None:
    try:
        import torch
    except ImportError as e:
        raise click.ClickException("this command needs PyTorch: uv sync --group gpu") from e
    if not torch.cuda.is_available():
        raise click.ClickException("this command needs a CUDA GPU")


@main.command()
@click.option("--model", default="ibm-granite/granite-3.1-1b-a400m-base", show_default=True)
@click.option("--texts", type=click.Choice(["wikitext2", "imdb"]), default="wikitext2")
@click.option("--sequences", default=512, show_default=True)
@click.option("--seq-len", default=512, show_default=True, help="Tokens per sequence.")
@click.option("--batch-size", default=8, show_default=True, help="Sequences per forward pass.")
@click.option("--out", type=click.Path(path_type=Path), help="Default: data/traces/MODEL_TEXTS.")
def trace(
    model: str, texts: str, sequences: int, seq_len: int, batch_size: int, out: Path | None
) -> None:
    """Run an MoE model on the GPU and record where its routers send every token."""
    require_cuda()
    from .tracing import record

    out = out or Path("data/traces") / f"{model.split('/')[-1]}_{texts}.parquet"
    t = record(model, texts, sequences, seq_len, batch_size)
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
