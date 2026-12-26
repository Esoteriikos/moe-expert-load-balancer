"""Print the tables of docs/writeup.md from the CSV files in results/.

uv run python scripts/tables.py results/sweep_generated.csv results/stress_generated.csv
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

Row = dict[str, str]


def read(path: str) -> list[Row]:
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def table(rows: list[Row], group, value: str = "vs_static", per: str = "policy") -> str:
    """Mean of ``value`` per policy (rows) and per ``group(row)`` (columns)."""
    cells: dict[tuple[str, str], list[float]] = defaultdict(list)
    for r in rows:
        cells[r[per], group(r)].append(float(r[value]))
    names, columns = (list(dict.fromkeys(k[i] for k in cells)) for i in (0, 1))
    lines = [f"| {per} | " + " | ".join(columns) + " |", "|---|" + "---:|" * len(columns)]
    for name in names:
        means = [sum(x) / len(x) for x in (cells[name, c] for c in columns)]
        lines.append(f"| {name} | " + " | ".join(f"{m:.3f}" for m in means) + " |")
    return "\n".join(lines)


def spread(rows: list[Row]) -> str:
    """Mean, range and losses against static, per policy."""
    ratios: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        ratios[r["policy"]].append(float(r["vs_static"]))
    lines = ["| policy | mean | best | worst | slower than static |", "|---|---:|---:|---:|---:|"]
    for name, x in ratios.items():
        slower = sum(v > 1 for v in x)
        mean = sum(x) / len(x)
        lines.append(
            f"| {name} | {mean:.3f} | {min(x):.3f} | {max(x):.3f} | {slower} of {len(x)} |"
        )
    return "\n".join(lines)


def load_name(r: Row) -> str:
    return r["source"].split()[2] if r["source"].startswith("generated") else r["source"]


def main(sweep: str, stress: str) -> None:
    rows = read(sweep)
    settings = sum(r["policy"] == "static" for r in rows)
    print(f"## Step time against static, all {settings} settings\n\n{spread(rows)}\n")
    for title, group in (
        ("load", load_name),
        ("tokens per step", lambda r: r["tokens_per_step"]),
        ("skew", lambda r: r["source"].split()[1]),
        ("link", lambda r: r["device"]),
        ("devices", lambda r: r["devices"]),
        ("period", lambda r: r["every"]),
    ):
        print(f"## Step time against static, by {title}\n\n{table(rows, group)}\n")
    rows = read(stress)
    print(f"## Stress\n\n{table(rows, lambda r: r['scenario'])}\n")
    lost = [r for r in rows if r["scenario"] == "device lost"]
    us = [
        {"policy": r["policy"], "when": k, "us": str(float(r[k]) * 1e6)}
        for r in lost
        for k in ("before_s", "stall_s", "next_16_s", "last_16_s")
    ]
    print(f"## Device lost, microseconds\n\n{table(us, lambda r: r['when'], 'us')}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
