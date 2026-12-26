# GPU runbook

Commands that need a CUDA machine, in order, with the README row each one fills. Run times are estimates.

**Hardware:** steps 1 to 5 need one GPU with 24 GB of memory. Step 6 needs four GPUs in one machine, linked by NVLink. All need a CUDA 12.6 or newer driver. Linux is preferred.

`--no-sync` matters: a plain `uv run` would remove the `gpu` dependency group.

## 1. Install

```bash
git clone https://github.com/Esoteriikos/moe-expert-load-balancer
cd moe-expert-load-balancer
uv sync --group gpu
```

About 5 minutes, mostly downloads. Fills no row.

## 2. GPU tests

```bash
uv run --no-sync pytest -m gpu
```

About 3 minutes with the Granite download (2.7 GB). Nothing may be skipped. Fills no row.

## 3. Record traces

```bash
uv run --no-sync moe-lb trace --texts wikitext2
uv run --no-sync moe-lb trace --texts imdb
uv run --no-sync moe-lb trace --texts wikitext2 --model allenai/OLMoE-1B-7B-0924
uv run --no-sync moe-lb trace --texts imdb --model allenai/OLMoE-1B-7B-0924
```

About 15 minutes, mostly the OLMoE download (14 GB). Writes `data/traces/*.parquet`. The steps below read them.

## 4. Throughput under skew

```bash
uv run --no-sync moe-lb sweep --out results/sweep.csv \
  --trace data/traces/granite-3.1-1b-a400m-base_wikitext2.parquet \
  --trace data/traces/granite-3.1-1b-a400m-base_imdb.parquet \
  --trace data/traces/OLMoE-1B-7B-0924_wikitext2.parquet \
  --trace data/traces/OLMoE-1B-7B-0924_imdb.parquet
```

About 20 minutes, no GPU used. Fills "Throughput under skew", one row per trace, from the CSV rows with `devices=4`, `device=h100-nvlink`, `tokens_per_step=4096`, `every=8`.

## 5. Predicted against measured compute

```bash
uv run --no-sync moe-lb validate --device h100-nvlink --out results/validation_1gpu.json \
  --trace data/traces/granite-3.1-1b-a400m-base_wikitext2.parquet
```

About 2 minutes. Fills "Compute, one GPU". Set `--device` to the GPU in use: a preset, or a JSON file with its published peaks (the fields of `DeviceCosts` in `src/moe_lb/costs.py`).

## 6. Predicted against measured compute and transfer

```bash
uv run --no-sync torchrun --nproc-per-node 4 --no-python moe-lb validate \
  --device h100-nvlink --devices 4 --out results/validation_4gpu.json \
  --trace data/traces/granite-3.1-1b-a400m-base_wikitext2.parquet
```

About 2 minutes. Fills "Compute and NCCL all-to-all, four GPUs".
