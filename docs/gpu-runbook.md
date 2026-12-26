# GPU runbook

Commands that need a CUDA machine, in order, with the file each one writes. Run times are estimates.

**Hardware:** steps 1 to 5 need one GPU with 24 GB of memory. Step 6 needs four GPUs in one machine, linked by NVLink. All need a CUDA 12.6 or newer driver. Linux is preferred.

`--no-sync` matters: a plain `uv run` would remove the `gpu` dependency group.

## 1. Install

```bash
git clone https://github.com/Esoteriikos/moe-expert-load-balancer
cd moe-expert-load-balancer
uv sync --group gpu
```

About 5 minutes, mostly downloads.

## 2. GPU tests

```bash
uv run --no-sync pytest -m gpu
```

About 3 minutes with the Granite download (2.7 GB). Nothing may be skipped.

## 3. Record traces

```bash
for model in ibm-granite/granite-3.1-1b-a400m-base allenai/OLMoE-1B-7B-0924; do
  uv run --no-sync moe-lb trace --model $model --texts wikitext2
  uv run --no-sync moe-lb trace --model $model --texts imdb
  uv run --no-sync moe-lb trace --model $model --texts wikitext2 --texts imdb
done
```

About 20 minutes, mostly the OLMoE download (14 GB). Writes six files, `data/traces/MODEL_TEXTS.parquet`. The last command of each round alternates between the two text sets every 64 sequences, so the load shifts as traffic changes.

## 4. Policies on recorded traces

```bash
traces=$(printf -- '--trace %s ' data/traces/*.parquet)
uv run --no-sync moe-lb sweep $traces --out results/sweep_recorded.csv
uv run --no-sync moe-lb stress $traces --out results/stress_recorded.csv
```

About 40 minutes on the CPU of an 8-core machine. Writes `results/sweep_recorded.csv` and `results/stress_recorded.csv`.

## 5. Predicted against measured compute

```bash
uv run --no-sync moe-lb validate --device h100-nvlink --out results/validation_1gpu.json \
  --trace data/traces/granite-3.1-1b-a400m-base_wikitext2.parquet
```

About 2 minutes. Writes `results/validation_1gpu.json`. Set `--device` to the GPU in use: a preset, or a JSON file with its published peaks (the fields of `DeviceCosts` in `src/moe_lb/costs.py`).

## 6. Predicted against measured compute and transfer

```bash
uv run --no-sync torchrun --nproc-per-node 4 --no-python moe-lb validate \
  --device h100-nvlink --devices 4 --out results/validation_4gpu.json \
  --trace data/traces/granite-3.1-1b-a400m-base_wikitext2.parquet
```

About 2 minutes. Writes `results/validation_4gpu.json`.
