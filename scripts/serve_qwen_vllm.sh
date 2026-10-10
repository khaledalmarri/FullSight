#!/usr/bin/env bash
# Dedicated Apple Silicon service; keep its dependencies outside Full Sight's venv.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1
export VLLM_NO_USAGE_STATS=1
export DO_NOT_TRACK=1
exec .venv-vllm/bin/vllm serve mlx-community/Qwen3-4B-Instruct-2507-4bit \
  --served-model-name fullsight-qwen --host 127.0.0.1 --port 8020 \
  --max-model-len 16384 --max-num-seqs 2 --gpu-memory-utilization 0.2
