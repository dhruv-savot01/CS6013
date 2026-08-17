#!/bin/bash
# Build the project venv on the cluster login node.
#
#   bash scripts/setup_env.sh
#
# Run this on the LOGIN node: compute nodes have no outbound network, so the
# model and dataset must be pulled into the HF cache from here too.

set -euo pipefail
cd "$(dirname "$0")/.."

uv venv --python 3.12 .venv

# The GPU nodes run driver 570.86 (CUDA 12.8). torch's default wheel is built
# against CUDA 13.0, which needs driver >= 580 and fails on these nodes, so
# pin the cu128 build explicitly.
uv pip install --python .venv/bin/python \
  --index-url https://download.pytorch.org/whl/cu128 torch
uv pip install --python .venv/bin/python transformers datasets accelerate

# Warm the HF cache while we still have network.
.venv/bin/python - <<'PYEOF'
from huggingface_hub import snapshot_download
from datasets import load_dataset

snapshot_download("Qwen/Qwen3-4B-Instruct-2507")

# Eval benchmark: MMLU-Pro, `math` category.
load_dataset("TIGER-Lab/MMLU-Pro", split="test")

# GPTQ calibration corpus. GSM8K train is math-domain (matching the target
# benchmark) and disjoint from MMLU-Pro, so calibrating on it does not leak
# the test set.
load_dataset("openai/gsm8k", "main", split="train")
print("cache warm")
PYEOF

.venv/bin/python -c "import torch; print('torch', torch.__version__, torch.version.cuda)"
