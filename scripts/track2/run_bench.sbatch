#!/bin/bash
#SBATCH --job-name=cs6013-t2bench
#SBATCH --partition=a40
#SBATCH --qos=a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
set -euo pipefail
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1
cd "$HOME/CS6013"
nvidia-smi --query-gpu=name,memory.total,clocks.max.memory --format=csv
"$HOME/cs6013_work/vllm_venv/bin/python" scripts/track2/bench_kernels.py --out evaluation/results/track2_bench.json
echo "=== BENCH_OK ==="
