#!/bin/bash
#SBATCH --job-name=cs6013-cgen
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=10:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
set -euo pipefail
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0
cd "$HOME/CS6013"
$HOME/cs6013_work/vllm_venv/bin/python scripts/concise/gen_traces.py --shard "${SHARD:?}" --nshards "${NSHARDS:?}" \
  --out "$HOME/cs6013_work/concise/raw_${SHARD}.pt"
echo "=== GEN_OK $SHARD ==="
