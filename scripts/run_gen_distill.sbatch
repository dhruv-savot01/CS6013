#!/bin/bash
#SBATCH --job-name=cs6013-gendistill
#SBATCH --partition=a40
#SBATCH --qos=a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=10:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
set -euo pipefail
export PATH=/opt/slurm/bin:$PATH
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0
cd "$HOME/CS6013"
mkdir -p "$HOME/cs6013_work/distill" logs
"$HOME/cs6013_work/vllm_venv/bin/python" scripts/gen_distill_traces.py --n 6000 --out "$HOME/cs6013_work/distill/traces.pt"
echo "=== GENDISTILL_OK ==="
