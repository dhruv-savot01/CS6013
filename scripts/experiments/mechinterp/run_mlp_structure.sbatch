#!/bin/bash
#SBATCH --job-name=cs6013-mlp
#SBATCH --partition=l40
#SBATCH --qos=l40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=10:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
set -euo pipefail
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$HOME/CS6013"
echo "=== node: $(hostname) job=${SLURM_JOB_ID:-none} ==="
.venv/bin/python scripts/experiments/mechinterp/mlp_structure.py
