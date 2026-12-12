#!/bin/bash
#SBATCH --job-name=cs6013-chan
#SBATCH --partition=a40
#SBATCH --qos=a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
set -euo pipefail
cd "$HOME/CS6013"
THREADS=8 OMP_NUM_THREADS=8 .venv/bin/python scripts/experiments/mechinterp/analyze_channels.py \
  --fisher "${FISHER:-$HOME/cs6013_work/mechinterp/fisher.pt}" --channels "${CHANNELS:-1}"
echo "=== ANALYZE_OK ==="
