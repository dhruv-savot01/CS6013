#!/bin/bash
#SBATCH --job-name=cs6013-embonly
#SBATCH --partition=a40
#SBATCH --qos=a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
#
# Build the embedding-only b-bit arm (unless already built), then evaluate it on DATASET.
#   sbatch --export=ALL,BITS=3,DATASET=aime scripts/experiments/emb_only_grid.sbatch
set -euo pipefail
cd "$HOME/CS6013"
BITS="${BITS:?BITS required}"
export MODEL="$HOME/cs6013_work/emb_probe/e$BITS" TAG="emb_only_b$BITS"
[ -f "$MODEL/emb_only_report.json" ] || \
  "$HOME/cs6013_work/vllm_venv/bin/python" scripts/experiments/emb_only_grid.py --bits "$BITS" --out "$MODEL"
bash scripts/run_math500_vllm.sbatch
