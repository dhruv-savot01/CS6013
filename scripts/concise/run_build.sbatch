#!/bin/bash
#SBATCH --job-name=cs6013-cbuild
#SBATCH --partition=a40
#SBATCH --qos=a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
set -euo pipefail
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cd "$HOME/CS6013"
.venv/bin/python scripts/concise/build_trimmed.py --out "$HOME/cs6013_work/concise/trimmed.pt"
echo "=== BUILD_OK ==="
