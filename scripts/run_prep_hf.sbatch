#!/bin/bash
#SBATCH --job-name=cs6013-prephf
#SBATCH --partition=a40
#SBATCH --qos=a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
# Stage + verify the Midsem HF checkpoints (no training, no evaluation).
set -euo pipefail
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cd "$HOME/CS6013"
"$HOME/CS6013/.venv/bin/python" scripts/prep_hf_upload.py ${TIERS:-20 40 10}
