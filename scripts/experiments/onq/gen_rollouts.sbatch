#!/bin/bash
#SBATCH --job-name=cs6013-onq-roll
#SBATCH --partition=a40
#SBATCH --qos=a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
# Rollouts from the frozen 10% student on MATH train Level 4-5 problems. Sampling matches OnQ: temperature 1.
set -euo pipefail
source "$HOME/CS6013/scripts/experiments/onq/env.sh"
$W/vllm_venv/bin/python scripts/tenpct/gen_onpolicy.py --model $W/nl/t10_T1_R2_hf --source math_hard --n 1500 \
  --max-tokens 8192 --out "$ROLLOUTS"
echo "=== ROLLOUTS_OK ==="
