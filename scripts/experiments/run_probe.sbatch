#!/bin/bash
#SBATCH --job-name=cs6013-probe
#SBATCH --partition=a40
#SBATCH --qos=a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
#
# Fast quantization-policy probe (KL vs bf16 + perplexity). Minutes, not the
# ~25 GPU-hours a MATH-500 arm costs, so hypotheses can actually be tested.
#
#   sbatch scripts/experiments/run_probe.sbatch "--policies all,no_gates --bits 4"

set -euo pipefail
export PATH=/opt/slurm/bin:$PATH
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cd "$HOME/CS6013"
echo "=== node: $(hostname) job=${SLURM_JOB_ID:-none} ==="
nvidia-smi --query-gpu=name,memory.total --format=csv || true
.venv/bin/python scripts/experiments/quant_probe.py ${1:-}
