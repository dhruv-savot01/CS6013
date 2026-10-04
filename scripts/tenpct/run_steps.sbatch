#!/bin/bash
#SBATCH --job-name=cs6013-t10steps
#SBATCH --partition=a40
#SBATCH --qos=a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
#
# Runs the bash step file STEPS (a copy is kept next to the log) on one GPU.
# Environment for steps: PY (main venv python), CKPT (bf16 snapshot), W (~/cs6013_work),
# PYTHONPATH includes the private fla kernels (~/cs6013_work/tenpct/pylib).
set -euo pipefail
export PATH=/opt/slurm/bin:$PATH
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CS6013_CALIB_FILE="${CS6013_CALIB_FILE:-$HOME/cs6013_work/calib/thinking_traces.pt}"
cd "$HOME/CS6013"
export PY="$HOME/CS6013/.venv/bin/python"
export CKPT="$(ls -d $HOME/.cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots/*/ | head -1)"
export W="$HOME/cs6013_work"
export FLA_PATH="$W/tenpct/pylib"
STEPS="${STEPS:?STEPS required}"
echo "=== node: $(hostname) job=${SLURM_JOB_ID:-none} steps=$STEPS ==="
cp "$STEPS" "logs/steps-${SLURM_JOB_ID:-none}.sh"
cat "$STEPS"
bash -euo pipefail "$STEPS"
echo "=== STEPS_OK ==="
