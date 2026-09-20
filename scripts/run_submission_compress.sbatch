#!/bin/bash
#SBATCH --job-name=cs6013-subcompress
#SBATCH --partition=a40
#SBATCH --qos=a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
#
# Run a self-contained submission folder's compress.py end-to-end against a
# local base-model checkpoint (no network access assumed at run time, beyond
# the calibration dataset fetch which compress.py does on its own).
#
#   SUB_DIR      absolute path to the Submission0N/ folder (has compress.py)
#   CKPT_PATH    local Qwen3.5-4B checkpoint directory (HF cache snapshot)
#   OUT_PATH     where to write the compressed checkpoint directory

set -euo pipefail
export PATH=/opt/slurm/bin:$PATH
export HF_HUB_OFFLINE=0 TOKENIZERS_PARALLELISM=false
cd "$HOME/CS6013"

PY="$HOME/CS6013/.venv/bin/python"
SUB_DIR="${SUB_DIR:?SUB_DIR required}"
CKPT_PATH="${CKPT_PATH:?CKPT_PATH required}"
OUT_PATH="${OUT_PATH:?OUT_PATH required}"
MODEL_NAME="${MODEL_NAME:-Qwen-3.5-4B}"

echo "=== node: $(hostname) job=${SLURM_JOB_ID:-none} sub=${SUB_DIR} ==="
nvidia-smi --query-gpu=name,memory.total --format=csv || true

mkdir -p "$OUT_PATH" logs
cd "$SUB_DIR"
"$PY" compress.py --model_name "$MODEL_NAME" --checkpoint_path "$CKPT_PATH" --output_path "$OUT_PATH"
echo "=== compress done: ${OUT_PATH} ==="
ls -la "$OUT_PATH"
