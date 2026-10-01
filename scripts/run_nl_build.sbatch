#!/bin/bash
#SBATCH --job-name=cs6013-nlbuild
#SBATCH --partition=a40
#SBATCH --qos=a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=10:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
#
# Build one near_lossless_submission arm: compress -> measure -> decompress.
#   TAG  arm name; bit widths come from CS6013_BITS_{ATTN,MLP,EMB}, CS6013_ROTATE
set -euo pipefail
export PATH=/opt/slurm/bin:$PATH
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cd "$HOME/CS6013"
PY="$HOME/CS6013/.venv/bin/python"
TAG="${TAG:?TAG required}"
CKPT="$(ls -d $HOME/.cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots/*/ | head -1)"
OUT="$HOME/cs6013_work/nl/${TAG}"
HF_OUT="$HOME/cs6013_work/nl/${TAG}_hf"
mkdir -p "$OUT" logs
echo "=== node: $(hostname) job=${SLURM_JOB_ID:-none} tag=$TAG bits a=${CS6013_BITS_ATTN:-6} m=${CS6013_BITS_MLP:-6} e=${CS6013_BITS_EMB:-8} rot=${CS6013_ROTATE:-0} ==="
START=$(date +%s)
( cd "${SUB_DIR:-near_lossless_submission}" && "$PY" compress.py --model_name Qwen-3.5-4B --checkpoint_path "$CKPT" --output_path "$OUT" )
echo "=== compress done in $(( $(date +%s) - START ))s ==="
"$PY" scripts/nl_size.py "$OUT/compressed.pt" | tee "$OUT/size.txt"
rm -rf "$HF_OUT"
( cd "${SUB_DIR:-near_lossless_submission}" && "$PY" decompress.py --model_name Qwen-3.5-4B --checkpoint_path "$OUT" --output_path "$HF_OUT" )
ls -la "$HF_OUT"
echo "=== BUILD_OK $TAG ==="
