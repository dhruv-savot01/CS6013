#!/bin/bash
#SBATCH --job-name=cs6013-arm
#SBATCH --partition=a40
#SBATCH --qos=a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
# POLICY, CLAMP: allocation policy. Builds the arm, then measures KL on held-out trace tokens.
set -euo pipefail
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CS6013_CALIB_FILE="$HOME/cs6013_work/calib/thinking_traces.pt"
cd "$HOME/CS6013"
PY=.venv/bin/python
D=scripts/experiments/mechinterp
W="$HOME/cs6013_work/mechinterp"
TAG="${POLICY:?}_c${CLAMP:-1.0}"
$PY $D/allocate.py --policy "$POLICY" --clamp "${CLAMP:-1.0}" --out "$W/alloc_$TAG.pt"
$PY $D/build_alloc40.py --alloc "$W/alloc_$TAG.pt" --out "$W/arms/$TAG"
$PY scripts/tenpct/kl_eval.py --student "$W/arms/$TAG" --out "$W/kl.jsonl"
echo "=== ARM_OK $TAG ==="
