#!/bin/bash
#SBATCH --job-name=cs6013-claqfull
#SBATCH --partition=l40
#SBATCH --qos=l40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
# MODE=claq builds CLAQ; MODE=ecsq is the control, which also measures the existing e20_r3 base.
set -euo pipefail
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset CS6013_CALIB_FILE
cd "$HOME/CS6013"
W="$HOME/cs6013_work"
PY=.venv/bin/python
MODE="${MODE:?}"
OUT="$W/nl/claq20_${MODE}_hf"
$PY scripts/experiments/claq/build_claq.py --mode "$MODE" --out "$OUT"
$PY scripts/tenpct/kl_eval.py --student "$OUT" --out "$W/claq/kl.jsonl"
if [ "$MODE" = ecsq ]; then
  $PY scripts/tenpct/kl_eval.py --student "$W/nl/e20_r3_hf" --out "$W/claq/kl.jsonl"
fi
echo "=== BUILD_OK $MODE ==="
