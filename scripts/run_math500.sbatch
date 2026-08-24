#!/bin/bash
#SBATCH --job-name=math500
#SBATCH --partition=a40
#SBATCH --qos=a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=20:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
#
# BF16 vs the winning INT4 arm (RHT + GPTQ) on MATH-500.
#
# Why MATH-500: MMLU-Pro math is 10-way multiple choice and near-saturated for
# this model (~0.87), so quantization damage has little room to show and a
# model can recover a broken derivation by guessing. MATH-500 is free-form --
# a wrong derivation is simply wrong -- and carries a level 1-5 field, so
# accuracy can be broken down by difficulty.
#
# Reuses the compressed payload from the ablation (job 285774) rather than
# re-running GPTQ, which saves ~1h of calibration per arm.
#
# Usage:
#   sbatch scripts/run_math500.sbatch [LIMIT] [BATCH_SIZE] [MAX_NEW_TOKENS]

set -euo pipefail
export PATH=/opt/slurm/bin:$PATH

REPO="$HOME/CS6013"
cd "$REPO"

PY="$REPO/.venv/bin/python"
MODEL="Qwen/Qwen3-4B-Instruct-2507"
SUBMISSION="rht_gptq_int4_submission"
LIMIT="${1:-500}"
BATCH_SIZE="${2:-8}"
MAXNEW="${3:-2048}"

WORK="$HOME/cs6013_work/math500"
ABLATION="$HOME/cs6013_work/int4_ablation"
RESULTS="$REPO/evaluation/results/math500"
mkdir -p "$WORK" "$RESULTS" "$REPO/logs"

export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export CS6013_ROTATE=1

COMPRESSED="$ABLATION/int4_gptq_rht.pt"
RESTORED="$WORK/int4_gptq_rht_hf"

echo "=== node: $(hostname) job=${SLURM_JOB_ID:-none} ==="
nvidia-smi || true
echo "=== limit=$LIMIT batch=$BATCH_SIZE max_new_tokens=$MAXNEW ==="

LIMIT_ARG=""
[ "$LIMIT" != "0" ] && LIMIT_ARG="--limit $LIMIT"

# ---------------------------------------------------------------------------
# 1. BF16 reference
# ---------------------------------------------------------------------------
if [ ! -f "$RESULTS/bf16.json" ]; then
  echo "=== [1/3] bf16 on MATH-500 ==="
  START=$(date +%s)
  "$PY" evaluation/evaluate_math500.py \
    --model "$MODEL" \
    --batch-size "$BATCH_SIZE" \
    --max-new-tokens "$MAXNEW" \
    --dtype bfloat16 \
    $LIMIT_ARG \
    --output "$RESULTS/bf16.json"
  "$PY" scripts/record_run.py --tag math500_bf16 --result "$RESULTS/bf16.json" \
    --submission - --config "dataset=MATH-500" --limit "$LIMIT" \
    --seconds "$(( $(date +%s) - START ))" || true
else
  echo "=== [1/3] bf16 result exists, skipping ==="
fi

# ---------------------------------------------------------------------------
# 2. Restore the winning INT4 arm from the ablation payload
# ---------------------------------------------------------------------------
if [ ! -d "$RESTORED" ]; then
  if [ ! -f "$COMPRESSED" ]; then
    echo "ERROR: $COMPRESSED missing; re-run the ablation arm first" >&2
    exit 1
  fi
  echo "=== [2/3] restore int4_gptq_rht from $COMPRESSED ==="
  "$PY" - <<PYEOF
import importlib.util
from transformers import AutoTokenizer

spec = importlib.util.spec_from_file_location("submission", "$REPO/$SUBMISSION/code.py")
sub = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sub)

sub.convert_to_hf_checkpoint("$MODEL", "$COMPRESSED", "$RESTORED")
AutoTokenizer.from_pretrained("$MODEL", trust_remote_code=True).save_pretrained("$RESTORED")
print("restore complete")
PYEOF
else
  echo "=== [2/3] reusing restored model ==="
fi

# ---------------------------------------------------------------------------
# 3. INT4 arm
# ---------------------------------------------------------------------------
if [ ! -f "$RESULTS/int4_gptq_rht.json" ]; then
  echo "=== [3/3] int4_gptq_rht on MATH-500 ==="
  START=$(date +%s)
  "$PY" evaluation/evaluate_math500.py \
    --model "$RESTORED" \
    --batch-size "$BATCH_SIZE" \
    --max-new-tokens "$MAXNEW" \
    --dtype bfloat16 \
    $LIMIT_ARG \
    --output "$RESULTS/int4_gptq_rht.json"
  "$PY" scripts/record_run.py --tag math500_int4_gptq_rht \
    --result "$RESULTS/int4_gptq_rht.json" --submission "$SUBMISSION" \
    --config "dataset=MATH-500,CS6013_ROTATE=1" --limit "$LIMIT" \
    --compressed "$COMPRESSED" --seconds "$(( $(date +%s) - START ))" || true
else
  echo "=== [3/3] int4 result exists, skipping ==="
fi

echo "=== comparison ==="
"$PY" scripts/compare_results.py \
  "$RESULTS/bf16.json" \
  "$RESULTS/int4_gptq_rht.json" || true

rm -rf "$RESTORED"
echo "=== done ==="
