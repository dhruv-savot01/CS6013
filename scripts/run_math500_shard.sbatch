#!/bin/bash
#SBATCH --job-name=cs6013-shard
#SBATCH --partition=a40
#SBATCH --qos=a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=36:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
#
# Evaluate ONE stride-shard of MATH-500 against an already-restored model.
# Shards stride (i::N) rather than slice, so each covers the full difficulty
# and subject mix and the merged result equals a single full run.
#
#   TAG SUBMISSION SHARD NUM_SHARDS [MAX_NEW_TOKENS] [BATCH_SIZE]

set -euo pipefail
export PATH=/opt/slurm/bin:$PATH
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cd "$HOME/CS6013"

PY="$HOME/CS6013/.venv/bin/python"
MODEL="${MODEL:-Qwen/Qwen3.5-4B}"
TAG="${TAG:?TAG required}"
SUBMISSION="${SUBMISSION:--}"
SHARD="${SHARD:?SHARD required}"
NUM_SHARDS="${NUM_SHARDS:-3}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-16384}"
BATCH_SIZE="${BATCH_SIZE:-8}"
DTYPE="${DTYPE:-bfloat16}"
# SAMPLE draws a random subset before sharding; arms sharing SAMPLE_SEED see
# the same problems, so a control can be subset by example_id instead of rerun.
SAMPLE="${SAMPLE:-}"
SAMPLE_SEED="${SAMPLE_SEED:-0}"
SAMPLE_ARGS=()
[ -n "$SAMPLE" ] && SAMPLE_ARGS=(--sample "$SAMPLE" --sample-seed "$SAMPLE_SEED")

WORK="$HOME/cs6013_work/queue"
RESULTS="$HOME/CS6013/evaluation/results/queue"
mkdir -p "$RESULTS" logs
RESULT="$RESULTS/${TAG}_s${SHARD}of${NUM_SHARDS}.json"

if [ "$SUBMISSION" = "-" ]; then
  TARGET="$MODEL"
else
  TARGET="$WORK/${TAG}_hf"
  [ -d "$TARGET" ] || { echo "restored model missing: $TARGET" >&2; exit 1; }
fi

echo "=== node: $(hostname) job=${SLURM_JOB_ID:-none} tag=$TAG shard=$SHARD/$NUM_SHARDS ==="
nvidia-smi --query-gpu=name,memory.total --format=csv || true

if [ -f "$RESULT" ]; then
  echo "=== shard result already exists, skipping ==="
  exit 0
fi

START=$(date +%s)
"$PY" evaluation/evaluate_math500.py \
  --model "$TARGET" \
  --shard "$SHARD" --num-shards "$NUM_SHARDS" \
  "${SAMPLE_ARGS[@]}" \
  --batch-size "$BATCH_SIZE" \
  --max-new-tokens "$MAX_NEW_TOKENS" \
  --dtype "$DTYPE" \
  --output "$RESULT"
echo "=== shard done in $(( $(date +%s) - START ))s -> $RESULT ==="
