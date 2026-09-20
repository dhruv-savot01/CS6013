#!/bin/bash
#SBATCH --job-name=cs6013-arm
#SBATCH --partition=a40
#SBATCH --qos=a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=36:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
#
# Run ONE compression arm end to end, unattended, and append a structured
# record to evaluation/results/runs.jsonl.
#
# Driven entirely by environment variables so the same script serves every
# arm and can be chained with --dependency. Submit via scripts/queue_runs.sh
# rather than by hand.
#
#   TAG         required. Short arm name; names the result json and the record.
#   SUBMISSION  submission directory, or "-" to evaluate the raw bf16 model.
#   LIMIT       number of questions (default 200).
#   BATCH_SIZE  eval batch size (default 8).
#   MODEL       HF model id (default Qwen/Qwen3.5-4B).
#   DATASET     "mmlu_pro" (default, math category) or "math500".
#   MAX_NEW_TOKENS  generation budget for math500 (default 2048).
#   CS6013_*    passed through to the submission (ROTATE, GROUP, NSAMPLES, ...).
#
# Idempotent: an arm whose result json already exists is skipped, so a
# re-submitted chain resumes instead of recomputing.

set -euo pipefail
export PATH=/opt/slurm/bin:$PATH

REPO="$HOME/CS6013"
cd "$REPO"

PY="$REPO/.venv/bin/python"
MODEL="${MODEL:-Qwen/Qwen3.5-4B}"
DATASET="${DATASET:-mmlu_pro}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-2048}"
TAG="${TAG:?TAG is required}"
SUBMISSION="${SUBMISSION:--}"
LIMIT="${LIMIT:-200}"
BATCH_SIZE="${BATCH_SIZE:-8}"

WORK="$HOME/cs6013_work/queue"
RESULTS="$REPO/evaluation/results/queue"
mkdir -p "$WORK" "$RESULTS" "$REPO/logs"

export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

RESULT="$RESULTS/${TAG}.json"
COMPRESSED="$WORK/${TAG}.pt"
RESTORED="$WORK/${TAG}_hf"

# Record the CS6013_* knobs actually in effect, so runs.jsonl is self-describing.
CONFIG=$(env | grep '^CS6013_' | sort | paste -sd, - || true)

echo "=== tag=$TAG submission=$SUBMISSION limit=$LIMIT batch=$BATCH_SIZE ==="
echo "=== config: ${CONFIG:-<defaults>} ==="
echo "=== node: $(hostname) job=${SLURM_JOB_ID:-none} ==="
nvidia-smi || true

if [ -f "$RESULT" ]; then
  echo "=== result already exists, skipping: $RESULT ==="
  exit 0
fi

START=$(date +%s)

if [ "$SUBMISSION" = "-" ]; then
  EVAL_TARGET="$MODEL"
  COMPRESSED=""
else
  if [ ! -d "$RESTORED" ]; then
    echo "=== compress + restore ==="
    "$PY" - <<PYEOF
import importlib.util
from transformers import AutoTokenizer

spec = importlib.util.spec_from_file_location("submission", "$REPO/$SUBMISSION/code.py")
sub = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sub)

sub.convert_from_hf_checkpoint("$MODEL", "$COMPRESSED")
sub.convert_to_hf_checkpoint("$MODEL", "$COMPRESSED", "$RESTORED")
AutoTokenizer.from_pretrained("$MODEL", trust_remote_code=True).save_pretrained("$RESTORED")
print("restore complete")
PYEOF
  else
    echo "=== reusing restored model at $RESTORED ==="
  fi

  echo "=== checkpoint size ==="
  "$PY" - <<PYEOF
import sys
sys.path.insert(0, "evaluation")
from pathlib import Path
from eval_submission import print_checkpoint_size
print_checkpoint_size(Path("$COMPRESSED"))
PYEOF

  EVAL_TARGET="$RESTORED"
fi

if [ "$DATASET" = "math500" ]; then
  echo "=== eval (MATH-500, limit=$LIMIT) ==="
  "$PY" evaluation/evaluate_math500.py \
    --model "$EVAL_TARGET" \
    --limit "$LIMIT" \
    --batch-size "$BATCH_SIZE" \
    --max-new-tokens "$MAX_NEW_TOKENS" \
    --dtype bfloat16 \
    --output "$RESULT"
else
  echo "=== eval (MMLU-Pro math, limit=$LIMIT) ==="
  "$PY" evaluation/evaluate_mmlu_pro.py \
    --model "$EVAL_TARGET" \
    --categories math \
    --limit "$LIMIT" \
    --batch-size "$BATCH_SIZE" \
    --dtype bfloat16 \
    --output "$RESULT"
fi

ELAPSED=$(( $(date +%s) - START ))

echo "=== record ==="
"$PY" scripts/record_run.py \
  --tag "$TAG" \
  --result "$RESULT" \
  --submission "$SUBMISSION" \
  --config "${CONFIG:-}" \
  --limit "$LIMIT" \
  --seconds "$ELAPSED" \
  ${COMPRESSED:+--compressed "$COMPRESSED"}

# The restored bf16 tree is ~7.7 GiB and reproducible from the payload; the
# compressed checkpoint is the artifact worth keeping.
rm -rf "$RESTORED"

echo "=== done tag=$TAG elapsed=${ELAPSED}s ==="
