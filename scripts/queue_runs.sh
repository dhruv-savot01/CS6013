#!/bin/bash
# Submit a chain of compression arms to Slurm, unattended.
#
#   nohup bash scripts/queue_runs.sh scripts/plans/confirm.txt > logs/queue.out 2>&1 &
#
# Each arm becomes one sbatch job, chained with --dependency=afterany on the
# previous one so exactly one runs at a time and the chain keeps going even if
# an arm fails. Submission returns immediately -- Slurm owns the queue from
# there, so nothing needs to stay alive to supervise it.
#
# Plan file format (blank lines and #-comments ignored):
#
#   TAG              SUBMISSION_DIR            LIMIT  [ENV=VAL ...]
#   bf16_full        -                         1351
#   gptq_rht_full    rht_gptq_int4_submission  1351   CS6013_ROTATE=1
#   gptq_rht_g64     rht_gptq_int4_submission  200    CS6013_ROTATE=1 CS6013_GROUP=64
#
# "-" as SUBMISSION_DIR evaluates the raw bf16 model.
#
# Results land in evaluation/results/queue/<TAG>.json and are appended as one
# line per arm to evaluation/results/runs.jsonl. Aggregate with:
#   python scripts/collect_results.py

set -euo pipefail
export PATH=/opt/slurm/bin:$PATH

REPO="$HOME/CS6013"
cd "$REPO"
mkdir -p logs evaluation/results/queue

PLAN="${1:-scripts/plans/confirm.txt}"
[ -f "$PLAN" ] || { echo "plan not found: $PLAN" >&2; exit 1; }

QUEUE_LOG="logs/queue.log"
STAMP=$(date -Is)
echo "=== queue $STAMP  plan=$PLAN ===" | tee -a "$QUEUE_LOG"

DEP=""
N=0
while read -r TAG SUB LIMIT REST; do
  # skip blanks and comments
  [ -z "${TAG:-}" ] && continue
  case "$TAG" in \#*) continue ;; esac

  LIMIT="${LIMIT:-200}"
  EXPORT="ALL,TAG=$TAG,SUBMISSION=$SUB,LIMIT=$LIMIT"
  for kv in $REST; do
    EXPORT="$EXPORT,$kv"
  done

  ARGS=(--job-name="cs6013-$TAG" --export="$EXPORT")
  [ -n "$DEP" ] && ARGS+=(--dependency="afterany:$DEP")

  JID=$(sbatch --parsable "${ARGS[@]}" scripts/run_one.sbatch)
  echo "  submitted $JID  tag=$TAG sub=$SUB limit=$LIMIT ${REST:-} ${DEP:+after=$DEP}" \
    | tee -a "$QUEUE_LOG"
  DEP="$JID"
  N=$((N + 1))
done < "$PLAN"

echo "=== queued $N arm(s); last job $DEP ===" | tee -a "$QUEUE_LOG"
echo "monitor:  squeue -u \$USER" | tee -a "$QUEUE_LOG"
echo "results:  python scripts/collect_results.py" | tee -a "$QUEUE_LOG"
