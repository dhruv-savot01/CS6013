#!/bin/bash
# Submit a set of compression arms to Slurm as INDEPENDENT jobs (no
# --dependency chaining), so they run concurrently across separate GPUs.
#
#   bash scripts/queue_parallel.sh scripts/plans/math500_qwen35.txt
#
# Same plan-file format as queue_runs.sh:
#   TAG   SUBMISSION_DIR   LIMIT   [ENV=VAL ...]
#
# Use this instead of queue_runs.sh when arms are independent of each other
# (no shared calibration/checkpoint reuse) and the partition has enough idle
# nodes to run them all at once.

set -euo pipefail
export PATH=/opt/slurm/bin:$PATH

REPO="$HOME/CS6013"
cd "$REPO"
mkdir -p logs evaluation/results/queue

PLAN="${1:?usage: queue_parallel.sh <plan_file>}"
[ -f "$PLAN" ] || { echo "plan not found: $PLAN" >&2; exit 1; }

QUEUE_LOG="logs/queue.log"
STAMP=$(date -Is)
echo "=== parallel queue $STAMP  plan=$PLAN ===" | tee -a "$QUEUE_LOG"

N=0
while read -r TAG SUB LIMIT REST; do
  [ -z "${TAG:-}" ] && continue
  case "$TAG" in \#*) continue ;; esac

  LIMIT="${LIMIT:-200}"
  EXPORT="ALL,TAG=$TAG,SUBMISSION=$SUB,LIMIT=$LIMIT"
  for kv in $REST; do
    EXPORT="$EXPORT,$kv"
  done

  JID=$(sbatch --parsable --job-name="cs6013-$TAG" --export="$EXPORT" scripts/run_one.sbatch)
  echo "  submitted $JID  tag=$TAG sub=$SUB limit=$LIMIT ${REST:-}" | tee -a "$QUEUE_LOG"
  N=$((N + 1))
done < "$PLAN"

echo "=== queued $N arm(s), running in parallel ===" | tee -a "$QUEUE_LOG"
echo "monitor:  squeue -u \$USER" | tee -a "$QUEUE_LOG"
echo "results:  python scripts/collect_results.py" | tee -a "$QUEUE_LOG"
