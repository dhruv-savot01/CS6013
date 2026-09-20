#!/bin/bash
# Submit queued work as capacity frees.
#
# The a40 QOS caps *submitted* jobs at 6 (MaxSubmitPU), not just running ones
# (MaxJobsPU=3), so a multi-arm ablation cannot be queued up front. This polls
# and submits the next pending line whenever the queue drops below the cap.
#
# Plan lines:  JOBNAME | DEPENDS_ON_NAME_OR_- | sbatch-args...
#   nohup bash scripts/drip_submit.sh scripts/plans/ablation.txt > logs/drip.log 2>&1 &

set -uo pipefail
export PATH=/opt/slurm/bin:$PATH
cd "$HOME/CS6013"
PLAN="${1:?plan file required}"
CAP="${2:-5}"          # stay one under MaxSubmitPU so manual submits still work

declare -A JOBID
while IFS= read -r line; do
  [ -z "${line// }" ] && continue
  case "$line" in \#*) continue ;; esac
  NAME=$(echo "$line" | cut -d'|' -f1 | xargs)
  DEP=$(echo "$line"  | cut -d'|' -f2 | xargs)
  ARGS=$(echo "$line" | cut -d'|' -f3-)

  # wait for room in the queue
  while [ "$(squeue -u "$USER" -h 2>/dev/null | wc -l)" -ge "$CAP" ]; do sleep 120; done

  DEPARG=""
  if [ "$DEP" != "-" ] && [ -n "${JOBID[$DEP]:-}" ]; then
    DEPARG="--dependency=afterok:${JOBID[$DEP]}"
  fi
  JID=$(eval sbatch --parsable $DEPARG $ARGS 2>&1)
  if [[ "$JID" =~ ^[0-9]+$ ]]; then
    JOBID[$NAME]=$JID
    echo "$(date -Is) submitted $NAME -> $JID ${DEPARG:+(after ${JOBID[$DEP]})}"
  else
    echo "$(date -Is) FAILED $NAME: $JID"
    sleep 300
  fi
done < "$PLAN"
echo "$(date -Is) all plan lines submitted"
