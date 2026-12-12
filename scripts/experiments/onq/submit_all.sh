#!/bin/bash
# Submits the whole trial. Each AIME evaluation waits for its arm. Nothing here trains on AIME.
set -euo pipefail
cd "$HOME/CS6013"
D=scripts/experiments/onq
W="$HOME/cs6013_work"
S=$(sbatch --parsable $D/smoke.sbatch)
A=$(sbatch --parsable $D/gen_rollouts.sbatch)
echo "smoke=$S rollouts=$A"
for spec in "OQ_fkl_onp fkl $W/onq/rollouts_R2_hard.pt $S:$A" \
            "OQ_dkl_onp dkl $W/onq/rollouts_R2_hard.pt $S:$A" \
            "OQ_dkl_fix dkl $W/distill/traces.pt $S"; do
  read -r ARM LOSS TR DEP <<<"$spec"
  J=$(sbatch --parsable --dependency=afterok:$DEP --export=ALL,ARM=$ARM,LOSS=$LOSS,TRACES=$TR $D/run_arm.sbatch)
  E=$(sbatch --parsable --partition=l40 --qos=l40 --dependency=afterok:$J \
        --export=ALL,TAG=t10_$ARM,MODEL=$W/nl/t10_${ARM}_hf,DATASET=aime scripts/run_math500_vllm.sbatch)
  echo "$ARM train=$J aime=$E"
done
