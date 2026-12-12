#!/bin/bash
# Chain: trimmed-trace build (after the 3 generation shards) -> 3 tier trainings -> grader-protocol AIME evals.
set -euo pipefail
cd "$HOME/CS6013"
W="$HOME/cs6013_work"
GEN="${1:?gen job ids, colon separated}"
B=$(sbatch --parsable --dependency=afterok:$GEN scripts/concise/run_build.sbatch)
echo "build=$B"
for T in 40 20 10; do
  J=$(sbatch --parsable --dependency=afterok:$B --export=ALL,TIER=$T scripts/concise/run_train.sbatch)
  echo "tier$T train=$J (queues its own AIME run when done)"
done
