#!/bin/bash
# Grader-protocol AIME + HMMT for candidate teachers (Qwen3.5-9B on 1 GPU, Qwen3.5-27B bf16 on 2 GPUs, TP=2).
# Same limits as every other g_* run: grader prompt and sampling, 32,000 new tokens, 4 samples per problem.
set -euo pipefail
cd "$HOME/CS6013"
J="$HOME/cs6013_work/concise/jobs.txt"
sub() {  # tag model tp mem
  for part in a40 l40; do
    if E=$(sbatch --parsable --partition=$part --qos=$part --gres=gpu:$3 --mem=$4 --cpus-per-task=$((8*$3)) \
          --export=ALL,TAG=g_$1,MODEL=$2,TOKENIZER=$2,TP=$3,DATASET=$5,EXTRA_ARGS="--protocol grader" \
          scripts/run_math500_vllm.sbatch 2>&1); then
      echo "teacher $5 g_$1=$E ($part, ${3} GPU)" | tee -a "$J"; return; fi
  done
  echo "could not submit $1 $5: $E"
}
for ds in aime hmmt; do
  sub qwen35_9b Qwen/Qwen3.5-9B 1 64G $ds
  sub qwen35_27b Qwen/Qwen3.5-27B 2 160G $ds
done
