#!/bin/bash
#SBATCH --job-name=int4-ablation
#SBATCH --partition=a40
#SBATCH --qos=a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=16:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
#
# INT4 ablation: a 2x2 over {rotation} x {adaptive rounding}, plus bf16.
#
#                      no rotation        + randomized Hadamard
#   RTN rounding       int4_rtn_norot     int4_rtn_rht
#   GPTQ rounding      int4_gptq_norot    int4_gptq_rht
#
# Reading the square: the RTN row isolates what rotation does on its own, the
# GPTQ column isolates what adaptive rounding does on its own, and the diagonal
# says whether they compose or overlap.
#
# Motivation for the full square rather than a chain: offline measurement shows
# Qwen3-4B's weight matrices are ALREADY near-incoherent (max/RMS per group of
# 128 is 2.9 before rotation, 2.83 after) and rotation alone cuts INT4
# reconstruction error by only 1-5%. The literature's gains come from the
# rotation making the Hessian E[xx^T] incoherent -- activations are where LLM
# outliers live -- which can only pay off in the GPTQ arms. The square tests
# that explanation directly.
#
# Arms are ordered so the two most informative (control, and full stage B) run
# first; the attribution arms follow. The bf16 arm is re-run at the same limit
# so the comparison is apples-to-apples (evaluate_mmlu_pro takes the first
# LIMIT questions).
#
# Usage:
#   sbatch scripts/experiments/run_int4_ablation.sbatch [LIMIT] [BATCH_SIZE]
# Defaults: LIMIT=200 (~1h/arm), BATCH_SIZE=8.
#
# A full 1351-question sweep of all four arms does NOT fit in one job; run the
# winner separately once the ablation picks it.

set -euo pipefail

REPO="$HOME/CS6013"
cd "$REPO"

PY="$REPO/.venv/bin/python"
MODEL="Qwen/Qwen3-4B-Instruct-2507"
LIMIT="${1:-200}"
BATCH_SIZE="${2:-8}"

WORK="$HOME/cs6013_work/int4_ablation"
RESULTS="$REPO/evaluation/results/int4_ablation"
mkdir -p "$WORK" "$RESULTS" "$REPO/logs"

export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

echo "=== node: $(hostname) ==="
nvidia-smi
echo "=== limit=$LIMIT batch_size=$BATCH_SIZE ==="

# ---------------------------------------------------------------------------
# run_arm <tag> <submission_dir> <env assignments...>
#   compresses, restores, reports size, and evaluates one configuration.
#   Skips compression if the restored directory already exists, and skips the
#   eval if its result json already exists, so the job is resumable.
# ---------------------------------------------------------------------------
run_arm() {
  local tag="$1"; shift
  local subdir="$1"; shift
  local restored="$WORK/$tag"
  local compressed="$WORK/$tag.pt"
  local result="$RESULTS/${tag}.json"

  if [ -f "$result" ]; then
    echo "=== [$tag] result exists, skipping ==="
    return 0
  fi

  if [ ! -d "$restored" ]; then
    echo "=== [$tag] compress + restore ($*) ==="
    env "$@" "$PY" - <<PYEOF
import importlib.util
from transformers import AutoTokenizer

spec = importlib.util.spec_from_file_location("submission", "$REPO/$subdir/code.py")
sub = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sub)

sub.convert_from_hf_checkpoint("$MODEL", "$compressed")
sub.convert_to_hf_checkpoint("$MODEL", "$compressed", "$restored")
AutoTokenizer.from_pretrained("$MODEL", trust_remote_code=True).save_pretrained("$restored")
print("restore complete")
PYEOF

    echo "=== [$tag] checkpoint size ==="
    "$PY" - <<PYEOF
import sys
sys.path.insert(0, "evaluation")
from pathlib import Path
from eval_submission import print_checkpoint_size
print_checkpoint_size(Path("$compressed"))
PYEOF
  else
    echo "=== [$tag] reusing restored model ==="
  fi

  echo "=== [$tag] eval (math, limit=$LIMIT) ==="
  "$PY" evaluation/evaluate_mmlu_pro.py \
    --model "$restored" \
    --categories math \
    --limit "$LIMIT" \
    --batch-size "$BATCH_SIZE" \
    --dtype bfloat16 \
    --output "$result"

  # The restored bf16 directory is ~7.7 GiB; the compressed payload is the
  # artifact worth keeping, so drop the expansion once it has been scored.
  rm -rf "$restored"
}

# ---------------------------------------------------------------------------
# BF16 reference at this limit
# ---------------------------------------------------------------------------
if [ ! -f "$RESULTS/bf16.json" ]; then
  echo "=== [bf16] eval (math, limit=$LIMIT) ==="
  "$PY" evaluation/evaluate_mmlu_pro.py \
    --model "$MODEL" \
    --categories math \
    --limit "$LIMIT" \
    --batch-size "$BATCH_SIZE" \
    --dtype bfloat16 \
    --output "$RESULTS/bf16.json"
else
  echo "=== [bf16] result exists, skipping ==="
fi

run_arm int4_rtn_norot  rht_int4_submission      CS6013_ROTATE=0
run_arm int4_gptq_rht   rht_gptq_int4_submission CS6013_ROTATE=1
run_arm int4_gptq_norot rht_gptq_int4_submission CS6013_ROTATE=0
run_arm int4_rtn_rht    rht_int4_submission      CS6013_ROTATE=1

# ---------------------------------------------------------------------------
echo "=== comparison ==="
"$PY" scripts/compare_results.py \
  "$RESULTS/bf16.json" \
  "$RESULTS/int4_rtn_norot.json" \
  "$RESULTS/int4_rtn_rht.json" \
  "$RESULTS/int4_gptq_norot.json" \
  "$RESULTS/int4_gptq_rht.json"

echo "=== done ==="
