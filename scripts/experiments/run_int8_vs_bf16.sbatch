#!/bin/bash
#SBATCH --job-name=int8-vs-bf16
#SBATCH --partition=a40
#SBATCH --qos=a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
#
# Baseline experiment: BF16 vs per-channel INT8 RTN on the MMLU-Pro math subset.
#
# Usage:
#   sbatch scripts/experiments/run_int8_vs_bf16.sbatch [LIMIT] [BATCH_SIZE]
# Defaults: LIMIT=200 math questions, BATCH_SIZE=8.

set -euo pipefail

REPO="$HOME/CS6013"
cd "$REPO"

PY="$REPO/.venv/bin/python"
MODEL="Qwen/Qwen3-4B-Instruct-2507"
SUBMISSION="$REPO/int8_rtn_submission/code.py"
LIMIT="${1:-200}"
BATCH_SIZE="${2:-8}"

WORK="$HOME/cs6013_work/int8_rtn"
RESULTS="$REPO/evaluation/results/int8_vs_bf16"
mkdir -p "$WORK" "$RESULTS" "$REPO/logs"

# Compute nodes may not have outbound network; force cache-only lookups so a
# silent re-download attempt fails loudly instead of hanging.
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

echo "=== node: $(hostname) ==="
nvidia-smi
echo "=== limit=$LIMIT batch_size=$BATCH_SIZE ==="

# ---------------------------------------------------------------------------
# 1. Compress -> restore with the INT8 RTN submission
# ---------------------------------------------------------------------------
COMPRESSED="$WORK/compressed.pt"
RESTORED="$WORK/restored_hf"

if [ ! -d "$RESTORED" ]; then
  echo "=== [1/4] compress + restore ==="
  "$PY" - <<PYEOF
import importlib.util, sys
from pathlib import Path
from transformers import AutoTokenizer

spec = importlib.util.spec_from_file_location("submission", "$SUBMISSION")
sub = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sub)

sub.convert_from_hf_checkpoint("$MODEL", "$COMPRESSED")
sub.convert_to_hf_checkpoint("$MODEL", "$COMPRESSED", "$RESTORED")

# The eval harness loads the restored dir directly, so it needs a tokenizer.
AutoTokenizer.from_pretrained("$MODEL", trust_remote_code=True).save_pretrained("$RESTORED")
print("restore complete")
PYEOF

  echo "=== checkpoint sizes ==="
  "$PY" - <<PYEOF
import sys
sys.path.insert(0, "evaluation")
from pathlib import Path
from eval_submission import print_checkpoint_size

# The payload is a flat {name: tensor} state_dict, so the harness's own
# count_total_size accounting applies directly.
print_checkpoint_size(Path("$COMPRESSED"))
print_checkpoint_size(Path("$RESTORED"))
PYEOF
else
  echo "=== [1/4] reusing existing restored model at $RESTORED ==="
fi

# ---------------------------------------------------------------------------
# 2. Baseline: original BF16 model
# ---------------------------------------------------------------------------
echo "=== [2/4] eval BF16 baseline (math, limit=$LIMIT) ==="
"$PY" evaluation/evaluate_mmlu_pro.py \
  --model "$MODEL" \
  --categories math \
  --limit "$LIMIT" \
  --batch-size "$BATCH_SIZE" \
  --dtype bfloat16 \
  --output "$RESULTS/bf16_math.json"

# ---------------------------------------------------------------------------
# 3. INT8 RTN restored model
# ---------------------------------------------------------------------------
echo "=== [3/4] eval INT8 RTN (math, limit=$LIMIT) ==="
"$PY" evaluation/evaluate_mmlu_pro.py \
  --model "$RESTORED" \
  --categories math \
  --limit "$LIMIT" \
  --batch-size "$BATCH_SIZE" \
  --dtype bfloat16 \
  --output "$RESULTS/int8_rtn_math.json"

# ---------------------------------------------------------------------------
# 4. Side-by-side summary
# ---------------------------------------------------------------------------
echo "=== [4/4] comparison ==="
"$PY" scripts/compare_results.py \
  "$RESULTS/bf16_math.json" \
  "$RESULTS/int8_rtn_math.json"

echo "=== done ==="
