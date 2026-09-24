#!/bin/bash
#SBATCH --job-name=cs6013-merge
#SBATCH --partition=a40
#SBATCH --qos=a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
set -euo pipefail
export PATH=/opt/slurm/bin:$PATH
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cd "$HOME/CS6013"
echo "=== node: $(hostname) job=${SLURM_JOB_ID:-none} ==="

OUT="$HOME/cs6013_work/sub20_grpo_merged"
if [ -d "$OUT" ] && [ -f "$OUT/config.json" ]; then
  echo "=== merged model already exists, skipping ==="
  exit 0
fi

"$HOME/CS6013/.venv-rl/bin/python" scripts/merge_lora.py \
  --base    "$HOME/cs6013_work/sub20/decompressed" \
  --adapter "$HOME/cs6013_work/grpo_adapter" \
  --output  "$OUT" \
  --dtype   float16
ls -la "$OUT"
echo "=== DONE ==="
