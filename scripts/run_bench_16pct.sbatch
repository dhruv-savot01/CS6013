#!/bin/bash
#SBATCH --job-name=cs6013-bench16
#SBATCH --partition=a40
#SBATCH --qos=a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=36:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
set -euo pipefail
export PATH=/opt/slurm/bin:$PATH
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cd "$HOME/CS6013"
echo "=== node: $(hostname) job=${SLURM_JOB_ID:-none} ==="
nvidia-smi --query-gpu=name,memory.total --format=csv || true

PY="$HOME/CS6013/.venv/bin/python"
MODEL="$HOME/cs6013_work/sub20/decompressed"
RESULT="$HOME/CS6013/evaluation/results/queue/math500_mixed16pct.json"
mkdir -p "$(dirname "$RESULT")"

echo "=== MATH-500 on the 16.9% artifact (attn3/mlp3/emb4/vision2 + entropy) ==="
"$PY" evaluation/evaluate_math500.py \
  --model "$MODEL" \
  --limit 500 \
  --batch-size 8 \
  --max-new-tokens 16384 \
  --dtype float16 \
  --output "$RESULT"

echo "=== record ==="
"$PY" scripts/record_run.py \
  --tag math500_mixed16pct \
  --result "$RESULT" \
  --submission "24B4238/Week05/Compression_20 (16.9% variant)" \
  --config "attn=3b,mlp=3b,emb=4b,vision=2b,entropy=on" \
  --limit 500 \
  --seconds 0 || true
echo "=== DONE ==="
