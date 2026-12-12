#!/bin/bash
#SBATCH --job-name=cs6013-vllm
#SBATCH --partition=a40
#SBATCH --qos=a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
#
# MATH-500 stratified subset (default 80, seed 0) with vLLM continuous batching.
#   TAG  result name;  MODEL  HF id or restored model dir
set -euo pipefail
export PATH=/opt/slurm/bin:$PATH
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0
cd "$HOME/CS6013"
PY="$HOME/cs6013_work/vllm_venv/bin/python"
TAG="${TAG:?TAG required}"
MODEL="${MODEL:-Qwen/Qwen3.5-4B}"
SAMPLE="${SAMPLE:-80}"
SAMPLE_SEED="${SAMPLE_SEED:-0}"
DATASET="${DATASET:-math500}"
if [ "$DATASET" = aime ]; then
  RESULT="evaluation/results/vllm/aime2425_${TAG}_t1x4.json"
elif [ "$DATASET" = hmmt ]; then
  RESULT="evaluation/results/vllm/hmmt25_${TAG}_t1x4.json"
elif [ "$DATASET" = hmmt_nov ]; then
  RESULT="evaluation/results/vllm/hmmtnov25_${TAG}_t1x4.json"
else
  RESULT="evaluation/results/vllm/math500_${TAG}_n${SAMPLE}s${SAMPLE_SEED}_t1x4.json"
fi
mkdir -p evaluation/results/vllm logs
echo "=== node: $(hostname) job=${SLURM_JOB_ID:-none} tag=$TAG model=$MODEL ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true
"$PY" evaluation/evaluate_math500_vllm.py --model "$MODEL" --tokenizer "${TOKENIZER:-Qwen/Qwen3.5-4B}" --tensor-parallel-size "${TP:-1}" \
  --dataset "$DATASET" --sample "$SAMPLE" --sample-seed "$SAMPLE_SEED" --output "$RESULT" ${EXTRA_ARGS:-}
echo "=== EVAL_OK $TAG -> $RESULT ==="
