#!/bin/bash
#SBATCH --job-name=cs6013-grpo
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
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$HOME/CS6013"
echo "=== node: $(hostname) job=${SLURM_JOB_ID:-none} ==="
nvidia-smi --query-gpu=name,memory.total --format=csv || true

"$HOME/CS6013/.venv-rl/bin/python" scripts/rl_grpo_math.py \
  --model "$HOME/cs6013_work/sub20/decompressed" \
  --output_dir "$HOME/cs6013_work/grpo_adapter" \
  --train_samples 2000 \
  --num_generations 4 \
  --per_device_batch 2 \
  --max_completion_length 640 \
  --max_steps 300 \
  --lr 1e-5 \
  --beta 0.04 \
  --temperature 1.0
echo "=== DONE ==="
