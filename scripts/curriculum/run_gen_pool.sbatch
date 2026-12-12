#!/bin/bash
#SBATCH --job-name=cs6013-genpool
#SBATCH --cpus-per-task=16
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
# MODEL, TP, SHARD, NSHARDS, OUTDIR, plus optional GEN_ARGS (see gen_pool.py)
set -euo pipefail
export PATH=/opt/slurm/bin:$PATH
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0
cd "$HOME/CS6013"
echo "=== node: $(hostname) job=${SLURM_JOB_ID:-none} model=$MODEL shard=$SHARD/$NSHARDS ==="
nvidia-smi --query-gpu=name,memory.total --format=csv || true
"$HOME/cs6013_work/vllm_venv/bin/python" scripts/curriculum/gen_pool.py --model "$MODEL" --tp "${TP:-1}" \
  --shard "$SHARD" --nshards "$NSHARDS" --out "$OUTDIR" ${GEN_ARGS:-}
echo "=== GEN_OK ==="
