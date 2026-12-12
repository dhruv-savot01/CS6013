#!/bin/bash
#SBATCH --job-name=cs6013-fisher
#SBATCH --partition=a40
#SBATCH --qos=a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=10:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
set -euo pipefail
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$HOME/CS6013"
D=scripts/experiments/mechinterp
OUT="$HOME/cs6013_work/mechinterp"
[ -f "$OUT/generic_traces.pt" ] || \
  "$HOME/cs6013_work/vllm_venv/bin/python" $D/gen_generic_traces.py --out "$OUT/generic_traces.pt"
"$HOME/CS6013/.venv/bin/python" $D/neuron_fisher.py
echo "=== FISHER_OK ==="
