#!/bin/bash
#SBATCH --job-name=cs6013-claqr8
#SBATCH --partition=a40
#SBATCH --qos=a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
set -euo pipefail
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$HOME/CS6013"
W="$HOME/cs6013_work"
export PYTHONPATH="$W/tenpct/pylib"
PY=.venv/bin/python
$PY scripts/experiments/claq/adapter_claq.py --student $W/nl/claq20_claq_hf --out $W/nl/claq20_claq_r8_hf
$PY scripts/tenpct/kl_eval.py --student $W/nl/claq20_claq_r8_hf --out $W/claq/kl.jsonl
$PY scripts/tenpct/kl_eval.py --student $W/nl/e20_r3_r8rev3_hf --out $W/claq/kl.jsonl
echo "=== ADAPTER_OK ==="
