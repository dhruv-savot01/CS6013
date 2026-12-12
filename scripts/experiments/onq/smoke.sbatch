#!/bin/bash
#SBATCH --job-name=cs6013-onq-smoke
#SBATCH --partition=a40
#SBATCH --qos=a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
# Loss unit test, then one training step at the longest sequence length the arms will use.
set -euo pipefail
source "$HOME/CS6013/scripts/experiments/onq/env.sh"
$PY scripts/experiments/onq/test_dkl.py
$PY - <<'PY'
import os, torch
W = os.path.expanduser("~/cs6013_work")
tr = torch.load(f"{W}/distill/traces.pt")["traces"]
ids, p = torch.cat([t["ids"].long() for t in tr[:16]])[:8448], tr[0]["prompt_len"]
assert ids.numel() == 8448
torch.save({"traces": [{"ids": ids, "prompt_len": p, "finished": False}] * 2}, f"{W}/onq/smoke_long.pt")
PY
for L in dkl fkl; do
  PYTHONPATH=$FLA_PATH $PY scripts/tenpct/recover.py --student $W/nl/${BASE}_hf --compressed $W/nl/$BASE/compressed.pt \
    --init-state $START --traces $W/onq/smoke_long.pt --out $W/onq/runs/smoke_$L --max-steps 1 --accum 2 --rank 16 --alpha 32 \
    --lr 5e-5 --max-len 8448 --loss $L
  nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
done
echo "=== SMOKE_OK ==="
