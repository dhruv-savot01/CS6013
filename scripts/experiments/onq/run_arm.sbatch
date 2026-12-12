#!/bin/bash
#SBATCH --job-name=cs6013-onq-arm
#SBATCH --partition=a40
#SBATCH --qos=a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
# One recovery round from the frozen 10% adapter. ARM names the run, LOSS is fkl or dkl, TRACES the sequences.
# Every arm uses the same seed and number of steps, so they differ only in LOSS and TRACES.
set -euo pipefail
source "$HOME/CS6013/scripts/experiments/onq/env.sh"
ARM="${ARM:?}"; LOSS="${LOSS:?}"; TRACES="${TRACES:?}"
PYTHONPATH=$FLA_PATH $PY scripts/tenpct/recover.py --student $W/nl/${BASE}_hf --compressed $W/nl/$BASE/compressed.pt \
  --init-state "$START" --traces "$TRACES" --out $W/onq/runs/$ARM --max-steps 100 --accum 16 --rank 16 --alpha 32 \
  --lr 5e-5 --lr-gain 1.7e-4 --lr-free 1.7e-5 --max-len 8448 --seed 2 --loss "$LOSS"
$PY scripts/tenpct/pack_adapter.py --src $W/nl/$BASE --state $W/onq/runs/$ARM/state.pt --out $W/nl/t10_$ARM
$PY scripts/nl_size.py $W/nl/t10_$ARM/compressed.pt | tee $W/nl/t10_$ARM/size.txt
( cd tenpct_submission && PYTHONDONTWRITEBYTECODE=1 $PY decompress.py --model_name Qwen-3.5-4B \
    --checkpoint_path $W/nl/t10_$ARM --output_path $W/nl/t10_${ARM}_hf )
$PY scripts/tenpct/kl_eval.py --student $W/nl/t10_${ARM}_hf --out $W/onq/kl.jsonl
echo "=== ARM_OK $ARM ==="
