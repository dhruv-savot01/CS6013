#!/bin/bash
#SBATCH --job-name=cs6013-distill
#SBATCH --partition=a40
#SBATCH --qos=a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
#
# LoRA KL distillation onto a restored quantized student, then int8-merge.
#   STUDENT_TAG  restored dir is ~/cs6013_work/nl/${STUDENT_TAG}_hf
#   RUN          run name under ~/cs6013_work/distill/
#   EXTRA_ARGS   passed to distill_lora.py (e.g. "--max-steps 3" for a smoke test)
set -euo pipefail
export PATH=/opt/slurm/bin:$PATH
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$HOME/CS6013"
PY="$HOME/CS6013/.venv/bin/python"
STUDENT="$HOME/cs6013_work/nl/${STUDENT_TAG:?}_hf"
OUT="$HOME/cs6013_work/distill/${RUN:?}"
echo "=== node: $(hostname) job=${SLURM_JOB_ID:-none} student=$STUDENT run=$RUN ==="
"$PY" scripts/distill_lora.py --student "$STUDENT" --traces "$HOME/cs6013_work/distill/traces.pt" --out "$OUT" ${EXTRA_ARGS:-}
"$PY" scripts/merge_distill_lora.py --student "$STUDENT" --state "$OUT/state.pt" --out "$HOME/cs6013_work/nl/${STUDENT_TAG}_${RUN}_hf"
echo "=== DISTILL_OK ${STUDENT_TAG}_${RUN} ==="
