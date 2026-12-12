#!/bin/bash
#SBATCH --job-name=cs6013-cur
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
# 20% tier curriculum: CE on 27B teacher traces, stage 1 -> 2 -> 3 (scripts/curriculum/build_stages.py), each stage
# starting from the previous stage's adapter. Base = e20_r3 restore; first init = INIT (default: concise20 adapter).
# Each stage is merged to a dense restore and KL-checked; AIME + HMMT (grader protocol) are queued for every stage.
set -euo pipefail
export PATH=/opt/slurm/bin:$PATH
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$HOME/CS6013"
W="$HOME/cs6013_work"; PY="$HOME/CS6013/.venv/bin/python"
RUN="${RUN:?RUN required}"; ST="${STAGES_DIR:-$W/curriculum/stages}"
INIT="${INIT:-$W/concise/run20/state.pt}"; LR="${LR:-5e-5}"; EPOCHS="${EPOCHS:-1}"; MAXLEN="${MAXLEN:-16384}"
OUT="$W/curriculum/runs/$RUN"; mkdir -p "$OUT"
echo "=== node: $(hostname) job=${SLURM_JOB_ID:-none} run=$RUN stages=$ST init=$INIT lr=$LR epochs=$EPOCHS ==="
if [ ! -f "$ST/stage1.pt" ]; then
  $PY scripts/curriculum/build_stages.py --teacher $W/curriculum/teacher27b --student $W/curriculum/student20 \
    --out "$ST" --max-len "$MAXLEN" ${BUILD_ARGS:-}
fi
prev="$INIT"
for s in ${STAGE_LIST:-1 2 3}; do
  [ -f "$ST/stage$s.pt" ] || { echo "no stage $s"; continue; }
  $PY scripts/distill_lora.py --student $W/nl/e20_r3_hf --init-state "$prev" --traces "$ST/stage$s.pt" \
    --out "$OUT/stage$s" --loss ce --rank 8 --alpha 16 --lr "$LR" --epochs "$EPOCHS" --accum 16 --max-len "$MAXLEN" --seed $s
  prev="$OUT/stage$s/state.pt"
  HF="$W/nl/cur20_${RUN}_s$s"_hf
  $PY scripts/merge_distill_lora.py --student $W/nl/e20_r3_hf --state "$prev" --out "$HF"
  $PY scripts/tenpct/kl_eval.py --student "$HF" --out $W/curriculum/kl.jsonl || true
  for d in aime hmmt; do
    for part in dgx l40 a40; do
      sbatch --parsable --partition=$part --qos=$part --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=12:00:00 \
        --job-name=cs6013-eval --export=ALL,TAG=g_cur20_${RUN}_s$s,MODEL=$HF,DATASET=$d,EXTRA_ARGS="--protocol grader" \
        scripts/run_math500_vllm.sbatch && break
    done
  done
  echo "=== STAGE_OK $RUN $s ==="
done
