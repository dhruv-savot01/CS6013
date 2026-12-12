#!/bin/bash
#SBATCH --job-name=cs6013-ctrain
#SBATCH --partition=a40
#SBATCH --qos=a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
# Concise-reasoning adapter for one tier: cross-entropy on trimmed bf16 traces (no teacher), then a dense
# restore for evaluation and the KL check. TIER is 40, 20 or 10. Frozen submission folders are not touched.
set -euo pipefail
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$HOME/CS6013"
W="$HOME/cs6013_work"; PY="$HOME/CS6013/.venv/bin/python"; TR="$W/concise/trimmed.pt"
STEPS="${STEPS:-60}"
case "${TIER:?}" in
  40)
    $PY scripts/distill_lora.py --student $W/nl/w07_c40_sub01_hf --traces $TR --out $W/concise/run40 --loss ce \
      --rank 8 --alpha 16 --lr 1e-4 --max-steps $STEPS --accum 16 --max-len 10240 --seed 0
    $PY scripts/merge_distill_lora.py --student $W/nl/w07_c40_sub01_hf --state $W/concise/run40/state.pt --out $W/nl/concise40_hf
    OUT=$W/nl/concise40_hf ;;
  20)
    $PY scripts/distill_lora.py --student $W/nl/e20_r3_hf --init-state $W/distill/r8rev3/state.pt --traces $TR \
      --out $W/concise/run20 --loss ce --rank 8 --alpha 16 --lr 5e-5 --max-steps $STEPS --accum 16 --max-len 10240 --seed 0
    $PY scripts/merge_distill_lora.py --student $W/nl/e20_r3_hf --state $W/concise/run20/state.pt --out $W/nl/concise20_hf
    OUT=$W/nl/concise20_hf ;;
  10)
    export FLA_PATH="$W/tenpct/pylib"; B=t10_T1_trellis
    if [ "${RESUME:-0}" != 1 ]; then  # RESUME=1: training and packing already done, only restore and evaluate
    PYTHONPATH=$FLA_PATH $PY scripts/tenpct/recover.py --student $W/nl/${B}_hf --compressed $W/nl/$B/compressed.pt \
      --init-state $W/tenpct/runs/T1_R2/state.pt --traces $TR --out $W/concise/run10 --max-steps $STEPS --accum 16 \
      --rank 16 --alpha 32 --lr 2.5e-5 --lr-gain 8e-5 --lr-free 8e-6 --max-len 10240 --seed 0 --loss ce
    $PY scripts/tenpct/pack_adapter.py --src $W/nl/$B --state $W/concise/run10/state.pt --out $W/nl/concise10
    $PY scripts/nl_size.py $W/nl/concise10/compressed.pt | tee $W/nl/concise10/size.txt
    fi
    ( cd tenpct_submission && $PY decompress.py --model_name Qwen-3.5-4B --checkpoint_path $W/nl/concise10 \
        --output_path $W/nl/concise10_hf )
    OUT=$W/nl/concise10_hf ;;
esac
$PY scripts/tenpct/kl_eval.py --student $OUT --out $W/concise/kl.jsonl
echo "=== TRAIN_OK $TIER ==="
# Queue the grader-protocol AIME run now (submitting it up front would exceed the per-user job limits).
export PATH=/opt/slurm/bin:$PATH
for part in l40 a40; do
  if E=$(sbatch --parsable --partition=$part --qos=$part \
        --export=ALL,TAG=g_concise$TIER,MODEL=$OUT,DATASET=aime,EXTRA_ARGS="--protocol grader" scripts/run_math500_vllm.sbatch); then
    echo "AIME job $E on $part" | tee -a $W/concise/jobs.txt; break
  fi
done
