#!/bin/bash
#SBATCH --job-name=cs6013-t10build
#SBATCH --partition=a40
#SBATCH --qos=a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=10:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
#
# 10% tier build: compress (tenpct_submission) -> size -> decompress -> KL proxy.
#   TAG  arm name; quantizer knobs via CS6013_* env vars (see quantize.py)
set -euo pipefail
export PATH=/opt/slurm/bin:$PATH
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export CS6013_CALIB_FILE="${CS6013_CALIB_FILE:-$HOME/cs6013_work/calib/thinking_traces.pt}"
cd "$HOME/CS6013"
PY="$HOME/CS6013/.venv/bin/python"
TAG="${TAG:?TAG required}"
SUB="${SUB_DIR:-tenpct_submission}"
CKPT="$(ls -d $HOME/.cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots/*/ | head -1)"
OUT="$HOME/cs6013_work/nl/${TAG}"
HF_OUT="$HOME/cs6013_work/nl/${TAG}_hf"
mkdir -p "$OUT" logs
echo "=== node: $(hostname) job=${SLURM_JOB_ID:-none} tag=$TAG sub=$SUB env: $(env | grep ^CS6013_ | tr '\n' ' ') ==="
START=$(date +%s)
if [ "${SKIP_COMPRESS:-0}" != "1" ]; then
  ( cd "$SUB" && "$PY" compress.py --model_name Qwen-3.5-4B --checkpoint_path "$CKPT" --output_path "$OUT" )
  echo "=== compress done in $(( $(date +%s) - START ))s ==="
fi
"$PY" scripts/nl_size.py "$OUT/compressed.pt" | tee "$OUT/size.txt"
rm -rf "$HF_OUT"
( cd "$SUB" && "$PY" decompress.py --model_name Qwen-3.5-4B --checkpoint_path "$OUT" --output_path "$HF_OUT" )
ls -la "$HF_OUT"
"$PY" scripts/tenpct/kl_eval.py --student "$HF_OUT" --out "$HOME/cs6013_work/tenpct/kl.jsonl" || echo "KL eval failed"
echo "=== BUILD_OK $TAG ==="
