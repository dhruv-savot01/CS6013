#!/bin/bash
#SBATCH --job-name=cs6013-genq
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
# Queue workers for gen_pool.py --queue: one worker per TP GPUs of this job's allocation.
# MODEL, TP (GPUs per worker), OUTDIR, GEN_ARGS (export GEN_ARGS in the shell: --export splits on commas)
set -uo pipefail
export PATH=/opt/slurm/bin:$PATH
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0
cd "$HOME/CS6013"
TP="${TP:-1}"
IFS=, read -ra G <<< "${CUDA_VISIBLE_DEVICES}"
N=$(( ${#G[@]} / TP ))
echo "=== node: $(hostname) job=${SLURM_JOB_ID:-none} model=$MODEL gpus=${CUDA_VISIBLE_DEVICES} workers=$N tp=$TP args=${GEN_ARGS:-} ==="
nvidia-smi --query-gpu=name,memory.total --format=csv || true
for w in $(seq 0 $((N - 1))); do
  devs=$(IFS=,; echo "${G[*]:$((w * TP)):$TP}")
  CUDA_VISIBLE_DEVICES=$devs VLLM_PORT=$((29500 + 50 * w)) "$HOME/cs6013_work/vllm_venv/bin/python" \
    scripts/curriculum/gen_pool.py --queue --model "$MODEL" --tp "$TP" --out "$OUTDIR" ${GEN_ARGS:-} \
    > "logs/genq-${SLURM_JOB_ID:-x}-w$w.out" 2>&1 &
  sleep 20
done
wait
grep -h "chunk\|drained\|Error" logs/genq-${SLURM_JOB_ID:-x}-w*.out | tail -20
echo "=== GENQ_DONE ==="
