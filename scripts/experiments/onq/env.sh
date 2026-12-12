# Shared settings for the OnQ / Dynamic KL trial. Sourced by the job scripts in this folder.
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0
W="$HOME/cs6013_work"
PY="$HOME/CS6013/.venv/bin/python"
export FLA_PATH="$W/tenpct/pylib"
BASE=t10_T1_trellis
START="$W/tenpct/runs/T1_R2/state.pt"
ROLLOUTS="$W/onq/rollouts_R2_hard.pt"
mkdir -p "$W/onq/runs" logs
cd "$HOME/CS6013"
