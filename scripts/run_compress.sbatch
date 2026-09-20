#!/bin/bash
#SBATCH --job-name=cs6013-compress
#SBATCH --partition=a40
#SBATCH --qos=a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
#
# Build a compressed checkpoint + restored bf16 model ONCE, so that several
# sharded eval jobs can share it instead of each repeating GPTQ calibration.
#
#   TAG         names the work artifacts
#   SUBMISSION  submission directory
#   MODEL       HF model id
#   CS6013_*    passed through to the submission

set -euo pipefail
export PATH=/opt/slurm/bin:$PATH
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cd "$HOME/CS6013"

PY="$HOME/CS6013/.venv/bin/python"
MODEL="${MODEL:-Qwen/Qwen3.5-4B}"
TAG="${TAG:?TAG required}"
SUBMISSION="${SUBMISSION:?SUBMISSION required}"
WORK="$HOME/cs6013_work/queue"
mkdir -p "$WORK" logs
COMPRESSED="$WORK/${TAG}.pt"
RESTORED="$WORK/${TAG}_hf"

echo "=== node: $(hostname) job=${SLURM_JOB_ID:-none} tag=$TAG ==="
echo "=== config: $(env | grep '^CS6013_' | sort | paste -sd, - || echo defaults) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv || true

if [ -d "$RESTORED" ]; then
  echo "=== restored model already present, nothing to do ==="
  exit 0
fi

"$PY" - <<PYEOF
import importlib.util
from transformers import AutoTokenizer

spec = importlib.util.spec_from_file_location("submission", "$HOME/CS6013/$SUBMISSION/code.py")
sub = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sub)

sub.convert_from_hf_checkpoint("$MODEL", "$COMPRESSED")
sub.convert_to_hf_checkpoint("$MODEL", "$COMPRESSED", "$RESTORED")
AutoTokenizer.from_pretrained("$MODEL", trust_remote_code=True).save_pretrained("$RESTORED")
print("restore complete")
PYEOF

echo "=== checkpoint size ==="
"$PY" - <<PYEOF
import sys
sys.path.insert(0, "evaluation")
from pathlib import Path
from eval_submission import print_checkpoint_size
print_checkpoint_size(Path("$COMPRESSED"))
PYEOF
echo "=== compress done tag=$TAG ==="
