#!/bin/bash
#SBATCH --job-name=cs6013-sub20
#SBATCH --partition=a40
#SBATCH --qos=a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
set -euo pipefail
export PATH=/opt/slurm/bin:$PATH
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cd "$HOME/CS6013/24b4238/Week01/Compression_20/Submission01"
echo "=== node: $(hostname) job=${SLURM_JOB_ID:-none} ==="
nvidia-smi --query-gpu=name,memory.total --format=csv || true

PY="$HOME/CS6013/.venv/bin/python"
WORK="$HOME/cs6013_work/sub20"
mkdir -p "$WORK"

echo "=== [1/3] compress ==="
"$PY" compress.py \
  --model_name Qwen/Qwen3.5-4B \
  --checkpoint_path Qwen/Qwen3.5-4B \
  --output_path "$WORK/compressed"

echo "=== checkpoint directory contents/sizes ==="
ls -la "$WORK/compressed"
du -sh "$WORK/compressed"

echo "=== [2/3] decompress ==="
"$PY" decompress.py \
  --model_name Qwen/Qwen3.5-4B \
  --checkpoint_path "$WORK/compressed" \
  --output_path "$WORK/decompressed"

echo "=== [3/3] sanity generation ==="
"$PY" - <<'PYEOF'
import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

path = __import__("os").path.expanduser("~/cs6013_work/sub20/decompressed")
tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
model = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.float16, device_map="cuda", trust_remote_code=True)
model.eval()

prompt = "What is 17*23? Reason briefly, then answer with \\boxed{X}."
chat = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
inputs = tok([chat], return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=300, do_sample=False,
                     pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
text = tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
print("=== GENERATION ===")
print(text)
print("=== OK ===")
PYEOF

echo "=== DONE ==="
