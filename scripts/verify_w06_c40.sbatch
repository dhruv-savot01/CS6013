#!/bin/bash
#SBATCH --job-name=cs6013-vfy40
#SBATCH --partition=a40
#SBATCH --qos=a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
set -euo pipefail
export PATH=/opt/slurm/bin:$PATH
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cd "$HOME/CS6013/24B4238/Week06/Compression_40/Submission01"
echo "=== node: $(hostname) ==="
PY="$HOME/CS6013/.venv/bin/python"
OUT="$HOME/cs6013_work/verify_w06_c40"
rm -rf "$OUT"
"$PY" decompress.py \
  --model_name Qwen/Qwen3.5-4B \
  --checkpoint_path "$HOME/cs6013_work/submissions/compression_40/compressed.pt" \
  --output_path "$OUT"
echo "=== decompressed contents ==="
ls -la "$OUT"
echo "=== generation check ==="
"$PY" - <<'PYEOF'
import os, torch
from transformers import AutoModelForImageTextToText, AutoTokenizer
p = os.path.expanduser("~/cs6013_work/verify_w06_c40")
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B", trust_remote_code=True)
m = AutoModelForImageTextToText.from_pretrained(p, dtype=torch.float16, device_map="cuda", trust_remote_code=True)
m.eval()
c = tok.apply_chat_template([{"role":"user","content":"What is 17*23? Answer with \\boxed{X}."}], tokenize=False, add_generation_prompt=True)
i = tok([c], return_tensors="pt").to(m.device)
o = m.generate(**i, max_new_tokens=200, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
print(tok.decode(o[0, i["input_ids"].shape[1]:], skip_special_tokens=True))
print("=== VERIFY_OK ===")
PYEOF
echo "=== DONE ==="
