#!/usr/bin/env python3
"""Rank-8 recovery adapter on the CLAQ build, with the frozen 20% tier's own recipe.

Calls the Week08 20% code unchanged: compression.distill.distill_lora (same traces, rank 8, alpha 32, lr 2e-4,
100 steps x 16, seed 0) and compression.adapter._q8 (int8 factors, fp16 row scales). Merges the stored
adapter exactly as decompression/dequantize.py does: W = Q + (alpha / r) * deq(B) @ deq(A), in float, then bf16.
That matches how e20_r3_r8rev3_hf (submitted 20% model) was made from e20_r3_hf.
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "24B4238/Week08/Compression_20/Submission01"))
from compression.adapter import _q8  # noqa: E402
from compression.distill import distill_lora  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--student", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()
ckpt = sorted(Path("~/.cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots").expanduser().glob("*"))[0]
student, out = Path(args.student), Path(args.out)

adapter = distill_lora(str(student), str(ckpt))
out.mkdir(parents=True, exist_ok=True)
torch.save(adapter, out / "adapter_fp32.pt")
scale = adapter["alpha"] / adapter["rank"]
delta, nbytes = {}, 0
for name, f in adapter["lora"].items():
    qa, sa = _q8(f["A"].float())
    qb, sb = _q8(f["B"].float())
    nbytes += qa.numel() + qb.numel() + 2 * (sa.numel() + sb.numel())
    delta[name] = ((qb.float() * sb.float()) @ (qa.float() * sa.float())) * scale

index = json.load(open(student / "model.safetensors.index.json"))["weight_map"]
assert all(k in index for k in delta)
shards = sorted(set(index.values()))
for p in student.iterdir():
    if p.name not in shards and not (out / p.name).exists() and p.name not in ("build_report.json",):
        os.symlink(os.path.realpath(p), out / p.name)
done = 0
for shard in shards:
    tensors = {}
    with safe_open(student / shard, "pt") as f:
        meta = f.metadata()
        for k in f.keys():
            t = f.get_tensor(k)
            if k in delta:
                t = (t.float() + delta[k]).to(t.dtype)
                done += 1
            tensors[k] = t
    save_file(tensors, out / (shard + ".tmp"), metadata=meta)
    os.replace(out / (shard + ".tmp"), out / shard)
assert done == len(delta)
rep = json.load(open(student / "build_report.json"))["summary"]
total = rep["total_bytes"] + nbytes
r = dict(student=str(student), adapter_bytes=nbytes, merged=done, total_bytes=total,
         pct_of_bf16=round(100 * total / 8_411_502_592, 3))
json.dump(r, open(out / "adapter_report.json", "w"), indent=1)
print("ADAPTER_RESULT", json.dumps(r), flush=True)
