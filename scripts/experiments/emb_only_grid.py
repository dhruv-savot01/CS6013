#!/usr/bin/env python3
"""Build a Qwen3.5-4B copy where ONLY the tied embedding is quantized to a fixed b-bit grid.

Purpose: isolate how low the embedding can go on the real benchmark, with every other
tensor bit-identical to the original checkpoint (attention, MLP, norms, fp32 tensors).

Quantizer: per-row uniform midrise grid with exactly 2^b levels, no entropy coding and no
calibration. step = k * RMS(row), where one k per bit width is picked to minimize MSE on a
fixed random sample of rows. Midrise is used so that b=1 is meaningful (+-step/2).
Each step is rounded to fp16, as it would be if stored.

The output dir symlinks every snapshot file except the shard holding the embedding.
"""
import argparse
import glob
import json
import os

import torch
from safetensors import safe_open
from safetensors.torch import save_file

KEY = "model.language_model.embed_tokens.weight"


def quantize(w, bits, k):
    rms = w.pow(2).mean(1, keepdim=True).sqrt()
    step = (k * rms).half().float()
    live = step > 0
    safe = torch.where(live, step, torch.ones_like(step))
    n = 2 ** bits
    q = torch.floor(w / safe).clamp(-n // 2, n // 2 - 1)
    return torch.where(live, (q + 0.5) * safe, w), q


def best_k(w, bits, rows=20000):
    g = torch.Generator().manual_seed(0)
    x = w[torch.randperm(w.shape[0], generator=g)[:rows]]
    grid = torch.linspace(0.05, 3.0, 296)
    errs = [(quantize(x, bits, float(k))[0] - x).pow(2).sum().item() for k in grid]
    return float(grid[int(torch.tensor(errs).argmin())])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bits", type=int, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    snap = sorted(glob.glob(os.path.expanduser(
        "~/.cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots/*")))[0]
    index = json.load(open(f"{snap}/model.safetensors.index.json"))["weight_map"]
    shard = index[KEY]
    os.makedirs(args.out, exist_ok=True)
    for name in os.listdir(snap):
        dst = os.path.join(args.out, name)
        if name != shard and not os.path.lexists(dst):
            os.symlink(os.path.realpath(os.path.join(snap, name)), dst)

    tensors = {}
    with safe_open(f"{snap}/{shard}", "pt") as f:
        metadata = f.metadata()
        for name in f.keys():
            tensors[name] = f.get_tensor(name)

    orig = tensors[KEY]
    w = orig.float()
    k = best_k(w, args.bits)
    deq, q = quantize(w, args.bits, k)
    tensors[KEY] = deq.to(orig.dtype)
    final = tensors[KEY].float()

    tmp = os.path.join(args.out, shard + ".tmp")
    save_file(tensors, tmp, metadata=metadata)
    os.replace(tmp, os.path.join(args.out, shard))

    hist = torch.bincount((q + 2 ** (args.bits - 1)).long().flatten(), minlength=2 ** args.bits).double()
    p = hist[hist > 0] / hist.sum()
    report = {
        "bits": args.bits, "k": round(k, 4), "levels_used": int((hist > 0).sum()),
        "relerr": round(float((final - w).norm() / w.norm()), 4),
        "entropy_bpw": round(float(-(p * p.log2()).sum()), 3),
        "stored_bpw": args.bits + 16 / w.shape[1], "dtype": str(orig.dtype),
        "embedding_MB": round(w.numel() * args.bits / 8e6 + w.shape[0] * 2 / 1e6, 1),
        "zero_rows": int((w.pow(2).sum(1) == 0).sum()),
    }
    json.dump(report, open(os.path.join(args.out, "emb_only_report.json"), "w"), indent=1)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
