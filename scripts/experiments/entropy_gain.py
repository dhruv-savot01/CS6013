#!/usr/bin/env python3
"""How much does entropy coding save on the *actual* INT4 pipeline?

The submissions store 4-bit codes flat: 4 bits + 16/group scale bits. But the
codes are not uniformly distributed -- after the Hadamard rotation the weights
are near-Gaussian, so group-128 amax scaling puts most codes near zero and the
extreme levels are rare. The entropy of that histogram is the real information
content, and for a Track-1 *memory* target the gap between it and 4 bits is
free compression: identical weights, identical accuracy, smaller checkpoint.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM

spec = importlib.util.spec_from_file_location("sub", "rht_gptq_int4_submission/code.py")
sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)


def quantize_like_submission(w: torch.Tensor, name: str, group: int, rotate: bool):
    """Exactly the submission's RTN path: rotate, group-128 amax, int4 codes."""
    out_d, in_d = w.shape
    x = sub._rotate(w, name, False) if rotate else w
    g = group if in_d % group == 0 else in_d
    blk = x.reshape(out_d, in_d // g, g)
    scale = blk.abs().amax(dim=2).clamp(min=1e-8) / sub.SCALE_DIV
    q = torch.round(blk / scale.unsqueeze(-1)).clamp(sub.QMIN, sub.QMAX)
    deq = (q * scale.unsqueeze(-1)).reshape(out_d, in_d)
    recon = sub._rotate(deq, name, True) if rotate else deq
    relerr = float((recon - w).norm() / w.norm())
    return q.to(torch.int8).flatten(), relerr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--group", type=int, default=128)
    args = ap.parse_args()

    print("loading model (cpu)...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cpu", trust_remote_code=True)

    hist = Counter()
    tot_err, n_layers, n_params = 0.0, 0, 0
    for name, mod in model.model.layers.named_modules():
        if not isinstance(mod, nn.Linear) or mod.weight.numel() < 1_000_000:
            continue
        w = mod.weight.detach().to(torch.float32)
        codes, relerr = quantize_like_submission(
            w, f"model.layers.{name}.weight", args.group, rotate=True)
        vals, counts = torch.unique(codes, return_counts=True)
        for v, c in zip(vals.tolist(), counts.tolist()):
            hist[v] += c
        tot_err += relerr
        n_params += w.numel()
        n_layers += 1
        if n_layers >= args.layers:
            break

    total = sum(hist.values())
    p = torch.tensor([hist[k] / total for k in sorted(hist)], dtype=torch.float64)
    entropy = float(-(p * p.log2()).sum())
    print(f"\nsampled {n_layers} Linears, {n_params:,} params, "
          f"mean relerr {tot_err/n_layers:.4%}")
    print("\nINT4 code histogram (after rotation, group-%d amax):" % args.group)
    for k in sorted(hist):
        frac = hist[k] / total
        print(f"  code {k:+3d}: {frac:7.4%} {'#' * int(frac * 200)}")

    scale_bits = 16.0 / args.group
    raw = 4.0 + scale_bits
    coded = entropy + scale_bits
    print(f"\n  code entropy      : {entropy:.4f} bits/weight  (vs 4.0 stored)")
    print(f"  with group scales : {coded:.4f} vs {raw:.4f} bits/weight")
    print(f"  entropy-coding win: {(1 - coded / raw):.2%} smaller, zero accuracy cost")

    linear_params = 3_569_090_560
    emb_params = 635_699_200
    bf16_bytes = 8_411_502_592
    cur = linear_params * raw / 8 + emb_params * 2
    ent_lin = linear_params * coded / 8 + emb_params * 2
    ent_both = linear_params * coded / 8 + emb_params * coded / 8
    print(f"\n  checkpoint projections (linears + tied embedding):")
    print(f"    INT4 flat, bf16 emb      : {cur/1e6:8.0f} MB  ({bf16_bytes/cur:.2f}x)")
    print(f"    + entropy coded linears  : {ent_lin/1e6:8.0f} MB  ({bf16_bytes/ent_lin:.2f}x)")
    print(f"    + entropy coded embedding: {ent_both/1e6:8.0f} MB  ({bf16_bytes/ent_both:.2f}x)")

    log = Path("evaluation/results/probes.jsonl")
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a") as fh:
        fh.write(json.dumps({
            "kind": "entropy_gain",
            "model": args.model,
            "group": args.group,
            "n_layers_sampled": n_layers,
            "n_params_sampled": n_params,
            "mean_relerr": round(tot_err / n_layers, 6),
            "code_entropy_bits": round(entropy, 5),
            "raw_bits_per_weight": raw,
            "coded_bits_per_weight": round(coded, 5),
            "savings_frac": round(1 - coded / raw, 5),
            "finished_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        }) + "\n")
    print(f"\nlogged -> {log}")


if __name__ == "__main__":
    main()
