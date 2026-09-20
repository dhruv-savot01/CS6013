#!/usr/bin/env python3
"""Entropy-constrained quantization (RDO rounding) for weights.

The idea
--------
Round-to-nearest minimizes distortion at a fixed *number of levels*. But what
costs us memory is the *entropy* of the chosen codes, not the level count -- our
INT4 codes carry 3.385 bits in a 4-bit slot, so the real currency is bits, and
some codes are far cheaper than others (code 0 appears 16% of the time, code +-7
only 0.64%).

So quantize against the objective that actually matters:

    minimise   (w/s - c)^2  +  lambda * (-log2 p(c))

i.e. accept a slightly worse reconstruction when it buys a much cheaper symbol.
This is entropy-constrained scalar quantization (Chou, Lookabaugh & Gray, IEEE
T-IT 1989) and is the same rate-distortion optimized quantization video codecs
use (the "trellis quantization" in H.264/HEVC). Sweeping lambda traces the
rate-distortion curve; lambda -> 0 recovers round-to-nearest.

p(c) is re-estimated from the assignment and iterated, Lloyd-style, so the code
prior and the assignment agree at convergence.

Where the ceiling is
--------------------
Measured: INT4 + rotation gives 11.72% relative error at 3.385 bits of entropy.
The Shannon bound for a Gaussian at that distortion is -log2(0.1172) = 3.093
bits. The 0.29-bit gap matches the 0.254-bit (1.53 dB) space-filling loss that
*any* scalar quantizer pays, so ~0.29 bits is all that entropy-aware scalar
coding can possibly recover -- beyond that needs vector quantization.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn as nn

spec = importlib.util.spec_from_file_location("sub", "rht_gptq_int4_submission/code.py")
sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)


def entropy_of(codes: torch.Tensor, qmin: int, qmax: int) -> tuple[float, torch.Tensor]:
    """Empirical entropy (bits/code) and the code distribution."""
    hist = torch.bincount((codes - qmin).flatten().to(torch.long),
                          minlength=qmax - qmin + 1).double()
    p = (hist / hist.sum()).clamp(min=1e-12)
    return float(-(p * p.log2()).sum()), p


def rdo_quantize(x: torch.Tensor, scale: torch.Tensor, lam: float,
                 qmin: int, qmax: int, iters: int = 4):
    """Entropy-constrained assignment: argmin_c (x/s - c)^2 + lam * bits(c)."""
    xs = x / scale.unsqueeze(-1)
    codes = torch.round(xs).clamp(qmin, qmax)
    levels = torch.arange(qmin, qmax + 1, device=x.device, dtype=x.dtype)
    for _ in range(iters):
        ent, p = entropy_of(codes.to(torch.long), qmin, qmax)
        bits = (-p.log2()).to(x.dtype).to(x.device)          # cost of each symbol
        # cost[..., j] = (xs - level_j)^2 + lam * bits_j
        cost = (xs.unsqueeze(-1) - levels) ** 2 + lam * bits
        codes = levels[cost.argmin(dim=-1)]
    ent, _ = entropy_of(codes.to(torch.long), qmin, qmax)
    return codes, ent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--group", type=int, default=128)
    ap.add_argument("--bits", type=int, default=4)
    args = ap.parse_args()

    qmax = 2 ** (args.bits - 1) - 1
    qmin = -(2 ** (args.bits - 1))

    from transformers import AutoModelForCausalLM
    print("loading model (cpu)...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cpu", trust_remote_code=True)

    mats = []
    for name, mod in model.model.layers.named_modules():
        if isinstance(mod, nn.Linear) and mod.weight.numel() > 5_000_000:
            mats.append((name, mod.weight.detach().to(torch.float32)))
            if len(mats) >= args.layers:
                break
    print(f"sampled {len(mats)} Linear weights\n", flush=True)

    lams = [0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0]
    print(f"{'lambda':>8s} {'entropy':>9s} {'relerr':>9s} {'bound@R':>9s} "
          f"{'gap(bits)':>10s} {'vs RTN: dbits':>14s} {'derr':>9s}")
    print("-" * 78)

    rows = []
    base_ent = base_err = None
    for lam in lams:
        ents, errs = [], []
        for name, w in mats:
            full = f"model.layers.{name}.weight"
            out_d, in_d = w.shape
            x = sub._rotate(w, full, False)
            g = args.group if in_d % args.group == 0 else in_d
            blk = x.reshape(out_d, in_d // g, g)
            scale = blk.abs().amax(dim=2).clamp(min=1e-8) / qmax
            codes, ent = rdo_quantize(blk, scale, lam, qmin, qmax)
            deq = (codes * scale.unsqueeze(-1)).reshape(out_d, in_d)
            recon = sub._rotate(deq, full, True)
            ents.append(ent)
            errs.append(float((recon - w).norm() / w.norm()))
        ent = sum(ents) / len(ents)
        err = sum(errs) / len(errs)
        if base_ent is None:
            base_ent, base_err = ent, err
        bound = 2.0 ** (-ent)
        gap = math.log2(err / bound)
        rows.append({"lambda": lam, "entropy_bits": ent, "relerr": err,
                     "shannon_bound": bound, "gap_bits": gap,
                     "dbits_vs_rtn": ent - base_ent, "derr_vs_rtn": err - base_err})
        print(f"{lam:8.4f} {ent:9.4f} {err:9.4%} {bound:9.4%} {gap:10.3f} "
              f"{ent - base_ent:+14.4f} {err - base_err:+9.4%}", flush=True)

    # the useful summary: bits saved at (nearly) unchanged error
    print()
    for r in rows[1:]:
        if r["derr_vs_rtn"] < 0.005:          # <0.5pp worse error
            print(f"  lambda={r['lambda']}: {-r['dbits_vs_rtn']:.4f} bits/weight cheaper "
                  f"for only {r['derr_vs_rtn']:+.4%} error "
                  f"({-r['dbits_vs_rtn']/ (base_ent+16/args.group):.2%} smaller checkpoint)")

    log = Path("evaluation/results/probes.jsonl")
    with open(log, "a") as fh:
        fh.write(json.dumps({
            "kind": "ecq_rdo", "model": args.model, "bits": args.bits,
            "group": args.group, "n_layers": len(mats), "sweep": rows,
            "finished_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        }) + "\n")
    print(f"\nlogged -> {log}")


if __name__ == "__main__":
    main()
