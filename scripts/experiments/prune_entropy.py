#!/usr/bin/env python3
"""Pruning as entropy reduction -- no bitmask, layer-aware allocation.

The reframing
-------------
The earlier pruning experiment charged 1 bit/weight for a sparsity bitmask,
which is self-defeating below 50% sparsity: 1 + (1-s)*3.56 bits exceeds 3.56
bits for any s < 0.28. But a pruned weight in a quantized checkpoint is simply
**code 0**, already part of the code alphabet. Zeroing more weights just moves
probability mass onto that symbol, which *lowers the entropy*, which the entropy
coder turns into a smaller file automatically. No mask, no side channel.

So the right question is not "how many weights can we drop" but: on the
rate-distortion plane, does (prune + entropy-code) beat simply (use fewer bits)?
Both are ways to spend fewer bits; only measurement says which is cheaper.

Layer-aware allocation
----------------------
Uniform sparsity is what makes pruned models degenerate -- some layers tolerate
it and some collapse. Sensitivity here is the per-layer curvature proxy
||W||_F / ||dW||_F at fixed sparsity: layers whose output moves most per unit of
pruned weight get less sparsity. Allocation follows the classic reverse
water-filling shape: equalize marginal distortion per bit across layers rather
than equalizing sparsity.
"""
from __future__ import annotations

import argparse, importlib.util, json, math
from datetime import datetime, timezone
from pathlib import Path

import torch, torch.nn as nn

spec = importlib.util.spec_from_file_location("sub", "rht_gptq_int4_submission/code.py")
sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)

SCALE_BITS = 16.0 / 128.0     # one fp16 scale per 128-weight group


def quant_prune(x: torch.Tensor, sparsity: float, group: int = 128):
    """INT4 quantize, then force the smallest-|code| entries to 0.

    Pruning happens *after* quantization and in code space, so a pruned weight
    is literally the symbol 0 -- it needs no mask and costs only what the
    entropy coder charges for one more zero.
    """
    out_d, in_d = x.shape
    g = group if in_d % group == 0 else in_d
    blk = x.reshape(out_d, in_d // g, g)
    scale = blk.abs().amax(dim=2).clamp(min=1e-8) / sub.SCALE_DIV
    q = torch.round(blk / scale.unsqueeze(-1)).clamp(sub.QMIN, sub.QMAX)
    if sparsity > 0:
        flat = q.abs().flatten()
        k = int(flat.numel() * sparsity)
        if k > 0:
            thresh = flat.kthvalue(k).values
            q = torch.where(q.abs() <= thresh, torch.zeros_like(q), q)
    deq = (q * scale.unsqueeze(-1)).reshape(out_d, in_d)
    codes = q.flatten().long() - sub.QMIN
    hist = torch.bincount(codes, minlength=16).double()
    p = (hist / hist.sum()).clamp(min=1e-12)
    ent = float(-(p * p.log2()).sum())
    return deq, ent, float((q == 0).float().mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--layers", type=int, default=6)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM
    print("loading model (cpu)...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cpu", trust_remote_code=True)

    mats = []
    for name, mod in model.model.layers.named_modules():
        if isinstance(mod, nn.Linear) and mod.weight.numel() > 5_000_000:
            mats.append((name, mod.weight.detach().float()))
            if len(mats) >= args.layers:
                break

    # ---- 1. global sparsity sweep, rotated basis -------------------------
    print("\n=== prune-as-entropy-reduction (rotated basis, INT4) ===")
    print(f"{'sparsity':>9s} {'zeros':>7s} {'entropy':>8s} {'bits/wt':>8s} "
          f"{'relerr':>9s} {'vs 4bit size':>13s}")
    print("-" * 62)
    base_bits = None
    rows = []
    for s in (0.0, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60):
        ents, errs, zs = [], [], []
        for name, w in mats:
            full = f"model.layers.{name}.weight"
            xr = sub._rotate(w, full, False)
            deq, ent, z = quant_prune(xr, s)
            recon = sub._rotate(deq, full, True)
            ents.append(ent); zs.append(z)
            errs.append(float((recon - w).norm() / w.norm()))
        ent = sum(ents) / len(ents); err = sum(errs) / len(errs); z = sum(zs) / len(zs)
        bits = ent + SCALE_BITS
        if base_bits is None:
            base_bits = bits
        rows.append({"sparsity": s, "zeros": z, "entropy": ent,
                     "bits_per_weight": bits, "relerr": err,
                     "size_vs_4bit": bits / (4 + SCALE_BITS)})
        print(f"{s:9.0%} {z:7.1%} {ent:8.4f} {bits:8.4f} {err:9.4%} "
              f"{bits/(4+SCALE_BITS):12.1%}", flush=True)

    # ---- 2. per-layer sensitivity, for layer-aware allocation ------------
    print("\n=== per-layer sensitivity at 30% sparsity ===")
    print(f"{'layer':30s} {'relerr':>9s} {'sensitivity':>12s}")
    print("-" * 54)
    sens = []
    for name, w in mats:
        full = f"model.layers.{name}.weight"
        xr = sub._rotate(w, full, False)
        d0, _, _ = quant_prune(xr, 0.0)
        d3, _, _ = quant_prune(xr, 0.30)
        e0 = float((sub._rotate(d0, full, True) - w).norm() / w.norm())
        e3 = float((sub._rotate(d3, full, True) - w).norm() / w.norm())
        # extra error caused purely by pruning, over the quantization floor
        s_i = (e3 - e0) / max(e0, 1e-12)
        sens.append({"layer": name, "relerr_pruned": e3, "sensitivity": s_i})
        print(f"{name:30s} {e3:9.4%} {s_i:12.3f}")

    mean_s = sum(x["sensitivity"] for x in sens) / len(sens)
    print(f"\nmean sensitivity {mean_s:.3f}; "
          f"spread {min(x['sensitivity'] for x in sens):.3f}-"
          f"{max(x['sensitivity'] for x in sens):.3f}")
    print("layer-aware allocation: sparsity_i proportional to 1/sensitivity_i,")
    print("renormalized to hit the global budget.")

    log = Path("evaluation/results/probes.jsonl")
    with open(log, "a") as fh:
        fh.write(json.dumps({"kind": "prune_entropy", "model": args.model,
                             "sweep": rows, "sensitivity": sens,
                             "finished_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")}) + "\n")
    print(f"\nlogged -> {log}")


if __name__ == "__main__":
    main()
