#!/usr/bin/env python3
"""Is the *choice* of rotation worth searching? (free-manifold orientation search)

Background
----------
Certain transformations leave a transformer's function exactly unchanged --
orthogonal rotations folded through the residual stream (QuaRot, arXiv:2404.00456),
per-channel scale migration between consecutive linears (SmoothQuant/AWQ), and
permutations. They form a manifold of functionally identical models, so moving
along it costs *nothing* in loss while changing quantization error. SpinQuant
(arXiv:2405.16406) learns the rotation on that manifold.

Our submissions currently draw the rotation from a fixed PRNG seed (0x5EED) and
never consider alternatives -- yet the seed is the *only* thing stored (4 bytes),
so trying N seeds and keeping the best costs zero extra storage.

The audit showed random rotation already drives every weight matrix to 11.71%
relative INT4 error, the closed-form floor for scalar quantization of Gaussians.
So "make it more Gaussian" is saturated. The open question this script answers:
how much does the *particular* rotation matter, under
  (a) plain weight error ||dW||/||W||, and
  (b) the Hessian-weighted error tr(E H E^T) that actually tracks loss?
If the spread across seeds is material, seed search is free accuracy.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn as nn

spec = importlib.util.spec_from_file_location("sub", "rht_gptq_int4_submission/code.py")
sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)


def quant_with_seed(w: torch.Tensor, name: str, seed: int, group: int):
    """RTN INT4 in the rotated basis, with the rotation seed overridden."""
    old = sub.ROTATION_SEED
    sub.ROTATION_SEED = seed
    try:
        out_d, in_d = w.shape
        x = sub._rotate(w, name, False)
        g = group if in_d % group == 0 else in_d
        blk = x.reshape(out_d, in_d // g, g)
        scale = blk.abs().amax(dim=2).clamp(min=1e-8) / sub.SCALE_DIV
        q = torch.round(blk / scale.unsqueeze(-1)).clamp(sub.QMIN, sub.QMAX)
        deq = (q * scale.unsqueeze(-1)).reshape(out_d, in_d)
        return sub._rotate(deq, name, True)
    finally:
        sub.ROTATION_SEED = old


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--seeds", type=int, default=24)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--group", type=int, default=128)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM
    print("loading model (cpu)...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cpu", trust_remote_code=True)

    picked = []
    for name, mod in model.model.layers.named_modules():
        if isinstance(mod, nn.Linear) and mod.weight.numel() > 5_000_000:
            picked.append((name, mod.weight.detach().to(torch.float32)))
            if len(picked) >= args.layers:
                break

    # A realistic Hessian stand-in: power-law spectrum in a random basis. The
    # absolute numbers are not the point -- the *spread across rotations* is.
    gen = torch.Generator().manual_seed(11)
    rows = []
    for name, w in picked:
        in_d = w.shape[1]
        ev = torch.logspace(0, -3, in_d)                       # 3 decades of decay
        Qr, _ = torch.linalg.qr(torch.randn(in_d, in_d, generator=gen))
        H = (Qr * ev.unsqueeze(0)) @ Qr.t()
        H = (H + H.t()) / 2

        def hess_quad(m):
            """tr(M H M^T) = sum((M@H) * M) -- avoids the [out,out] product."""
            return float(((m @ H) * m).sum())

        base_w = hess_quad(w)
        rel_errs, hess_errs = [], []
        for s in range(args.seeds):
            deq = quant_with_seed(w, f"model.layers.{name}.weight", 0x5EED + s * 7919, args.group)
            e = deq - w
            rel_errs.append(float(e.norm() / w.norm()))
            hess_errs.append(hess_quad(e) / base_w)
        rel = torch.tensor(rel_errs)
        hes = torch.tensor(hess_errs)
        rows.append({
            "layer": name, "shape": list(w.shape),
            "relerr_mean": rel.mean().item(), "relerr_min": rel.min().item(),
            "relerr_max": rel.max().item(), "relerr_std": rel.std().item(),
            "hess_mean": hes.mean().item(), "hess_min": hes.min().item(),
            "hess_max": hes.max().item(), "hess_std": hes.std().item(),
            "hess_gain_best_vs_mean": (hes.mean() / hes.min()).item(),
        })
        print(f"\n[{name}] {tuple(w.shape)}  over {args.seeds} rotation seeds")
        print(f"  weight relerr : mean {rel.mean():.4%}  min {rel.min():.4%}  "
              f"max {rel.max():.4%}  spread {(rel.max()-rel.min()):.4%}")
        print(f"  Hessian-wtd   : mean {hes.mean():.5f}  min {hes.min():.5f}  "
              f"max {hes.max():.5f}  best/mean {hes.mean()/hes.min():.3f}x")
        print(f"  -> picking the best of {args.seeds} seeds would cut the loss proxy "
              f"by {(1 - hes.min()/hes.mean()):.1%} at zero storage cost", flush=True)

    log = Path("evaluation/results/probes.jsonl")
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a") as fh:
        fh.write(json.dumps({
            "kind": "rotation_seed_search", "model": args.model,
            "seeds": args.seeds, "group": args.group, "layers": rows,
            "finished_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        }) + "\n")
    print(f"\nlogged -> {log}")


if __name__ == "__main__":
    main()
