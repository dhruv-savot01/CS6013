#!/usr/bin/env python3
"""Can a basis be found where weights are SPARSE rather than Gaussian?

The tension this measures
-------------------------
Our Hadamard rotation deliberately Gaussianizes the weights -- and the Gaussian
is the MAXIMUM-entropy distribution for a given variance. So the rotation
maximizes exactly the quantity we pay for in bits. It buys quantization accuracy
(kills outliers, one scale serves a whole group) at a direct cost in
compressibility, and nobody has measured which side of that trade wins for a
*memory* target.

The alternative is classical transform coding: instead of Gaussianizing, find a
basis where energy concentrates into few coefficients, so most quantize to zero
and cost almost nothing to code. That is what DCT/wavelets do for images.

Whether it is possible at all depends on structure. For an isotropic Gaussian
matrix every orthonormal basis looks identical -- the differential entropy of a
Gaussian depends on det(Cov), which is rotation invariant -- so NO transform can
sparsify it. Sparsity is only available if the spectrum is anisotropic. The
singular value spectrum therefore decides the question outright.

Measures, per layer:
  1. INT4 code entropy WITH vs WITHOUT the Hadamard rotation (the trade above).
  2. Singular value spectrum decay + energy concentration (is sparsity available?).
  3. Code entropy in the SVD basis (does the best linear basis beat random?).
"""
from __future__ import annotations

import argparse, importlib.util, json, math
from datetime import datetime, timezone
from pathlib import Path

import torch, torch.nn as nn

spec = importlib.util.spec_from_file_location("sub", "rht_gptq_int4_submission/code.py")
sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)


def code_stats(x: torch.Tensor, group: int = 128):
    """INT4 quantize a matrix in whatever basis it arrives in; return (entropy, relerr, zero_frac)."""
    out_d, in_d = x.shape
    g = group if in_d % group == 0 else in_d
    blk = x.reshape(out_d, in_d // g, g)
    scale = blk.abs().amax(dim=2).clamp(min=1e-8) / sub.SCALE_DIV
    q = torch.round(blk / scale.unsqueeze(-1)).clamp(sub.QMIN, sub.QMAX)
    deq = (q * scale.unsqueeze(-1)).reshape(out_d, in_d)
    codes = q.flatten().long() - sub.QMIN
    hist = torch.bincount(codes, minlength=16).double()
    p = (hist / hist.sum()).clamp(min=1e-12)
    ent = float(-(p * p.log2()).sum())
    zero = float((q == 0).float().mean())
    rel = float((deq - x).norm() / x.norm())
    return ent, rel, zero


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--layers", type=int, default=4)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM
    print("loading model (cpu)...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cpu", trust_remote_code=True)

    mats = []
    for name, mod in model.model.layers.named_modules():
        if isinstance(mod, nn.Linear) and 5_000_000 < mod.weight.numel() < 30_000_000:
            mats.append((name, mod.weight.detach().float()))
            if len(mats) >= args.layers:
                break

    rows = []
    for name, w in mats:
        full = f"model.layers.{name}.weight"
        print(f"\n=== {name} {tuple(w.shape)} ===", flush=True)

        e_raw, r_raw, z_raw = code_stats(w)
        e_rot, r_rot, z_rot = code_stats(sub._rotate(w, full, False))
        print(f"  {'basis':12s} {'entropy':>8s} {'relerr':>9s} {'zeros':>8s}")
        print(f"  {'original':12s} {e_raw:8.4f} {r_raw:9.4%} {z_raw:8.2%}")
        print(f"  {'hadamard':12s} {e_rot:8.4f} {r_rot:9.4%} {z_rot:8.2%}")

        # --- is sparsity available at all? singular value spectrum ---
        sv = torch.linalg.svdvals(w.double())
        energy = (sv ** 2)
        cum = energy.cumsum(0) / energy.sum()
        k50 = int((cum < 0.50).sum()) + 1
        k90 = int((cum < 0.90).sum()) + 1
        k99 = int((cum < 0.99).sum()) + 1
        r = min(w.shape)
        # flat spectrum (isotropic) would need 50%/90%/99% of the ranks
        print(f"  spectrum: rank {r}, 50% energy in {k50} ({k50/r:.1%} of ranks), "
              f"90% in {k90} ({k90/r:.1%}), 99% in {k99} ({k99/r:.1%})")
        print(f"            sv_max/sv_med = {float(sv[0]/sv[r//2]):.2f}, "
              f"stable rank = {float(energy.sum()/energy[0]):.1f} / {r}")

        # --- best linear basis: rotate into the right singular vectors ---
        U, S, Vh = torch.linalg.svd(w.double(), full_matrices=False)
        w_svd = (w.double() @ Vh.t()).float()      # coefficients in the SVD basis
        e_svd, r_svd, z_svd = code_stats(w_svd)
        print(f"  {'svd basis':12s} {e_svd:8.4f} {r_svd:9.4%} {z_svd:8.2%}")

        rows.append({"layer": name, "shape": list(w.shape),
                     "entropy_original": e_raw, "entropy_hadamard": e_rot,
                     "entropy_svd": e_svd, "relerr_original": r_raw,
                     "relerr_hadamard": r_rot, "relerr_svd": r_svd,
                     "zerofrac_original": z_raw, "zerofrac_hadamard": z_rot,
                     "zerofrac_svd": z_svd, "rank": r,
                     "k50": k50, "k90": k90, "k99": k99,
                     "stable_rank": float(energy.sum() / energy[0])})

    print("\n" + "=" * 72)
    me_raw = sum(r["entropy_original"] for r in rows) / len(rows)
    me_rot = sum(r["entropy_hadamard"] for r in rows) / len(rows)
    me_svd = sum(r["entropy_svd"] for r in rows) / len(rows)
    mr_raw = sum(r["relerr_original"] for r in rows) / len(rows)
    mr_rot = sum(r["relerr_hadamard"] for r in rows) / len(rows)
    mr_svd = sum(r["relerr_svd"] for r in rows) / len(rows)
    print(f"mean entropy  original {me_raw:.4f} | hadamard {me_rot:.4f} | svd {me_svd:.4f} bits")
    print(f"mean relerr   original {mr_raw:.4%} | hadamard {mr_rot:.4%} | svd {mr_svd:.4%}")
    print(f"\nrotation costs {me_rot - me_raw:+.4f} bits of entropy "
          f"and buys {mr_raw - mr_rot:+.4%} of error")

    log = Path("evaluation/results/probes.jsonl")
    with open(log, "a") as fh:
        fh.write(json.dumps({"kind": "sparsify_probe", "model": args.model,
                             "layers": rows,
                             "finished_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")}) + "\n")
    print(f"logged -> {log}")


if __name__ == "__main__":
    main()
