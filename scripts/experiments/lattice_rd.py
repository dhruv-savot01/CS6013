#!/usr/bin/env python3
"""Rate-distortion study of weight quantizers: scalar vs E8 lattice.

Why this exists
---------------
The INT4 audit showed every rotated weight matrix lands at 11.7% relative
error, matching the closed form for a uniform scalar quantizer on Gaussians.
But the Shannon rate-distortion bound for a Gaussian source at rate R is

    D(R) = sigma^2 * 2^(-2R)   =>   relative RMS error = 2^(-R)

so at R=4 the *floor* is 6.25%, not 11.7%. We are ~0.9 bits from optimal, far
more than the 0.25-bit shaping gain of vector quantization alone accounts for.
This script decomposes that gap into its three recoverable parts:

  1. **Scale waste.** amax-over-a-group sets the step from the group maximum
     (max of 128 Gaussians ~ 2.9 sigma), so the step is larger than MSE-optimal.
     Clipping tighter trades clipping error for smaller step and wins.
  2. **Entropy.** Quantized Gaussian codes are bell-shaped, not uniform, so
     4-bit codes carry < 4 bits of entropy. For a *memory* target (Track 1)
     entropy coding that histogram is free compression.
  3. **Shaping / packing.** A lattice quantizer in n dimensions beats the
     scalar one by up to 1.53 dB (0.25 bits) as n -> inf; E8 captures ~0.65 dB
     of that in 8 dimensions.

Measuring all three on the same (rate, distortion) axes says which are worth
engineering, instead of guessing.

Usage:
    python scripts/lattice_rd.py --layers 8
"""
from __future__ import annotations

import argparse
import math

import torch


# ---------------------------------------------------------------------------
# E8 lattice
# ---------------------------------------------------------------------------
# E8 = D8 u (D8 + 1/2), D8 = { x in Z^8 : sum(x) even }. It is the densest
# lattice packing in 8 dimensions, with normalized second moment
# G(E8) = 0.0716 vs G(Z) = 1/12 = 0.0833 for the scalar case.
# Nearest-point search follows Conway & Sloane, "Fast quantizing and decoding
# algorithms for lattice quantizers and codes" (1982): decode in D8 and in
# D8+1/2, keep whichever is closer. O(n), no codebook stored.


def _closest_d8(x: torch.Tensor) -> torch.Tensor:
    """Nearest point of D8 (integer vectors with even coordinate sum)."""
    r = torch.round(x)
    bad = (r.sum(dim=-1) % 2 != 0)
    if bad.any():
        # Flip the single coordinate whose rounding was least confident
        # (|x - r| closest to 1/2) to its second-nearest integer; this is the
        # cheapest way to change the parity of the sum.
        d = (x - r).abs()
        i = d.argmax(dim=-1, keepdim=True)
        step = torch.sign(x.gather(-1, i) - r.gather(-1, i))
        step = torch.where(step == 0, torch.ones_like(step), step)
        rb = r.clone()
        rb.scatter_(-1, i, r.gather(-1, i) + step)
        r = torch.where(bad.unsqueeze(-1), rb, r)
    return r


def closest_e8(x: torch.Tensor) -> torch.Tensor:
    """Nearest E8 point to each row of ``x`` (``[..., 8]``)."""
    a = _closest_d8(x)
    b = _closest_d8(x - 0.5) + 0.5
    da = (x - a).pow(2).sum(-1)
    db = (x - b).pow(2).sum(-1)
    return torch.where((da <= db).unsqueeze(-1), a, b)


# ---------------------------------------------------------------------------
# rate measurement
# ---------------------------------------------------------------------------


def entropy_bits(codes: torch.Tensor) -> float:
    """Empirical entropy (bits) of an integer code sequence."""
    _, counts = torch.unique(codes, return_counts=True)
    p = counts.double() / counts.sum()
    return float(-(p * p.log2()).sum())


def scalar_rd(w: torch.Tensor, step: float) -> tuple[float, float, float]:
    """Uniform scalar quantization at a given step. -> (raw_bits, ent_bits, relerr)"""
    q = torch.round(w / step)
    deq = q * step
    relerr = float((deq - w).norm() / w.norm())
    codes = (q - q.min()).to(torch.long).flatten()
    nlev = int(codes.max().item()) + 1
    return math.log2(max(nlev, 2)), entropy_bits(codes), relerr


def e8_rd(w: torch.Tensor, step: float) -> tuple[float, float, float]:
    """E8 lattice quantization at a given step. -> (raw_bits, ent_bits, relerr)"""
    flat = w.flatten()
    n = (flat.numel() // 8) * 8
    blocks = flat[:n].reshape(-1, 8) / step
    pts = closest_e8(blocks)
    deq = (pts * step).flatten()
    relerr = float((deq - flat[:n]).norm() / flat[:n].norm())
    # one integer key per 8-dim lattice point, for the entropy/rate estimate
    key = ((pts * 2).to(torch.long) + 16).clamp(0, 63)
    mult = (64 ** torch.arange(8, device=key.device)).unsqueeze(0)
    codes = (key * mult).sum(-1)
    ent = entropy_bits(codes) / 8.0
    raw = math.log2(max(int(torch.unique(codes).numel()), 2)) / 8.0
    return raw, ent, relerr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--layers", type=int, default=8, help="how many Linears to sample")
    ap.add_argument("--synthetic", action="store_true", help="use a Gaussian matrix instead")
    args = ap.parse_args()

    mats: list[tuple[str, torch.Tensor]] = []
    if args.synthetic:
        g = torch.Generator().manual_seed(0)
        mats.append(("gaussian[4096,4096]", torch.randn(4096, 4096, generator=g)))
    else:
        import torch.nn as nn
        from transformers import AutoModelForCausalLM
        print("loading model (cpu)...", flush=True)
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, device_map="cpu", trust_remote_code=True)
        for name, mod in model.model.layers.named_modules():
            if isinstance(mod, nn.Linear) and mod.weight.numel() > 2_000_000:
                mats.append((name, mod.weight.detach().to(torch.float32)))
                if len(mats) >= args.layers:
                    break
        print(f"sampled {len(mats)} Linear weights", flush=True)

    # Rotate into the incoherent basis first -- that is the regime the real
    # submissions quantize in, and it is what makes the Gaussian model apt.
    import importlib.util
    spec = importlib.util.spec_from_file_location("sub", "rht_gptq_int4_submission/code.py")
    sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)

    print()
    print("Each row: a quantizer setting. 'raw' = bits if codes stored flat,")
    print("'ent' = bits after entropy coding, 'relerr' = ||dW||/||W||.")
    print("'bound' = 2^-ent, the Shannon floor at that *entropy* rate.")
    print()
    print(f"{'quantizer':22s} {'raw':>6s} {'ent':>6s} {'relerr':>8s} {'bound':>8s} {'gap(bits)':>10s}")
    print("-" * 68)

    for name, w in mats[:1] if not args.synthetic else mats:
        wr = sub._rotate(w, f"model.layers.{name}.weight", False) if not args.synthetic else w
        sigma = float(wr.std())

        rows = []
        # scalar, step chosen to hit ~4 and ~2 bits of entropy
        for mult, tag in [(0.387, "scalar step .387s"), (1.6, "scalar step 1.6s"),
                          (2.6, "scalar step 2.6s")]:
            raw, ent, rel = scalar_rd(wr, mult * sigma)
            rows.append((tag, raw, ent, rel))
        # E8 at comparable steps
        for mult, tag in [(0.387, "E8 step .387s"), (1.6, "E8 step 1.6s"),
                          (2.6, "E8 step 2.6s")]:
            raw, ent, rel = e8_rd(wr, mult * sigma)
            rows.append((tag, raw, ent, rel))

        print(f"[{name}]  sigma={sigma:.5f}")
        for tag, raw, ent, rel in rows:
            bound = 2.0 ** (-ent)
            # extra bits a perfect coder would need to reach our error
            gap = math.log2(rel / bound) if rel > 0 and bound > 0 else float("nan")
            print(f"{tag:22s} {raw:6.2f} {ent:6.2f} {rel:8.4%} {bound:8.4%} {gap:10.2f}")
        print()


if __name__ == "__main__":
    main()
