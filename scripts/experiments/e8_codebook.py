#!/usr/bin/env python3
"""Exact-rate E8 codebook: the 2^k lowest-norm lattice points.

The earlier lattice probe scaled the lattice to a target point count but then
clamped *coordinates* to [-1,1] -- a cube, not the ball the count assumed, so
the true rate drifted above the claimed one and the comparison was not
apples-to-apples. Enumerating an explicit codebook of exactly 2^k points fixes
that: the rate is k/8 bits per weight by construction, with nothing to infer.

E8 = D8 u (D8 + 1/2), D8 = {x in Z^8 : sum(x) even}. Shell sizes are
240*sigma_3(n) at norm^2 = 2n, so cumulative counts run
1, 241, 2401, 9121, 26641, 56881, 117361, ... -- a 2^16 codebook reaches into
the norm^2 = 12 shell.
"""
from __future__ import annotations

import argparse
import itertools
import math
from pathlib import Path

import torch


def enumerate_e8(max_norm2: float) -> torch.Tensor:
    """All E8 points with squared norm <= max_norm2."""
    lim = int(math.floor(math.sqrt(max_norm2))) + 1
    out = []

    # D8: integer coords, even sum
    rng = torch.arange(-lim, lim + 1, dtype=torch.float32)
    for chunk in itertools.product(rng.tolist(), repeat=4):
        head = torch.tensor(chunk, dtype=torch.float32)
        hn = float((head ** 2).sum())
        if hn > max_norm2:
            continue
        tail = torch.cartesian_prod(*([rng] * 4))
        keep = (tail ** 2).sum(1) + hn <= max_norm2
        tail = tail[keep]
        if tail.numel() == 0:
            continue
        full = torch.cat([head.repeat(tail.shape[0], 1), tail], dim=1)
        full = full[(full.sum(1) % 2 == 0)]
        if full.numel():
            out.append(full)

    # D8 + 1/2: half-integer coords, sum even (x = y + 1/2*1, y in D8)
    rngh = rng + 0.5
    for chunk in itertools.product(rngh.tolist(), repeat=4):
        head = torch.tensor(chunk, dtype=torch.float32)
        hn = float((head ** 2).sum())
        if hn > max_norm2:
            continue
        tail = torch.cartesian_prod(*([rngh] * 4))
        keep = (tail ** 2).sum(1) + hn <= max_norm2
        tail = tail[keep]
        if tail.numel() == 0:
            continue
        full = torch.cat([head.repeat(tail.shape[0], 1), tail], dim=1)
        full = full[(full.sum(1) % 2 == 0)]
        if full.numel():
            out.append(full)

    pts = torch.cat(out, dim=0)
    return torch.unique(pts, dim=0)


def build_codebook(k: int, max_norm2: float = 14.0) -> torch.Tensor:
    """The 2^k lowest-norm E8 points -> rate exactly k/8 bits per weight."""
    pts = enumerate_e8(max_norm2)
    norms = (pts ** 2).sum(1)
    order = torch.argsort(norms)
    need = 2 ** k
    if pts.shape[0] < need:
        raise ValueError(f"only {pts.shape[0]} points within norm^2<={max_norm2}, need {need}")
    return pts[order[:need]].contiguous()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bits", type=float, default=2.0, help="bits per weight (k = 8*bits)")
    ap.add_argument("--max-norm2", type=float, default=14.0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    k = int(round(args.bits * 8))
    print(f"building 2^{k} = {2**k:,} point E8 codebook ({args.bits} bits/weight)...", flush=True)
    cb = build_codebook(k, args.max_norm2)
    n2 = (cb ** 2).sum(1)
    print(f"  codebook {tuple(cb.shape)}  norm^2 range [{n2.min():.1f}, {n2.max():.1f}]")
    # G(E8) sanity: normalized second moment should be ~0.0716 vs 1/12=0.0833
    print(f"  mean norm^2 = {n2.mean():.3f}")
    out = Path(args.out or f"evaluation/results/e8_cb_{k}bit.pt")
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"bits": args.bits, "k": k, "codebook": cb}, out)
    print(f"  saved -> {out}")


if __name__ == "__main__":
    main()
