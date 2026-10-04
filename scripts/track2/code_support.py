#!/usr/bin/env python3
"""Track 2: what fixed-width format would each tier need for a GPU kernel?

The checkpoints store entropy-coded codes (range coder), which a GEMM kernel
cannot read directly. That coding is variable-length, sequential and
load-time only. A CUDA kernel wants fixed-width codes. For every quantized tensor, this reads
the stored code histogram and reports:
  * H        - entropy actually paid on disk (bits/weight),
  * span     - bits needed to hold every used code at a fixed width,
  * p_in(b)  - fraction of weights whose code fits a b-bit window, i.e. how
               much would need an outlier side-channel if packed at b bits.
Trellis tensors (10% tier) are fixed-rate by construction (k bits per
weight in the bitshift trellis, QTIP arXiv:2406.11235), so they are reported as-is.

    python scripts/track2/code_support.py ~/cs6013_work/nl/w07_c40_sub01 ...
"""

import math
import sys
from collections import defaultdict
from pathlib import Path

import torch


def group_of(name: str) -> str:
    if "embed_tokens" in name:
        return "embedding"
    for g in ("mlp.", "linear_attn.", "self_attn."):
        if g in name:
            return g.rstrip(".") + "." + name.split(g)[1].split(".")[0]
    return "other"


def main() -> None:
    for d in sys.argv[1:]:
        c = torch.load(Path(d) / "compressed.pt", map_location="cpu", weights_only=False)
        sd = c["state_dict"]
        rows = defaultdict(lambda: defaultdict(float))
        tot = defaultdict(float)
        trellis = {n for n, m in c.get("meta", {}).items() if isinstance(m, dict) and "trellis" in m}
        for k in sd:
            if not k.endswith(".__hist") and not k.endswith(".__hist2") and not k.endswith(".__hist_c1"):
                continue
            base = k.rsplit(".__hist", 1)[0]
            if base in trellis:  # its __hist describes packed trellis bytes, not codes
                continue
            hist = sd[k].double()
            n = hist.sum().item()
            if n == 0:
                continue
            p = hist / n
            H = -(p[p > 0] * p[p > 0].log2()).sum().item()
            used = torch.nonzero(hist).flatten()
            span = int(used.max() - used.min()) + 1
            span_bits = math.ceil(math.log2(span)) if span > 1 else 1
            centre = int(torch.argmax(hist))
            fits = {}
            for b in (2, 3, 4, 8):
                lo = centre - (1 << (b - 1)) + 1  # symmetric-ish window around the mode
                lo = max(0, lo)
                hi = lo + (1 << b)
                fits[b] = hist[lo:hi].sum().item() / n
            g = group_of(base)
            r = rows[g]
            r["n"] += n
            r["H"] += H * n
            r["span"] += span_bits * n
            for b in fits:
                r[f"in{b}"] += fits[b] * n
            tot["n"] += n
            tot["H"] += H * n
            tot["span"] += span_bits * n
        # trellis tensors: fixed rate k bits/weight
        for name, m in c.get("meta", {}).items():
            if isinstance(m, dict) and "trellis" in m:
                L, k, V, tile = m["trellis"]
                n = float(math.prod(m["shape"]))
                g = group_of(name) + " (trellis)"
                r = rows[g]
                bpw = k / V
                r["n"] += n
                r["H"] += bpw * n
                r["span"] += bpw * n
                for b in (2, 3, 4, 8):
                    r[f"in{b}"] += n
                tot["n"] += n
                tot["H"] += bpw * n
                tot["span"] += bpw * n
        print(f"\n=== {Path(d).name}")
        print(f"{'group':34s} {'params(M)':>9s} {'H b/w':>6s} {'fixed b/w':>9s} {'in2':>6s} {'in3':>6s} {'in4':>6s}")
        for g in sorted(rows):
            r = rows[g]
            n = r["n"]
            print(f"{g:34s} {n/1e6:9.1f} {r['H']/n:6.2f} {r['span']/n:9.2f} "
                  f"{r['in2']/n:6.3f} {r['in3']/n:6.3f} {r['in4']/n:6.3f}")
        print(f"{'ALL quantized':34s} {tot['n']/1e6:9.1f} {tot['H']/tot['n']:6.2f} {tot['span']/tot['n']:9.2f}")


if __name__ == "__main__":
    main()
