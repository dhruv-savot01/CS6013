#!/usr/bin/env python3
"""Adapter soup for the 10% tier: average several recovery runs on the same quantized base, refit to one adapter.

Each member i (recover.py state on the same compressed base Q) gives every adapted linear the effective weight
    W_i = diag(g_i) Q diag(c_i) + s_i B_i A_i.
The soup is the mean W_avg = mean_i W_i (model soups: Wortsman et al., arXiv:2203.05482, uniform soup of fine-tunes
that share an initialization). To store it in the same format, the gains are averaged (g, c = mean g_i, mean c_i)
and the remainder R = W_avg - diag(g) Q diag(c) is truncated by SVD to rank r, so the size equals one rank-r member.
Free params (norms, dt_bias, A_log; stored raw) are averaged. Writes a recover.py-format state.pt for pack_adapter.py.

    python scripts/tenpct/soup.py --base ~/cs6013_work/nl/t10_P75_act_hf --rank 16 \
        --states runs/P75_R400X/state.pt runs/R24X600/state.pt ... --out runs/SOUP16/state.pt
"""
import argparse
from pathlib import Path

import torch
from safetensors import safe_open

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True, help="restored HF dir of the quantized base (no adapter)")
ap.add_argument("--states", nargs="+", required=True)
ap.add_argument("--rank", type=int, required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
dev = "cuda"

sts = [torch.load(p, map_location="cpu") for p in a.states]
names = sorted(sts[0]["adapters"])
for st in sts[1:]:
    assert sorted(st["adapters"]) == names, "members must adapt the same linears"
handles = [safe_open(str(f), "pt", device="cpu") for f in sorted(Path(a.base).glob("*.safetensors"))]


def base_weight(name):
    for key in (name, "model.language_model." + name[len("model."):] if name.startswith("model.") and
                not name.startswith("model.language_model.") else name):
        for h in handles:
            if key in h.keys():
                return h.get_tensor(key)
    raise KeyError(name)


r = a.rank
alpha = 2.0 * r  # scale 2, as in the members
scale = alpha / r
out = {"rank": r, "alpha": alpha, "adapters": {}, "free": {}, "step": 0,
       "soup_of": [str(p) for p in a.states]}
err_num = err_den = 0.0
for n in names:
    Q = base_weight(n).to(dev, torch.float32)
    W = torch.zeros_like(Q)
    gs, cs = [], []
    for st in sts:
        f = st["adapters"][n]
        g = f["g"].to(dev).float() if "g" in f else torch.ones(Q.shape[0], device=dev)
        c = f["c"].to(dev).float() if "c" in f else torch.ones(Q.shape[1], device=dev)
        Wi = g[:, None] * Q * c[None, :]
        if "A" in f:
            si = st["alpha"] / max(st["rank"], 1)
            Wi = Wi + si * (f["B"].to(dev).float() @ f["A"].to(dev).float())
        W += Wi / len(sts)
        gs.append(g)
        cs.append(c)
    g, c = torch.stack(gs).mean(0), torch.stack(cs).mean(0)
    R = W - g[:, None] * Q * c[None, :]
    U, S, Vh = torch.linalg.svd(R, full_matrices=False)
    sq = (S[:r] / scale).sqrt()
    B = U[:, :r] * sq[None, :]
    A = sq[:, None] * Vh[:r]
    err_num += float(S[r:].pow(2).sum())
    err_den += float(S.pow(2).sum())
    out["adapters"][n] = {"g": g.cpu(), "c": c.cpu(), "A": A.cpu(), "B": B.cpu()}
for k in sts[0]["free"]:
    out["free"][k] = torch.stack([st["free"][k].float() for st in sts]).mean(0).to(sts[0]["free"][k].dtype)
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
torch.save(out, a.out)
print(f"[soup] {len(sts)} members, {len(names)} linears, rank {r}: energy of the residual beyond rank {r} "
      f"{err_num / max(err_den, 1e-30):.4f} -> {a.out}", flush=True)
