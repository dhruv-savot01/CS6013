"""Adapter soup: average several recovery runs on the same quantized base and refit to one rank-r adapter.

Each member i gives every adapted linear the effective weight W_i = diag(g_i) Q diag(c_i) + s_i B_i A_i. The soup
is the uniform mean W_avg = mean_i W_i (model soups, Wortsman et al., arXiv:2203.05482). To store it in the same
format, the gains are averaged and the remainder R = W_avg - diag(g) Q diag(c) is truncated by SVD to rank r, so
the size equals one rank-r member. Free params (norms, dt_bias, A_log) are averaged.
"""

from __future__ import annotations

from pathlib import Path

import torch
from safetensors import safe_open


def soup(student_dir: str, states: list[dict], rank: int) -> dict:
    """``student_dir``: restored quantized base (no adapter); ``states``: recover.recover outputs."""
    dev = "cuda"
    handles = [safe_open(str(f), "pt", device="cpu") for f in sorted(Path(student_dir).glob("*.safetensors"))]

    def base_weight(name):
        for h in handles:
            if name in h.keys():
                return h.get_tensor(name)
        raise KeyError(name)

    names = sorted(states[0]["adapters"])
    alpha = 2.0 * rank
    scale = alpha / rank
    out = {"rank": rank, "alpha": alpha, "step": 0, "adapters": {}, "free": {}}
    lost = total = 0.0
    for n in names:
        Q = base_weight(n).to(dev, torch.float32)
        W = torch.zeros_like(Q)
        gs, cs = [], []
        for st in states:
            f = st["adapters"][n]
            g, c = f["g"].to(dev).float(), f["c"].to(dev).float()
            si = st["alpha"] / max(st["rank"], 1)
            W += (g[:, None] * Q * c[None, :] + si * (f["B"].to(dev).float() @ f["A"].to(dev).float())) / len(states)
            gs.append(g)
            cs.append(c)
        g, c = torch.stack(gs).mean(0), torch.stack(cs).mean(0)
        U, S, Vh = torch.linalg.svd(W - g[:, None] * Q * c[None, :], full_matrices=False)
        sq = (S[:rank] / scale).sqrt()
        out["adapters"][n] = {"g": g.cpu(), "c": c.cpu(), "A": (sq[:, None] * Vh[:rank]).cpu(),
                              "B": (U[:, :rank] * sq[None, :]).cpu()}
        lost += float(S[rank:].pow(2).sum())
        total += float(S.pow(2).sum())
    for k in states[0]["free"]:
        out["free"][k] = torch.stack([st["free"][k].float() for st in states]).mean(0).to(states[0]["free"][k].dtype)
    print(f"[soup] {len(states)} members, {len(names)} linears, rank {rank}: residual energy beyond rank "
          f"{lost / max(total, 1e-30):.4f}", flush=True)
    torch.cuda.empty_cache()
    return out
