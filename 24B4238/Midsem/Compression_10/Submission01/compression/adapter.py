"""Fold a recovery state into compressed.pt.

Adds state_dict[name + '.__ad_<k>'] for each quantized linear, with k in:
  * g, c: fp16 gains;
  * A_q, B_q: int8 factors;
  * A_s, B_s: fp16 per-row scales;
  * scale.
It also overwrites the raw-stored free params (norms, dt_bias, A_log) at their stored
dtype. Decompression restores W' = diag(g) W diag(c) + scale * deq(B) @ deq(A).
"""

from __future__ import annotations

import torch


def _q8(x):
    s = x.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / 127.0
    return torch.round(x / s).clamp(-127, 127).to(torch.int8), s.squeeze(1).to(torch.float16)


def pack_adapter(payload: dict, state: dict) -> int:
    """Add the recovery adapter to a compressed payload in place; return its size in bytes."""
    scale = state["alpha"] / max(state["rank"], 1)
    sd = payload["state_dict"]
    nbytes = 0
    adapt = {}
    for name, f in state["adapters"].items():
        e = {"g": f["g"].to(torch.float16), "c": f["c"].to(torch.float16)}
        e["A_q"], e["A_s"] = _q8(f["A"].float())
        e["B_q"], e["B_s"] = _q8(f["B"].float())
        e["scale"] = torch.tensor(scale, dtype=torch.float32)
        nbytes += sum(v.numel() * v.element_size() for v in e.values())
        adapt[name] = e
    for name, t in state["free"].items():
        if name not in sd:
            raise KeyError(name)
        sd[name] = t.to(sd[name].dtype).contiguous()
    for name, e in adapt.items():
        for k, v in e.items():
            sd[f"{name}.__ad_{k}"] = v
    payload["adapt"] = sorted(adapt)
    payload["adapt_info"] = {"rank": state["rank"], "alpha": state["alpha"], "step": state["step"]}
    return nbytes
