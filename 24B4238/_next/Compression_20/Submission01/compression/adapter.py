"""Store the distilled LoRA inside compressed.pt as int8 factors.

Each factor is quantized to int8 with one fp16 scale per row (symmetric
absmax). For rank 8 on all 248 decoder linears this is 18.5 MB, or 0.035
bits/weight over the text tower. Decompression restores
W = Q + (alpha / rank) * deq(B) @ deq(A).
"""

from __future__ import annotations

import torch

A_Q, A_S, B_Q, B_S = ".__lora_A_q", ".__lora_A_s", ".__lora_B_q", ".__lora_B_s"


def _q8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    s = x.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / 127.0
    return torch.round(x / s).clamp(-127, 127).to(torch.int8), s.to(torch.float16)


def pack_adapter(payload: dict, adapter: dict) -> int:
    """Add the int8 adapter to a compressed payload in place; return its size in bytes."""
    sd = payload["state_dict"]
    nbytes = 0
    for name, f in adapter["lora"].items():
        qa, sa = _q8(f["A"].float())
        qb, sb = _q8(f["B"].float())
        sd[name + A_Q], sd[name + A_S], sd[name + B_Q], sd[name + B_S] = qa, sa, qb, sb
        nbytes += qa.numel() + qb.numel() + 2 * (sa.numel() + sb.numel())
    payload["lora"] = {"rank": adapter["rank"], "alpha": adapter["alpha"], "names": sorted(adapter["lora"])}
    return nbytes
