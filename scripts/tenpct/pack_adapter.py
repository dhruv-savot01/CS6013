#!/usr/bin/env python3
"""Fold a recover.py state into a 10%-tier compressed checkpoint.

Adds state_dict[name + '.__ad_<k>'] for k in {g, c (fp16), A_q, B_q (int8), A_s, B_s (fp16
per-row scales), scale} per quantized linear and overwrites the raw-stored free
params (norms, dt_bias, A_log) at their stored dtype. decompress.py restores
W' = diag(g) W diag(c) + scale * deq(B) @ deq(A).

    python scripts/tenpct/pack_adapter.py --src <compressed_dir> --state <run>/state.pt --out <new_dir>
"""
import argparse
import shutil
from pathlib import Path

import torch

TEXT_PARAMS = 4_205_751_296


def q8(x):
    s = x.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / 127.0
    return torch.round(x / s).clamp(-127, 127).to(torch.int8), s.squeeze(1).to(torch.float16)


ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--state", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
src, out = Path(a.src), Path(a.out)
out.mkdir(parents=True, exist_ok=True)
payload = torch.load(src / "compressed.pt", map_location="cpu", weights_only=False)
st = torch.load(a.state, map_location="cpu")
scale = st["alpha"] / max(st["rank"], 1)
adapt, bits = {}, 0
for name, f in st["adapters"].items():
    e = {}
    if "g" in f:
        e["g"], e["c"] = f["g"].to(torch.float16), f["c"].to(torch.float16)
    if "A" in f:
        e["A_q"], e["A_s"] = q8(f["A"].float())
        e["B_q"], e["B_s"] = q8(f["B"].float())
        e["scale"] = torch.tensor(scale, dtype=torch.float32)
    bits += sum(v.numel() * v.element_size() * 8 for v in e.values())
    adapt[name] = e
sd = payload["state_dict"]
nfree = 0
for name, t in st["free"].items():
    if name not in sd:
        raise KeyError(name)
    sd[name] = t.to(sd[name].dtype).contiguous()
    nfree += 1
# adapter tensors live in state_dict so scripts/nl_size.py counts them
for name, e in adapt.items():
    for k, v in e.items():
        sd[f"{name}.__ad_{k}"] = v
payload["adapt"] = sorted(adapt)
payload["adapt_info"] = {"rank": st["rank"], "alpha": st["alpha"], "step": st["step"]}
torch.save(payload, out / "compressed.pt")
for f in src.iterdir():
    if f.name not in ("compressed.pt", "size.txt") and f.is_file():
        shutil.copy(f, out / f.name)
print(f"[pack] {len(adapt)} adapters ({bits / 8 / 1e6:.1f} MB = {bits / TEXT_PARAMS:.4f} b/w), "
      f"{nfree} free params updated, step {st['step']} -> {out}")
