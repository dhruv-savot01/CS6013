#!/usr/bin/env python3
"""Pack a trained 20% adapter state (distill_lora.py state.pt) into the quantized e20_r3 checkpoint with a
submission folder's own adapter.py, restore it with that folder's decompressor, and compare with the
evaluated merged model (merge_distill_lora.py) tensor by tensor.

    python scripts/pack20.py --sub 24B4238/_next/Compression_20/Submission01 --state <state.pt> \
        --out ~/cs6013_work/pkg/c20_x --ref ~/cs6013_work/nl/cur20_full_s2_hf
"""
import argparse, shutil, subprocess, sys
from pathlib import Path
import torch
from safetensors.torch import load_file

ap = argparse.ArgumentParser()
ap.add_argument("--sub", required=True); ap.add_argument("--state", required=True)
ap.add_argument("--src", default=str(Path.home() / "cs6013_work/nl/e20_r3"))
ap.add_argument("--out", required=True); ap.add_argument("--ref", default="")
a = ap.parse_args()
sub = Path(a.sub).resolve(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
for f in Path(a.src).iterdir():
    if f.name not in ("compressed.pt", "size.txt"):
        shutil.copy(f, out / f.name)
sys.path.insert(0, str(sub))
from compression.adapter import pack_adapter
payload = torch.load(Path(a.src) / "compressed.pt", map_location="cpu", weights_only=False)
assert "lora" not in payload
st = torch.load(a.state, map_location="cpu", weights_only=False)
nb = pack_adapter(payload, {"rank": st["rank"], "alpha": st["alpha"], "lora": st["lora"]})
torch.save(payload, out / "compressed.pt")
print(f"packed rank {st['rank']} alpha {st['alpha']} step {st['step']}: {nb/1e6:.1f} MB", flush=True)
py = sys.executable
subprocess.run([py, str(Path(__file__).parent / "nl_size.py"), str(out / "compressed.pt")], check=True)
hf = Path(str(out) + "_hf")
subprocess.run([py, "decompress.py", "--model_name", "Qwen-3.5-4B", "--checkpoint_path", str(out),
                "--output_path", str(hf)], check=True, cwd=sub)
if a.ref:
    def sd(d):
        t = {}
        for f in sorted(Path(d).glob("*.safetensors")):
            t.update(load_file(f))
        return t
    x, y = sd(hf), sd(a.ref)
    worst, nd = 0.0, 0
    for k in y:
        if k not in x:
            print("missing", k); continue
        d = (x[k].float() - y[k].float()).abs().max().item()
        nd += d > 0
        worst = max(worst, d / (y[k].float().abs().max().item() + 1e-12))
    print(f"compared {len(y)} tensors vs {a.ref}: {nd} differ, worst relative max-abs diff {worst:.2e}", flush=True)
