#!/usr/bin/env python3
"""Experimental 40% build: the frozen nlE2 recipe plus per-row step multipliers.

Everything else matches near_lossless_submission: thinking-trace calibration, layer-by-layer GPTQ
with write-back, RTN embedding, fp16 steps. Not a submission format: it writes a dense
restored HF directory and reports the coded size from order-0 entropy per row class, one histogram
per class. The range coder measured within 0.001 b/w of that entropy on the frozen build.

Reads near_lossless_submission without modifying it.
"""
import argparse
import gc
import json
import os
import shutil
import sys
from pathlib import Path

import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoModelForImageTextToText

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "near_lossless_submission"))
from compression.calibration import load_calibration  # noqa: E402
from compression.quantize import GPTQ_BLOCKSIZE, NSAMPLES, PERCDAMP, QMAX_ATTN, QMAX_EMB, QMAX_MLP, SEQLEN, _block_linears  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--alloc", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--checkpoint", default=None)
args = ap.parse_args()

assert QMAX_ATTN == 127 and QMAX_MLP == 63 and QMAX_EMB == 63, "expected the frozen 40% qmax settings"
alloc = torch.load(args.alloc)["log2m"]
ckpt = args.checkpoint or sorted(Path("~/.cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots").expanduser().glob("*"))[0]
ckpt = Path(ckpt)
dev = "cuda"
BF16_TEXT = 8_411_502_592
PFX = "model.language_model."


def entropy_bits(q, cls):
    """Total order-0 bits, one histogram per row class, plus histogram storage."""
    total, hist_bytes = 0.0, 0
    for c in cls.unique():
        codes = q[cls == c].flatten().to(torch.int64)
        n = torch.bincount(codes - codes.min())
        n = n[n > 0]
        p = n.double() / n.sum()
        total += float(-(n.double() * p.log2()).sum())
        hist_bytes += 4 * n.numel() + 4
    return total, hist_bytes


def gptq_rows(w, h, log2m, qmax):
    """near_lossless _gptq_quantize with one step per row, scaled by 2**log2m."""
    out_dim, in_dim = w.shape
    w = w.clone()
    dead = torch.diag(h) == 0
    h[dead, dead] = 1.0
    w[:, dead] = 0.0
    base_damp = PERCDAMP * torch.mean(torch.diag(h)).clamp(min=1e-8)
    diag = torch.arange(in_dim, device=h.device)
    hinv = None
    for mult in (1.0, 10.0, 100.0, 1000.0):
        trial = h.clone()
        trial[diag, diag] += base_damp * mult
        try:
            c = torch.linalg.cholesky(trial)
            hinv = torch.linalg.cholesky(torch.cholesky_inverse(c), upper=True)
            break
        except Exception:  # noqa: BLE001
            continue
    if hinv is None:
        raise RuntimeError("Hessian failed to factorize")
    m = 2.0 ** log2m.to(w.device)
    s = w.abs().amax(1).clamp(min=1e-8) / qmax * m
    qlim = (qmax / m).round()                     # same row amax coverage as the frozen grid
    q_out = torch.zeros(out_dim, in_dim, dtype=torch.int16, device=w.device)
    for i1 in range(0, in_dim, GPTQ_BLOCKSIZE):
        i2 = min(i1 + GPTQ_BLOCKSIZE, in_dim)
        w1 = w[:, i1:i2].clone()
        err1 = torch.zeros_like(w1)
        hinv1 = hinv[i1:i2, i1:i2]
        for j in range(i2 - i1):
            d = hinv1[j, j]
            wj = w1[:, j]
            qj = torch.max(torch.min(torch.round(wj / s), qlim), -qlim)
            q_out[:, i1 + j] = qj.to(torch.int16)
            err = (wj - qj * s) / d
            w1[:, j:] -= err.unsqueeze(1) * hinv1[j, j:].unsqueeze(0)
            err1[:, j] = err
        if i2 < in_dim:
            w[:, i2:] -= err1 @ hinv[i1:i2, i2:]
    s16 = s.to(torch.float16).to(torch.float32)   # stored as fp16, exactly like the frozen build
    return q_out.cpu(), s16.cpu(), (q_out.float() * s16.unsqueeze(1)).cpu()


model = AutoModelForImageTextToText.from_pretrained(str(ckpt), dtype=torch.bfloat16, device_map="cpu")
model.eval()
model.config.use_cache = False
os.environ.setdefault("CS6013_CALIB_FILE", os.path.expanduser("~/cs6013_work/calib/thinking_traces.pt"))
calib = load_calibration(str(ckpt), NSAMPLES, SEQLEN)
lm = model.model.language_model
layers = lm.layers
lm.embed_tokens = lm.embed_tokens.to(dev)
if hasattr(lm, "rotary_emb"):
    lm.rotary_emb = lm.rotary_emb.to(dev)
hidden = torch.zeros(NSAMPLES, SEQLEN, model.config.text_config.hidden_size, dtype=torch.bfloat16)
cached = {}


class _Done(Exception):
    pass


class _Catcher(nn.Module):
    def __init__(self, mod):
        super().__init__()
        self.mod = mod
        self.i = 0

    def forward(self, hs, **kw):
        hidden[self.i] = hs.squeeze(0).cpu()
        self.i += 1
        cached.update({k: v for k, v in kw.items() if k not in ("past_key_value", "past_key_values", "use_cache")})
        raise _Done


layers[0] = _Catcher(layers[0])
for i in range(NSAMPLES):
    try:
        model(input_ids=calib[i:i + 1].to(dev))
    except _Done:
        pass
layers[0] = layers[0].mod
lm.embed_tokens = lm.embed_tokens.cpu()
torch.cuda.empty_cache()

new, code_bits, hist_bytes, scale_bytes, params = {}, 0.0, 0, 0, 0
for li in range(len(layers)):
    block = layers[li].to(dev)
    linears = _block_linears(block)
    H = {n: torch.zeros(m.in_features, m.in_features, dtype=torch.float32, device=dev) for n, m in linears.items()}
    cnt = {n: 0 for n in linears}

    def make_hook(name):
        def hook(_m, inp, _o):
            x = inp[0].detach().reshape(-1, inp[0].shape[-1]).to(torch.float32)
            H[name] += 2.0 * (x.t() @ x)
            cnt[name] += x.shape[0]
        return hook

    handles = [m.register_forward_hook(make_hook(n)) for n, m in linears.items()]
    with torch.no_grad():
        for i in range(NSAMPLES):
            block(hidden[i:i + 1].to(dev), **cached)
    for h_ in handles:
        h_.remove()
    for lname, mod in linears.items():
        key = f"{li}.{lname}"
        qmax = QMAX_MLP if ".mlp." in f".{lname}" else QMAX_ATTN
        w = mod.weight.detach().to(torch.float32)
        q, s16, deq = gptq_rows(w, H[lname] / max(cnt[lname], 1), alloc[key], qmax)
        b, hb = entropy_bits(q, alloc[key])
        code_bits += b
        hist_bytes += hb
        scale_bytes += 2 * w.shape[0]
        params += w.numel()
        mod.weight.data = deq.to(dev).to(torch.bfloat16)
        new[f"{PFX}layers.{key}.weight"] = mod.weight.data.cpu().clone()
        del H[lname]
    with torch.no_grad():
        for i in range(NSAMPLES):
            o = block(hidden[i:i + 1].to(dev), **cached)
            hidden[i] = (o[0] if isinstance(o, tuple) else o).squeeze(0).cpu()
    layers[li] = block.cpu()
    del block, H
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[build] block {li + 1}/{len(layers)}  so far {code_bits / max(params, 1):.3f} b/w", flush=True)

# embedding: RTN with the per-row multiplier
EMB = f"{PFX}embed_tokens.weight"
e = lm.embed_tokens.weight.detach().to(torch.float32)
m = 2.0 ** alloc["embed_tokens"]
s = e.abs().amax(1).clamp(min=1e-8) / QMAX_EMB * m
lim = (QMAX_EMB / m).round()
q = torch.max(torch.min(torch.round(e / s.unsqueeze(1)), lim.unsqueeze(1)), -lim.unsqueeze(1))
s16 = s.to(torch.float16).to(torch.float32)
new[EMB] = (q * s16.unsqueeze(1)).to(torch.bfloat16)
b, hb = entropy_bits(q.to(torch.int16), alloc["embed_tokens"])
code_bits += b
hist_bytes += hb
scale_bytes += 2 * e.shape[0]
params += e.numel()

# sizes and dense restore: untouched tensors stay bit-identical to the base checkpoint
index = json.load(open(ckpt / "model.safetensors.index.json"))["weight_map"]
shards = sorted(set(index.values()))
other_bytes = 0
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
for p in ckpt.iterdir():
    if p.name not in shards and not (out / p.name).exists():
        os.symlink(os.path.realpath(p), out / p.name)
for shard in shards:
    tensors = {}
    with safe_open(ckpt / shard, "pt") as f:
        meta = f.metadata()
        for k in f.keys():
            t = f.get_tensor(k)
            if k in new:
                assert t.shape == new[k].shape and t.dtype == new[k].dtype, k
                tensors[k] = new[k]
            else:
                tensors[k] = t
                if "visual" not in k and "mtp" not in k:
                    other_bytes += t.numel() * t.element_size()
    save_file(tensors, out / (shard + ".tmp"), metadata=meta)
    os.replace(out / (shard + ".tmp"), out / shard)
total = code_bits / 8 + hist_bytes + scale_bytes + other_bytes
r = dict(alloc=args.alloc, params=params, code_bpw=round(code_bits / params, 4), code_bytes=round(code_bits / 8),
         hist_bytes=hist_bytes, scale_bytes=scale_bytes, other_bytes=other_bytes, total_bytes=round(total),
         pct_of_bf16=round(100 * total / BF16_TEXT, 3), replaced=len(new))
json.dump(r, open(out / "build_report.json", "w"), indent=1)
print("BUILD_RESULT", json.dumps(r), flush=True)
