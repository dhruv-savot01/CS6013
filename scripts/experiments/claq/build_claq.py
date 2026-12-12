#!/usr/bin/env python3
"""Whole-model CLAQ build, directly comparable with the 20% tier's quantized base (e20_r3, no adapter).

Same calibration tokens (128 x 2048 thinking traces), same layer-by-layer order and write-back, same
tensor sets. Every decoder linear gets the same number of bytes it has in e20_r3, including codebooks,
outlier values and outlier positions. Only the quantizer changes:
  --mode claq   CLAQ on tensors below 8 b/w (per-column K-means, 2-level precision by Outlier Order at
                S=13, outlier reservation, GPTQ). No RHT, as in the paper.
  --mode ecsq   control: the frozen ECSQ + RHT + GPTQ path, which should reproduce e20_r3.
Unchanged in both: linear_attn.in_proj_a/b (frozen int8 path), the embedding (taken from e20_r3) and all
other tensors. Writes a dense HF directory; this is an experiment, not a submission format.
Reads the frozen Week08 20% code and writes nothing there.

CLAQ settings: the paper's 3.23-bit fusion setting keeps 0.13 b/w of outliers with Setting 2. Its adaptive
precision fraction is then set per tensor to fill the byte budget, using B={b, b+1} (the paper's B={3,4}).
"""
import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.dont_write_bytecode = True

import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402
from safetensors.torch import save_file  # noqa: E402
from transformers import AutoModelForImageTextToText  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "24B4238/Week08/Compression_20/Submission01"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from compression import quantize as FQ, rangecode  # noqa: E402
from compression.calibration import load_calibration  # noqa: E402
import claq_bench as B  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=("claq", "ecsq"), required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--ref", default=os.path.expanduser("~/cs6013_work/nl/e20_r3"))
ap.add_argument("--or-bits", type=float, default=0.13)
args = ap.parse_args()
assert "CS6013_CALIB_FILE" not in os.environ, "use the calibration tokens bundled with the 20% tier"
dev = "cuda"
T0 = time.time()
BF16_TEXT = 8_411_502_592
PFX = "model.language_model."
EMB = PFX + "embed_tokens.weight"
ckpt = sorted(Path("~/.cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots").expanduser().glob("*"))[0]

ref = torch.load(f"{args.ref}/compressed.pt", map_location="cpu", weights_only=False)
sd_ref = ref["state_dict"]
print("ref rates", ref.get("rates"), flush=True)
print("frozen rates", FQ.RATES, flush=True)
ref_total = sum(v.numel() * v.element_size() for k, v in sd_ref.items() if "visual" not in k)


def ref_bytes(full):
    return sum(sd_ref[full + s].numel() * sd_ref[full + s].element_size() for s in (FQ.PACKED_SUFFIX, FQ.HIST_SUFFIX, FQ.SCALE_SUFFIX))


def rate_of(bits, rside, R, C):
    """claq_run's fixed-length accounting, in bits per weight."""
    nres = 2 * rside
    total = float(((R - nres) * bits).sum()) + float((2.0 ** bits.double()).sum()) * 16 + float(nres.sum()) * 16
    vals, counts = nres.unique(return_counts=True)
    total += sum(c * R * B.h2(v / R) for v, c in zip(vals.tolist(), counts.tolist()))
    total += C * B.h2(float((bits == bits.max()).float().mean()))
    return total / (R * C)


def solve_plan(order, R, C, budget):
    for low in range(1, 9):
        at = lambda f: B.plan(order, R, C, low, low + 1, f, args.or_bits)  # noqa: E731
        if rate_of(*at(0.0), R, C) <= budget <= rate_of(*at(1.0), R, C):
            lo, hi = 0.0, 1.0
            for _ in range(24):
                mid = (lo + hi) / 2
                if rate_of(*at(mid), R, C) <= budget:
                    lo = mid
                else:
                    hi = mid
            return (*at(lo), low, lo)
    raise RuntimeError(f"no plan for budget {budget}")


def factor(h):
    dead = torch.diag(h) == 0
    h[dead, dead] = 1.0
    base = FQ.PERCDAMP * torch.mean(torch.diag(h)).clamp(min=1e-8)
    idx = torch.arange(h.shape[0], device=h.device)
    for mult in (1.0, 10.0, 100.0, 1000.0):
        t = h.clone()
        t[idx, idx] += base * mult
        try:
            return torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(t)), upper=True), dead
        except Exception:  # noqa: BLE001
            continue
    raise RuntimeError("Hessian failed to factorize")


def frozen_path(w, h, full, rate):
    wr, hr = FQ._rotate(w, full, inverse=False), FQ._rotate_hessian(h, full)
    row_step = None if rate >= 8.0 else FQ._solve_row_step(wr, rate)
    packed, scale = FQ._gptq_quantize(wr, hr, FQ.GROUP_SIZE, 127, row_step=row_step)
    q, hist = rangecode.encode(packed)
    nbytes = q.numel() * q.element_size() + hist.numel() * hist.element_size() + scale.numel() * scale.element_size()
    deq = FQ._dequantize_codes(packed, scale, tuple(w.shape), FQ.GROUP_SIZE, 127).to(dev)
    return FQ._rotate(deq, full, inverse=True), nbytes


model = AutoModelForImageTextToText.from_pretrained(str(ckpt), dtype=torch.bfloat16, device_map="cpu")
model.eval()
model.config.use_cache = False
calib = load_calibration(str(ckpt), FQ.NSAMPLES, FQ.SEQLEN)
lm = model.model.language_model
layers = lm.layers
lm.embed_tokens = lm.embed_tokens.to(dev)
if hasattr(lm, "rotary_emb"):
    lm.rotary_emb = lm.rotary_emb.to(dev)
hidden = torch.zeros(FQ.NSAMPLES, FQ.SEQLEN, model.config.text_config.hidden_size, dtype=torch.bfloat16)
cached = {}


class _Done(Exception):
    pass


class _Catcher(torch.nn.Module):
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
with torch.no_grad():
    for i in range(FQ.NSAMPLES):
        try:
            model(input_ids=calib[i:i + 1].to(dev))
        except _Done:
            pass
layers[0] = layers[0].mod
lm.embed_tokens = lm.embed_tokens.cpu()
torch.cuda.empty_cache()

new, old_bytes, new_bytes, ec_bytes, rows = {}, 0, 0.0, 0.0, []
for li in range(len(layers)):
    block = layers[li].to(dev)
    linears = FQ._block_linears(block)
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
        for i in range(FQ.NSAMPLES):
            block(hidden[i:i + 1].to(dev), **cached)
    for h_ in handles:
        h_.remove()

    for lname, mod in linears.items():
        full = f"{PFX}layers.{li}.{lname}.weight"
        w = mod.weight.detach().to(torch.float32).clone()
        h = H[lname] / max(cnt[lname], 1)
        rate = FQ._rate_for(full)
        R, C = w.shape
        have = ref_bytes(full)
        rec = dict(tensor=full, rate=rate, ref_bpw=8 * have / (R * C))
        with torch.no_grad():
            if args.mode == "ecsq" or rate >= 8.0:
                deq, nb = frozen_path(w, h, full, rate)
                nb_ec = nb
            else:
                U, dead = factor(h)
                w[:, dead] = 0.0
                ns = SimpleNamespace(W=w, U=U)
                bits, rside, low, frac = solve_plan(B.col_order("o13", ns, w), R, C, 8 * have / (R * C))
                deq, bpw, info = B.claq_run(ns, bits, rside)
                assert abs(bpw - rate_of(bits, rside, R, C)) < 1e-6
                nb, nb_ec = bpw * R * C / 8, info["bpw_ec"] * R * C / 8
                rec.update(low=low, high_frac=frac, bpw=bpw, bpw_ec=info["bpw_ec"], res_frac=info["res_frac"], label=info["label"])
        old_bytes += have
        new_bytes += nb
        ec_bytes += nb_ec
        rec["bytes"] = nb
        rows.append(rec)
        mod.weight.data = deq.to(dev).to(torch.bfloat16)
        new[full] = mod.weight.data.cpu().clone()
        del H[lname], h
    with torch.no_grad():
        for i in range(FQ.NSAMPLES):
            o = block(hidden[i:i + 1].to(dev), **cached)
            hidden[i] = (o[0] if isinstance(o, tuple) else o).squeeze(0).cpu()
    layers[li] = block.cpu()
    del block, H
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[build] block {li + 1}/{len(layers)} bytes {new_bytes / 1e6:.1f} MB vs ref {old_bytes / 1e6:.1f} MB, "
          f"{(time.time() - T0) / 60:.1f} min", flush=True)

with safe_open(os.path.expanduser(f"{args.ref}_hf/model.safetensors"), "pt") as f:
    new[EMB] = f.get_tensor(EMB)

index = json.load(open(ckpt / "model.safetensors.index.json"))["weight_map"]
shards = sorted(set(index.values()))
assert all(k in index for k in new), "unexpected key"
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
for p in ckpt.iterdir():
    if p.name not in shards and not (out / p.name).exists():
        os.symlink(os.path.realpath(p), out / p.name)
n_replaced = 0
for shard in shards:
    tensors = {}
    with safe_open(ckpt / shard, "pt") as f:
        meta = f.metadata()
        for k in f.keys():
            t = f.get_tensor(k)
            if k in new:
                assert t.shape == new[k].shape and t.dtype == new[k].dtype, k
                tensors[k] = new[k]
                n_replaced += 1
            else:
                tensors[k] = t
    save_file(tensors, out / (shard + ".tmp"), metadata=meta)
    os.replace(out / (shard + ".tmp"), out / shard)
assert n_replaced == len(new)
total = ref_total - old_bytes + new_bytes
total_ec = ref_total - old_bytes + ec_bytes
r = dict(mode=args.mode, ref_total=ref_total, old_bytes=old_bytes, new_bytes=round(new_bytes), total_bytes=round(total),
         pct_of_bf16=round(100 * total / BF16_TEXT, 3), total_bytes_if_entropy_coded=round(total_ec),
         pct_if_entropy_coded=round(100 * total_ec / BF16_TEXT, 3), replaced=n_replaced,
         minutes=round((time.time() - T0) / 60, 1), mean_high_frac=None)
fr = [x["high_frac"] for x in rows if "high_frac" in x]
if fr:
    r["mean_high_frac"] = round(sum(fr) / len(fr), 4)
json.dump(dict(summary=r, tensors=rows), open(out / "build_report.json", "w"), indent=1)
print("BUILD_RESULT", json.dumps(r), flush=True)
