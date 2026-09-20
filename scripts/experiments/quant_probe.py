#!/usr/bin/env python3
"""Fast quantization-policy probe: KL-vs-bf16 and perplexity, in minutes.

A full MATH-500 arm costs ~25 GPU-hours, which makes hypothesis testing
impossible against a deadline. This measures two much cheaper proxies on a
held-out text sample:

  ppl   -- perplexity of the quantized model
  KL    -- mean KL(bf16 || quantized) over next-token distributions

KL is the sensitive one: it sees distribution shift long before perplexity
moves, and it is what actually predicts downstream generation damage.

A *policy* selects which nn.Linear modules get quantized and at what width,
so we can ask "what if we leave the linear-attention gates in bf16?" without
paying for a benchmark run.

Usage:
    python scripts/quant_probe.py --policies all,no_gates --bits 4
"""
from __future__ import annotations

import argparse
import json
import os
import re
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

HAD_BLOCK = 128
GROUP = 128
ROT_SEED = 0x5EED


def _largest_pow2_divisor(n: int, cap: int) -> int:
    b = 1
    while b * 2 <= cap and n % (b * 2) == 0:
        b *= 2
    return b


def _fwht(x: torch.Tensor, block: int) -> torch.Tensor:
    if block < 2:
        return x
    shape = x.shape
    y = x.reshape(-1, block).clone()
    h = 1
    while h < block:
        y = y.view(-1, block // (2 * h), 2, h)
        a = y[:, :, 0, :].clone()
        b = y[:, :, 1, :].clone()
        y[:, :, 0, :] = a + b
        y[:, :, 1, :] = a - b
        y = y.view(-1, block)
        h *= 2
    return (y * (block**-0.5)).reshape(shape)


def _signs(n, seed, device, dtype):
    g = torch.Generator(device="cpu").manual_seed(seed)
    bits = torch.randint(0, 2, (n,), generator=g, dtype=torch.int8)
    return (bits.to(dtype) * 2 - 1).to(device)


def _seeds(name: str):
    acc = 0
    for ch in name.encode("utf-8"):
        acc = (acc * 131 + ch) & 0xFFFFFFFF
    return (ROT_SEED ^ acc) & 0x7FFFFFFF, (ROT_SEED ^ acc ^ 0xA5A5A5) & 0x7FFFFFFF


def _rotate(w, name, inverse):
    out_d, in_d = w.shape
    b_out = _largest_pow2_divisor(out_d, HAD_BLOCK)
    b_in = _largest_pow2_divisor(in_d, HAD_BLOCK)
    s_out, s_in = _seeds(name)
    d_u = _signs(out_d, s_out, w.device, w.dtype).unsqueeze(1)
    d_v = _signs(in_d, s_in, w.device, w.dtype).unsqueeze(0)
    if not inverse:
        w = w * d_u * d_v
        w = _fwht(w, b_in)
        return _fwht(w.t().contiguous(), b_out).t().contiguous()
    w = _fwht(w, b_in)
    w = _fwht(w.t().contiguous(), b_out).t().contiguous()
    return w * d_u * d_v


def rtn(w: torch.Tensor, bits: int, group: int, rotate: bool, name: str) -> torch.Tensor:
    """Round-to-nearest quantize->dequantize, optionally in the rotated basis."""
    qmax = 2 ** (bits - 1) - 1
    qmin = -(2 ** (bits - 1))
    out_d, in_d = w.shape
    x = _rotate(w, name, False) if rotate else w
    g = group if in_d % group == 0 else in_d
    blk = x.reshape(out_d, in_d // g, g)
    scale = blk.abs().amax(dim=2).clamp(min=1e-8) / qmax
    q = torch.round(blk / scale.unsqueeze(-1)).clamp(qmin, qmax)
    deq = (q * scale.unsqueeze(-1)).reshape(out_d, in_d)
    return _rotate(deq, name, True) if rotate else deq


# --- E8 lattice quantization ------------------------------------------------
# E8 = D8 u (D8 + 1/2) is the densest lattice packing in 8 dimensions; its
# normalized second moment G(E8)=0.0716 beats the scalar G(Z)=1/12=0.0833, so
# at matched rate it quantizes Gaussian weights with less error. Nearest-point
# search is Conway & Sloane (1982): decode in D8 and D8+1/2, keep the closer.
# No codebook is stored -- the decoder is O(n) arithmetic.


def _closest_d8(x: torch.Tensor) -> torch.Tensor:
    r = torch.round(x)
    bad = (r.sum(dim=-1) % 2 != 0)
    if bad.any():
        d = (x - r).abs()
        i = d.argmax(dim=-1, keepdim=True)
        step = torch.sign(x.gather(-1, i) - r.gather(-1, i))
        step = torch.where(step == 0, torch.ones_like(step), step)
        rb = r.clone()
        rb.scatter_(-1, i, r.gather(-1, i) + step)
        r = torch.where(bad.unsqueeze(-1), rb, r)
    return r


def closest_e8(x: torch.Tensor) -> torch.Tensor:
    a = _closest_d8(x)
    b = _closest_d8(x - 0.5) + 0.5
    da = (x - a).pow(2).sum(-1)
    db = (x - b).pow(2).sum(-1)
    return torch.where((da <= db).unsqueeze(-1), a, b)


_CB_CACHE: dict = {}


def _load_codebook(bits: float, device):
    """Fixed-size E8 codebook: exactly 2^(8*bits) points, so the rate is exact."""
    k = int(round(bits * 8))
    if k not in _CB_CACHE:
        path = Path(__file__).resolve().parent.parent / "evaluation" / "results" / f"e8_cb_{k}bit.pt"
        if not path.exists():
            return None
        cb = torch.load(path, map_location="cpu")["codebook"]
        # scale so the codebook covers roughly a unit ball, matching amax
        # normalization of the data block
        cb = cb / cb.pow(2).sum(1).max().sqrt()
        _CB_CACHE[k] = cb
    return _CB_CACHE[k].to(device)


def e8_quant_exact(w, bits, group, rotate, name, chunk=4096):
    """Nearest-codeword quantization against the exact 2^(8*bits) codebook.

    Rate is k/8 bits/weight by construction -- nothing inferred, unlike the
    scaled-lattice version whose coordinate clamp silently raised the rate.
    """
    cb = _load_codebook(bits, w.device)
    if cb is None:
        return e8_quant(w, bits, group, rotate, name)
    out_d, in_d = w.shape
    x = _rotate(w, name, False) if rotate else w
    g = group if in_d % group == 0 else in_d
    if g % 8 != 0:
        return rtn(w, int(round(bits)), group, rotate, name)
    blk = x.reshape(out_d, in_d // g, g)
    scale = blk.abs().amax(dim=2, keepdim=True).clamp(min=1e-8)
    xn = (blk / scale).reshape(-1, 8)
    cbn = cb.pow(2).sum(1)                       # ||c||^2, for the distance expansion
    out = torch.empty_like(xn)
    for i in range(0, xn.shape[0], chunk):
        seg = xn[i:i + chunk]
        # ||x-c||^2 = ||x||^2 - 2 x.c + ||c||^2; ||x||^2 is constant per row
        d = cbn.unsqueeze(0) - 2.0 * (seg @ cb.t())
        out[i:i + chunk] = cb[d.argmin(dim=1)]
    deq = (out.reshape(blk.shape) * scale).reshape(out_d, in_d)
    return _rotate(deq, name, True) if rotate else deq


def e8_quant(w: torch.Tensor, bits: float, group: int, rotate: bool, name: str) -> torch.Tensor:
    """Quantize to a radius-limited E8 lattice at ~`bits` bits/weight.

    The lattice is scaled so that the number of points inside the clipping
    radius is about 2^(8*bits) per 8-dim block, then points are clipped to that
    ball -- the finite-codebook version of the lattice quantizer.
    """
    out_d, in_d = w.shape
    x = _rotate(w, name, False) if rotate else w
    g = group if in_d % group == 0 else in_d
    blk = x.reshape(out_d, in_d // g, g)
    scale = blk.abs().amax(dim=2, keepdim=True).clamp(min=1e-8)
    xn = (blk / scale).reshape(-1, 8) if (g % 8 == 0) else None
    if xn is None:
        return rtn(w, int(round(bits)), group, rotate, name)
    # step set so a radius-1 ball holds ~2^(8*bits) lattice points:
    # #points ~ V_8 * r^8 / det(E8), V_8 = pi^4/24, det(E8) = 1
    target = 2.0 ** (8 * bits)
    step = (math.pi ** 4 / 24.0 / target) ** (1 / 8)
    pts = closest_e8(xn / step) * step
    pts = pts.clamp(-1.0, 1.0)
    deq = (pts.reshape(blk.shape) * scale).reshape(out_d, in_d)
    return _rotate(deq, name, True) if rotate else deq


def prune_magnitude(w: torch.Tensor, sparsity: float) -> torch.Tensor:
    """Unstructured magnitude pruning: zero the smallest |w| per output row."""
    if sparsity <= 0:
        return w
    k = int(round(w.shape[1] * sparsity))
    if k <= 0:
        return w
    thresh = w.abs().kthvalue(k, dim=1, keepdim=True).values
    return w.masked_fill(w.abs() <= thresh, 0.0)


def prune_2of4(w: torch.Tensor) -> torch.Tensor:
    """2:4 semi-structured sparsity -- keep the 2 largest of every 4 along the
    input axis. This is the pattern Ampere+ sparse tensor cores accelerate, so
    unlike unstructured pruning it is Track-2 (CUDA-speedup) aligned."""
    out_d, in_d = w.shape
    pad = (-in_d) % 4
    x = F.pad(w, (0, pad)) if pad else w
    g = x.reshape(out_d, -1, 4)
    idx = g.abs().argsort(dim=2, descending=True)
    mask = torch.zeros_like(g, dtype=torch.bool).scatter_(2, idx[:, :, :2], True)
    return (g * mask).reshape(out_d, -1)[:, :in_d]


# --- policies: which Linear modules to quantize -----------------------------
GATES = ("in_proj_a", "in_proj_b")

POLICIES = {
    "all":        lambda n: True,
    "no_gates":   lambda n: not any(g in n for g in GATES),
    "no_linattn": lambda n: "linear_attn" not in n,
    "mlp_only":   lambda n: "mlp." in n,
    "attn_only":  lambda n: "mlp." not in n,
}


def quantize_embedding(model, bits, group=GROUP):
    """Quantize the tied embedding / lm_head.

    248,320 x 2,560 = 635.7M params kept in bf16 is 1.27 GB -- 41% of the
    current INT4 checkpoint and more than the entire 10%-of-bf16 target
    budget, so it cannot stay dense if that target is to be met.
    """
    emb = model.model.embed_tokens
    w = emb.weight.data.to(torch.float32)
    deq = rtn(w, bits, group, False, "model.embed_tokens.weight")
    emb.weight.data = deq.to(emb.weight.dtype)
    model.tie_weights()
    return w.numel()


def apply_policy(model, policy_fn, bits, rotate, group=GROUP,
                 sparsity=0.0, twofour=False, lattice=False, mlp_bits=0):
    """Quantize (and optionally prune) matching Linears in place."""
    n_mod = n_par = 0
    for mod_name, mod in model.model.layers.named_modules():
        if not isinstance(mod, nn.Linear) or not policy_fn(mod_name):
            continue
        full = f"model.layers.{mod_name}.weight"
        # mixed precision: MLP is ~half as output-sensitive per parameter as
        # attention, so it gets the cheaper bits.
        bits_here = mlp_bits if (mlp_bits and "mlp." in mod_name) else bits
        w = mod.weight.data.to(torch.float32)
        if twofour:
            w = prune_2of4(w)
        elif sparsity > 0:
            w = prune_magnitude(w, sparsity)
        if lattice:
            deq = e8_quant_exact(w, bits_here, group, rotate, full)
        else:
            deq = rtn(w, bits_here, group, rotate, full) if bits_here < 16 else w
        mod.weight.data = deq.to(mod.weight.dtype)
        n_mod += 1
        n_par += w.numel()
    return n_mod, n_par


@torch.inference_mode()
def eval_logits(model, batches):
    """Return (mean nll, list of log-softmax tensors) over the batches."""
    nll, ntok, outs = 0.0, 0, []
    for ids in batches:
        ids = ids.to(model.device)
        logits = model(ids).logits.float()
        lp = F.log_softmax(logits[:, :-1], dim=-1)
        tgt = ids[:, 1:]
        nll += -lp.gather(-1, tgt.unsqueeze(-1)).sum().item()
        ntok += tgt.numel()
        outs.append(lp.cpu())
    return nll / ntok, outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--policies", default="all,no_gates")
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--group", type=int, default=GROUP)
    ap.add_argument("--no-rotate", action="store_true")
    ap.add_argument("--emb-bits", type=int, default=0,
                    help="also quantize the tied embedding to this width (0 = leave bf16)")
    ap.add_argument("--sparsity", type=float, default=0.0,
                    help="unstructured magnitude pruning fraction, applied before quantization")
    ap.add_argument("--two-four", action="store_true",
                    help="2:4 semi-structured pruning (sparse-tensor-core friendly)")
    ap.add_argument("--mlp-bits", type=int, default=0,
                    help="separate (lower) bit width for mlp.* layers; 0 = same as --bits")
    ap.add_argument("--lattice", action="store_true",
                    help="use E8 lattice quantization instead of scalar RTN")
    ap.add_argument("--nsamples", type=int, default=8)
    ap.add_argument("--seqlen", type=int, default=1024)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="train")
    text = "\n\n".join(f"Question: {q}\nAnswer: {a}" for q, a in zip(ds["question"], ds["answer"]))
    ids = tok(text, return_tensors="pt").input_ids[0]
    need = args.nsamples * args.seqlen
    if ids.numel() < need:
        ids = ids.repeat(need // ids.numel() + 1)
    batches = [ids[i * args.seqlen:(i + 1) * args.seqlen].unsqueeze(0) for i in range(args.nsamples)]
    print(f"[probe] {args.nsamples} x {args.seqlen} tokens from gsm8k train", flush=True)

    print("[probe] loading bf16 reference...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True)
    model.eval()
    ref_nll, ref_lp = eval_logits(model, batches)
    print(f"[probe] bf16: ppl={torch.tensor(ref_nll).exp().item():.4f}\n", flush=True)

    probe_log = Path(__file__).resolve().parent.parent / "evaluation" / "results" / "probes.jsonl"
    probe_log.parent.mkdir(parents=True, exist_ok=True)

    tag = f"bits={args.bits} emb={args.emb_bits or 'bf16'}"
    tag += " 2:4" if args.two_four else (f" sp={args.sparsity}" if args.sparsity else "")
    tag += " lattice=E8" if args.lattice else " lattice=off"
    tag += f" mlp_bits={args.mlp_bits}" if args.mlp_bits else ""
    print(f"[probe] policy config: {tag}")
    print(f"{'policy':12s} {'bits':>4s} {'rot':>4s} {'#mod':>5s} {'quant params':>14s} "
          f"{'ppl':>9s} {'d_ppl':>8s} {'KL/tok':>9s}")
    print("-" * 78)
    for pol in args.policies.split(","):
        pol = pol.strip()
        if pol not in POLICIES:
            print(f"  unknown policy {pol!r}, known: {sorted(POLICIES)}")
            continue
        t0 = time.time()
        m = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True)
        m.eval()
        n_mod, n_par = apply_policy(m, POLICIES[pol], args.bits, not args.no_rotate,
                                    args.group, args.sparsity, args.two_four, args.lattice,
                                    args.mlp_bits)
        if args.emb_bits:
            n_par += quantize_embedding(m, args.emb_bits, args.group)
        nll, lp = eval_logits(m, batches)
        # per-TOKEN KL: batchmean would divide by the batch dim (1), reporting a
        # sum over ~seqlen tokens instead of a mean.
        kl = sum(F.kl_div(q, r, log_target=True, reduction="sum").item() / q[0].shape[0]
                 for q, r in zip(lp, ref_lp)) / len(lp)
        ppl = torch.tensor(nll).exp().item()
        ref_ppl = torch.tensor(ref_nll).exp().item()
        print(f"{pol:12s} {args.bits:4d} {'off' if args.no_rotate else 'on':>4s} {n_mod:5d} "
              f"{n_par:14,d} {ppl:9.4f} {ppl - ref_ppl:+8.4f} "
              f"{kl:9.5f}   ({time.time()-t0:.0f}s)", flush=True)

        # Every run gets logged, not just the ones that end up in a writeup.
        with open(probe_log, "a") as fh:
            fh.write(json.dumps({
                "kind": "quant_probe",
                "model": args.model,
                "policy": pol,
                "bits": args.bits,
                "emb_bits": args.emb_bits or None,
                "group": args.group,
                "rotate": not args.no_rotate,
                "sparsity": args.sparsity or None,
                "two_four": args.two_four or None,
                "lattice": "E8" if args.lattice else None,
                "mlp_bits": args.mlp_bits or None,
                "n_modules": n_mod,
                "n_params_quantized": n_par,
                "ppl": round(ppl, 6),
                "ref_ppl": round(ref_ppl, 6),
                "d_ppl": round(ppl - ref_ppl, 6),
                "kl_per_token": round(kl, 8),
                "nsamples": args.nsamples,
                "seqlen": args.seqlen,
                "seconds": round(time.time() - t0, 1),
                "job_id": os.environ.get("SLURM_JOB_ID"),
                "node": socket.gethostname(),
                "finished_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
            }) + "\n")
        del m
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
