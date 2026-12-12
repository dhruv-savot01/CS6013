#!/usr/bin/env python3
"""Which channels matter to the final output, on math vs non-math reasoning?

For every decoder Linear this records, per output row and per input column:
  * activation energy (input and output), and how often MLP neurons fire;
  * diagonal Fisher of the *final* token distribution w.r.t. the weights, rolled
    up by row and by column. Labels are sampled from the model itself, so
    E[grad^2] is the true Fisher, not the empirical one. This is end to end across
    layers: expected KL/token from independent weight noise is
    0.5 * sum_ij F_ij * var_ij / tokens.

GPTQ, by contrast, only sees each layer's own unweighted output error.

Math traces are split into A/B, so an allocation fitted on A can be scored on B.
No AIME or MATH-500 data is used.
"""
import argparse
import os
import random
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

ap = argparse.ArgumentParser()
ap.add_argument("--math", default=os.path.expanduser("~/cs6013_work/distill/traces.pt"))
ap.add_argument("--generic", default=os.path.expanduser("~/cs6013_work/mechinterp/generic_traces.pt"))
ap.add_argument("--n-math", type=int, default=240)
ap.add_argument("--n-generic", type=int, default=120)
ap.add_argument("--max-len", type=int, default=4096)
ap.add_argument("--chunk", type=int, default=128)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default=os.path.expanduser("~/cs6013_work/mechinterp/fisher.pt"))
args = ap.parse_args()

torch.manual_seed(args.seed)
dev = "cuda"
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-4B", dtype=torch.bfloat16).to(dev)
for p in model.parameters():
    p.requires_grad_(False)
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.config.use_cache = False
model.train()  # checkpointing is only active in train mode; the config has no dropout

linears = {}
for li, layer in enumerate(model.model.layers):
    for n, m in layer.named_modules():
        if isinstance(m, nn.Linear):
            linears[f"{li}.{n}"] = m
            m.weight.requires_grad_(True)
emb = model.model.embed_tokens
emb.weight.requires_grad_(True)
W32 = emb.weight.detach().float()
V, D = W32.shape
print(f"[fisher] {len(linears)} linears, vocab {V}, dim {D}", flush=True)


def fresh():
    z = lambda n: torch.zeros(n, dtype=torch.float64, device=dev)
    s = {k: dict(F_row=z(m.out_features), F_col=z(m.in_features), in2=z(m.in_features),
                 out2=z(m.out_features), fire=z(m.in_features)) for k, m in linears.items()}
    return dict(lin=s, emb_in=z(V), emb_head=z(V), emb_tied=z(V), positions={k: 0 for k in linears},
                tokens=0, traces=0)


collecting = [None]


def make_hook(name):
    def hook(_m, inp, out):
        st = collecting[0]
        if st is None:
            return
        x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
        y = out.detach().float().reshape(-1, out.shape[-1])
        s = st["lin"][name]
        s["in2"] += x.pow(2).sum(0).double()
        s["out2"] += y.pow(2).sum(0).double()
        s["fire"] += (x.abs() > 0.1 * x.pow(2).mean().sqrt()).sum(0).double()
        st["positions"][name] += x.shape[0]
    return hook


for k, m in linears.items():
    m.register_forward_hook(make_hook(k))


def one_trace(tr, st):
    ids = tr["ids"].long().to(dev).unsqueeze(0)
    p = tr["prompt_len"]
    collecting[0] = st
    with torch.no_grad():
        h0 = model.model(input_ids=ids).last_hidden_state[0, :-1].float()
    collecting[0] = None

    T = h0.shape[0]
    g = torch.zeros_like(h0)
    G_head = torch.zeros(V, D, device=dev)
    for c in range(p - 1, T, args.chunk):
        hc = h0[c:c + args.chunk]
        P = F.softmax(hc @ W32.T, dim=-1)
        y = torch.multinomial(P, 1).squeeze(1)
        g[c:c + args.chunk] = W32[y] - P @ W32
        G_head.index_add_(0, y, hc)
        G_head -= P.T @ hc
        del P

    h = model.model(input_ids=ids).last_hidden_state[0, :-1]
    h.backward(gradient=g.to(h.dtype))
    for k, m in linears.items():
        gw = m.weight.grad.float().pow(2)
        s = st["lin"][k]
        s["F_row"] += gw.sum(1).double()
        s["F_col"] += gw.sum(0).double()
    G_in = emb.weight.grad.float()
    st["emb_in"] += G_in.pow(2).sum(1).double()
    st["emb_head"] += G_head.pow(2).sum(1).double()
    st["emb_tied"] += (G_in + G_head).pow(2).sum(1).double()
    model.zero_grad(set_to_none=True)
    st["tokens"] += T - p + 1
    st["traces"] += 1


def to_cpu(st):
    return dict(lin={k: {a: b.cpu().float() for a, b in v.items()} for k, v in st["lin"].items()},
                emb_in=st["emb_in"].cpu().float(), emb_head=st["emb_head"].cpu().float(),
                emb_tied=st["emb_tied"].cpu().float(), positions=st["positions"],
                tokens=st["tokens"], traces=st["traces"])


rng = random.Random(args.seed)


def pick(path, n):
    t = [x for x in torch.load(path, weights_only=False)["traces"] if x["ids"].numel() <= args.max_len]
    rng.shuffle(t)
    return t[:n]


sets = {"math_A": [], "math_B": [], "generic": pick(args.generic, args.n_generic)}
for i, tr in enumerate(pick(args.math, args.n_math)):
    sets["math_A" if i % 2 == 0 else "math_B"].append(tr)
stats = {k: fresh() for k in sets}
# interleave the three sets so that a partial save is still comparable
queue = [(k, tr) for k, v in sets.items() for tr in v]
rng.shuffle(queue)
print(f"[fisher] {len(queue)} traces: " + ", ".join(f"{k}={len(v)}" for k, v in sets.items()), flush=True)
t0 = time.time()
tok = 0
for i, (k, tr) in enumerate(queue, 1):
    one_trace(tr, stats[k])
    tok += tr["ids"].numel()
    if i == 1 or i % 20 == 0 or i == len(queue):
        torch.save({k: to_cpu(v) for k, v in stats.items()}, args.out + ".tmp")
        os.replace(args.out + ".tmp", args.out)
        print(f"[fisher] {i}/{len(queue)} traces, {tok / (time.time() - t0):.0f} tok/s, "
              f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
print("[fisher] done", flush=True)
