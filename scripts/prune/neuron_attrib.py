#!/usr/bin/env python3
"""Attribution-patching scores for every MLP neuron (mechanistic-interpretability ranking for pruning).

Pruning neuron j of layer l sets its activation a_j = act(gate_j x) * (up_j x) to zero. Attribution
patching (Nanda 2023; edge attribution patching, Syed et al. arXiv:2310.10348) estimates the effect of
that ablation on the loss to first order: dL ~ -sum_t a_jt * dL/da_jt. Here L is the CE of the model's
own *correct* bf16 reasoning traces (MetaMathQA train questions, ~/cs6013_work/distill/traces.pt), so the
score measures how much each neuron contributes to producing correct maths reasoning.

Saved per layer (float32, 9216 each):
  attr      sum over traces of |sum_t a*g|            first-order ablation effect, per trace
  attr_sq   sum over tokens of (a*g)^2                 token-level (Fisher-like) ablation sensitivity
  act2      sum over tokens of a^2                     activation energy (for the Wanda-like baseline)
  mean_a    mean activation (for mean-ablation variants)
No AIME, HMMT or MATH test data is used.

    PYTHONPATH=~/cs6013_work/tenpct/pylib python scripts/prune/neuron_attrib.py --n 240
"""
import argparse
import os
import random
import time

import torch
from transformers import AutoModelForCausalLM

ap = argparse.ArgumentParser()
ap.add_argument("--traces", default=os.path.expanduser("~/cs6013_work/distill/traces.pt"))
ap.add_argument("--n", type=int, default=240)
ap.add_argument("--max-len", type=int, default=3072)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--minutes", type=float, default=150)
ap.add_argument("--out", default=os.path.expanduser("~/cs6013_work/prune/attrib.pt"))
args = ap.parse_args()
os.makedirs(os.path.dirname(args.out), exist_ok=True)

dev = "cuda"
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-4B", dtype=torch.bfloat16).to(dev)
for p in model.parameters():
    p.requires_grad_(False)
model.config.use_cache = False
layers = model.model.layers
NL, N = len(layers), layers[0].mlp.down_proj.in_features
z = lambda: [torch.zeros(N, dtype=torch.float64, device=dev) for _ in range(NL)]
S = dict(attr=z(), attr_sq=z(), act2=z(), sum_a=z())
saved = {}


def make_hook(li):
    def hook(_m, inp, _o):
        a = inp[0]
        if not a.requires_grad:
            return
        saved[li] = a.detach()

        def on_grad(g, li=li):
            x = saved.pop(li)[0].float()  # (T, N)
            gg = g[0].float()
            ag = x * gg
            S["attr"][li] += ag.sum(0).abs().double()
            S["attr_sq"][li] += ag.pow(2).sum(0).double()
            S["act2"][li] += x.pow(2).sum(0).double()
            S["sum_a"][li] += x.sum(0).double()
        a.register_hook(on_grad)
    return hook


for li, l in enumerate(layers):
    l.mlp.down_proj.register_forward_hook(make_hook(li))

tr = [x for x in torch.load(args.traces, weights_only=False)["traces"] if x["ids"].numel() <= args.max_len]
random.Random(args.seed).shuffle(tr)
tr = tr[:args.n]
emb = model.get_input_embeddings()
t0, tokens, done = time.time(), 0, 0
for i, t in enumerate(tr):
    ids = t["ids"].long().to(dev).unsqueeze(0)
    p = int(t["prompt_len"])
    x = emb(ids).detach().requires_grad_(True)
    logits = model(inputs_embeds=x).logits[0, p - 1:-1].float()
    loss = torch.nn.functional.cross_entropy(logits, ids[0, p:], reduction="sum")
    loss.backward()
    del logits, loss, x
    tokens += ids.shape[1]
    done += 1
    if i % 20 == 0:
        print(f"[attr] {i + 1}/{len(tr)} tokens {tokens} {time.time() - t0:.0f}s", flush=True)
    if time.time() - t0 > args.minutes * 60:
        print("[attr] time budget reached", flush=True)
        break

out = {k: torch.stack([v.float().cpu() for v in S[k]]) for k in ("attr", "attr_sq", "act2")}
out["mean_a"] = torch.stack([v.float().cpu() for v in S["sum_a"]]) / max(tokens, 1)
out.update(traces=done, tokens=tokens, source=args.traces, max_len=args.max_len)
torch.save(out, args.out)
print(f"[attr] {done} traces, {tokens} tokens -> {args.out}", flush=True)
