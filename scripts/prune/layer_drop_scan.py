#!/usr/bin/env python3
"""Layer-drop sensitivity of the bf16 model: KL(bf16 || bf16 with decoder layer l skipped) for every l.

Skipping a layer means its output is its input (the residual stream passes through unchanged), as in
ShortGPT (Men et al., arXiv:2403.03853) and LaCo. Cheap layers are candidates for depth pruning: removing k of
the 32 layers frees 1/32 of the decoder bytes each, which can be spent as a higher bit rate on the rest.
Also tries greedy multi-layer drops (the cheapest layers first) to see whether damage adds up.
Data: the same held-out bf16 thinking-trace tokens as scripts/tenpct/kl_eval.py (MetaMathQA train).

    python scripts/prune/layer_drop_scan.py --n 16 --out ~/cs6013_work/prune/layer_drop.json
"""
import argparse
import json
import os

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=16)
ap.add_argument("--seqlen", type=int, default=2048)
ap.add_argument("--offset", type=int, default=1_000_000)
ap.add_argument("--greedy", type=int, default=6, help="also drop the k cheapest layers together, k = 2..this")
ap.add_argument("--out", required=True)
a = ap.parse_args()

ids = torch.load(os.path.expanduser("~/cs6013_work/calib/thinking_traces.pt"))["ids"].long()
ids = ids[a.offset:a.offset + a.n * a.seqlen].reshape(a.n, a.seqlen)
dev = "cuda"
M = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-4B", dtype=torch.bfloat16).to(dev).eval()
layers = M.model.layers
kinds = [getattr(l, "layer_type", None) or ("full" if hasattr(l, "self_attn") else "linear") for l in layers]
skip: set[int] = set()


def make_hook(li):
    def hook(_m, args, kwargs, out):
        if li not in skip:
            return out
        h = args[0] if args else kwargs["hidden_states"]
        if isinstance(out, tuple):
            return (h,) + tuple(out[1:])
        return h
    return hook


for li, l in enumerate(layers):
    l.register_forward_hook(make_hook(li), with_kwargs=True)

with torch.inference_mode():
    ref = [M.model(input_ids=ids[i:i + 1].to(dev)).last_hidden_state[0, :-1] for i in range(a.n)]

    def kl_now():
        tot, n = 0.0, 0
        for i in range(a.n):
            hs = M.model(input_ids=ids[i:i + 1].to(dev)).last_hidden_state[0, :-1]
            for c in range(0, hs.shape[0], 512):
                lt = F.log_softmax(M.lm_head(ref[i][c:c + 512]).float(), -1)
                ls = F.log_softmax(M.lm_head(hs[c:c + 512]).float(), -1)
                tot += float((lt.exp() * (lt - ls)).sum())
                n += lt.shape[0]
        return tot / n

    single = {}
    for li in range(len(layers)):
        skip = {li}
        single[li] = kl_now()
        print(f"[drop] L{li:2d} ({kinds[li]}): KL {single[li]:.4f}", flush=True)
    order = sorted(single, key=single.get)
    multi = {}
    for k in range(2, a.greedy + 1):
        skip = set(order[:k])
        multi[k] = {"layers": sorted(skip), "kl": kl_now()}
        print(f"[drop] {k} cheapest {sorted(skip)}: KL {multi[k]['kl']:.4f}", flush=True)
json.dump({"single": single, "kinds": kinds, "multi": multi, "tokens": a.n * (a.seqlen - 1)}, open(a.out, "w"), indent=1)
print(f"[drop] -> {a.out}", flush=True)
