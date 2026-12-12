#!/usr/bin/env python3
"""Fewer neurons at more bits, or all neurons at fewer bits, at equal MLP storage?

Grid over total MLP rate R (bits per original MLP weight) and neuron fraction p. Neurons are
ranked by end-to-end Fisher, down is refit by least squares (no gradient training), then the kept
weights are rounded with ECSQ at about R/p. Only the MLP is compressed, so KL here is not a
whole-model figure. No GPTQ or rotation in any arm, so low-rate numbers are pessimistic for all.
"""
import json
import os
import random
import time

import torch
from transformers import AutoModelForCausalLM

W = os.path.expanduser("~/cs6013_work")
OUT = f"{W}/mechinterp/mlp_tradeoff.jsonl"
dev = "cuda"
NFIT, NEV = 100, 8
t0 = time.time()
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-4B", dtype=torch.bfloat16).to(dev).eval()
for p in model.parameters():
    p.requires_grad_(False)
mlps = [l.mlp for l in model.model.layers]
NL, N, D = len(mlps), mlps[0].gate_proj.out_features, mlps[0].gate_proj.in_features
W32 = model.model.embed_tokens.weight.float()
tr = [x for x in torch.load(f"{W}/distill/traces.pt", weights_only=False)["traces"] if x["ids"].numel() <= 4096]
random.Random(7).shuffle(tr)
ev = torch.load(f"{W}/calib/thinking_traces.pt")["ids"].long()[1_000_000:1_000_000 + NEV * 2048].reshape(NEV, 2048)

H_h = [torch.zeros(N, N, device=dev) for _ in range(NL)]
cnt = [0] * NL
handles = []
for i, m in enumerate(mlps):
    def post(_m, inp, _o, i=i):
        h = inp[0].float().reshape(-1, N)
        H_h[i] += h.T @ h
        cnt[i] += h.shape[0]
    handles.append(m.down_proj.register_forward_hook(post))
with torch.no_grad():
    for t in tr[:NFIT]:
        model.model(input_ids=t["ids"].long().to(dev).unsqueeze(0))
for h_ in handles:
    h_.remove()
for i in range(NL):
    H_h[i] /= cnt[i]

orig = {(i, n): getattr(mlps[i], f"{n}_proj").weight.data for i in range(NL) for n in ("gate", "up", "down")}
fisher = torch.load(f"{W}/mechinterp/fisher.pt", weights_only=False)
score = []
for i in range(NL):
    k = f"{i}.mlp.down_proj"
    F_col = (fisher["math_A"]["lin"][k]["F_col"] + fisher["math_B"]["lin"][k]["F_col"]).to(dev)
    score.append(F_col * orig[(i, "down")].float().pow(2).sum(0) / D)


def put(i, n, w):
    getattr(mlps[i], f"{n}_proj").weight.data = w.to(torch.bfloat16)


@torch.no_grad()
def hidden():
    return [model.model(input_ids=ev[b:b + 1].to(dev)).last_hidden_state[0, :-1].float() for b in range(NEV)]


ref = hidden()


@torch.no_grad()
def kl():
    tot, agree, n = 0.0, 0, 0
    for r, s in zip(ref, hidden()):
        for c in range(0, r.shape[0], 256):
            lt = torch.log_softmax(r[c:c + 256] @ W32.T, -1)
            ls = torch.log_softmax(s[c:c + 256] @ W32.T, -1)
            tot += float((lt.exp() * (lt - ls)).sum())
            agree += int((lt.argmax(-1) == ls.argmax(-1)).sum())
            n += lt.shape[0]
    return round(tot / n, 5), round(agree / n, 4)


def ecsq(w, alpha):
    step = alpha * w.pow(2).mean(1, keepdim=True).sqrt().clamp(min=1e-12)
    q = torch.round(w / step)
    c = torch.bincount((q - q.min()).long().flatten())
    c = c[c > 0].double()
    p = c / c.sum()
    return q * step, float(-(p * p.log2()).sum()), q.numel()


for keep in (1.0, 0.9, 0.75, 0.6, 0.5, 0.4):
    n_keep = int(N * keep)
    S = [score[i].topk(n_keep).indices.sort().values for i in range(NL)]
    Dref = []
    for i in range(NL):
        if keep == 1.0:
            Dref.append(orig[(i, "down")].float())
            continue
        A = H_h[i][S[i]][:, S[i]].clone()
        A[torch.arange(n_keep), torch.arange(n_keep)] += 1e-3 * torch.diag(H_h[i]).mean()
        Dref.append(torch.linalg.solve(A, (orig[(i, "down")].float() @ H_h[i][:, S[i]]).T).T)
    for R in (1.2, 1.6, 2.0, 2.5, 3.2):
        alpha = 2 ** (2.047 - R / keep)
        bits, numel = 0.0, 0
        for i in range(NL):
            gq, b1, n1 = ecsq(orig[(i, "gate")].float()[S[i]], alpha)
            uq, b2, n2 = ecsq(orig[(i, "up")].float()[S[i]], alpha)
            dq, b3, n3 = ecsq(Dref[i], alpha)
            bits += b1 * n1 + b2 * n2 + b3 * n3
            numel += n1 + n2 + n3
            g_ = torch.zeros(N, D, device=dev); g_[S[i]] = gq
            u_ = torch.zeros(N, D, device=dev); u_[S[i]] = uq
            d_ = torch.zeros(D, N, device=dev); d_[:, S[i]] = dq
            put(i, "gate", g_); put(i, "up", u_); put(i, "down", d_)
        r = dict(keep=keep, target_R=R, bits_on_kept=round(bits / numel, 3),
                 bits_per_original_mlp_weight=round(bits / (3 * N * D * NL), 3), kl=kl(), t=round(time.time() - t0))
        print(json.dumps(r), flush=True)
        open(OUT, "a").write(json.dumps(r) + "\n")
print("=== TRADEOFF_OK ===", flush=True)
