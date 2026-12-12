#!/usr/bin/env python3
"""Do the MLP's values support shrinking it to a lower dimension?

MLP: y = down( silu(gate(x)) * up(x) ), with 9216 neurons. gate, up and down are 54% of all parameters.

Tests, all on real weights and bf16 activations from math traces (never AIME or MATH-500):
  A. Spectra: energy captured by rank k, raw and activation-weighted. Hidden and output dimension.
     Duplicate neurons. How much importance the least important neurons hold.
  B. End-to-end KL, all layers replaced, no other compression:
     - plain ECSQ rounding at several rates, the bar to beat at equal bytes
     - rank-k gate, up or down, including k=1 (a projection replaced by one vector pair)
     - neuron removal, by Fisher, by energy, or at random, with and without a least-squares
       refit of down (closed form, no gradient training)
  C. Per-layer output R^2 on held-out traces when up or gate is rank-k, with down refit, which is
     the most generous version of the "single vector" idea.
"""
import json
import math
import os
import random
import time

import torch
from transformers import AutoModelForCausalLM

W = os.path.expanduser("~/cs6013_work")
OUT = f"{W}/mechinterp/mlp_structure.jsonl"
NFIT, NEV = int(os.environ.get("NFIT", 100)), int(os.environ.get("NEV", 8))
SAMPLE = [3, 14, 22, 31]
RANKS = [1, 16, 64, 256, 1024]
dev = "cuda"
torch.manual_seed(0)
t0 = time.time()


def rec(**k):
    k["t"] = round(time.time() - t0)
    print(json.dumps(k), flush=True)
    open(OUT, "a").write(json.dumps(k) + "\n")


model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-4B", dtype=torch.bfloat16).to(dev).eval()
for p in model.parameters():
    p.requires_grad_(False)
layers = model.model.layers
NL = len(layers)
mlps = [l.mlp for l in layers]
N, D = mlps[0].gate_proj.out_features, mlps[0].gate_proj.in_features
W32 = model.model.embed_tokens.weight.float()

tr = [x for x in torch.load(f"{W}/distill/traces.pt", weights_only=False)["traces"] if x["ids"].numel() <= 4096]
random.Random(7).shuffle(tr)
fit, study_fit, study_test = tr[:NFIT], tr[NFIT:NFIT + 30], tr[NFIT + 30:NFIT + 45]
ev = torch.load(f"{W}/calib/thinking_traces.pt")["ids"].long()[1_000_000:1_000_000 + NEV * 2048].reshape(NEV, 2048)

# ---------------------------------------------------------------- activation statistics
H_in = [torch.zeros(D, D, device=dev) for _ in range(NL)]
H_h = [torch.zeros(N, N, device=dev) for _ in range(NL)]
C_y = [torch.zeros(D, D, device=dev) for _ in range(NL)]
cnt = [0] * NL
handles = []
for i, m in enumerate(mlps):
    def pre(_m, inp, i=i):
        x = inp[0].float().reshape(-1, D)
        H_in[i] += x.T @ x
    def post(_m, inp, out, i=i):
        h, y = inp[0].float().reshape(-1, N), out.float().reshape(-1, D)
        H_h[i] += h.T @ h
        C_y[i] += y.T @ y
        cnt[i] += h.shape[0]
    handles += [m.gate_proj.register_forward_pre_hook(pre), m.down_proj.register_forward_hook(post)]
with torch.no_grad():
    for t in fit:
        model.model(input_ids=t["ids"].long().to(dev).unsqueeze(0))
for h_ in handles:
    h_.remove()
for i in range(NL):
    H_in[i] /= cnt[i]
    H_h[i] /= cnt[i]
    C_y[i] /= cnt[i]
rec(stage="activations", tokens=cnt[0], traces=len(fit))


# ---------------------------------------------------------------- A: spectra
def frac(s2, ks):
    c = s2.cumsum(0) / s2.sum()
    return {str(k): round(float(c[min(k, len(c)) - 1]), 4) for k in ks}


def k_for(s2, targets=(0.5, 0.9, 0.99, 0.999)):
    c = s2.cumsum(0) / s2.sum()
    return {str(a): int((c < a).sum()) + 1 for a in targets}


fac = {}
KMAX = max(RANKS)
for i in range(NL):
    Gw = mlps[i].gate_proj.weight.float()
    Uw = mlps[i].up_proj.weight.float()
    Dw = mlps[i].down_proj.weight.float()
    H = H_in[i]
    ev_, Q = torch.linalg.eigh(H)
    s = (ev_.clamp(min=0) + 0.01 * torch.diag(H).mean()).sqrt()
    fac[i] = {}
    out = {}
    for name, w in (("gate", Gw), ("up", Uw)):
        U_, S_, Vh = torch.linalg.svd((w @ Q) * s, full_matrices=False)
        fac[i][name] = ((U_[:, :KMAX]).cpu(), S_.cpu(), ((Vh[:KMAX] / s) @ Q.T).cpu())
        out[f"{name}_weighted"] = frac(S_.pow(2), RANKS)
    e_y, E = torch.linalg.eigh(C_y[i])
    e_y, E = e_y.flip(0).clamp(min=0), E.flip(1)
    fac[i]["down"] = E[:, :KMAX].cpu()
    out["down_weighted"] = frac(e_y, RANKS)
    if i in SAMPLE:
        for name, w in (("gate", Gw), ("up", Uw), ("down", Dw)):
            out[f"{name}_raw"] = frac(torch.linalg.svdvals(w).pow(2), RANKS)
        out["output_dim_k"] = k_for(e_y)
        out["input_dim_k"] = k_for(ev_.flip(0).clamp(min=0))
        out["hidden_dim_k"] = k_for(torch.linalg.eigvalsh(H_h[i]).flip(0).clamp(min=0))
        for name, w in (("gate", Gw), ("up", Uw), ("down_cols", Dw.T)):
            c = torch.nn.functional.normalize(w, dim=1)
            mx = []
            for a in range(0, N, 1024):
                sim = (c[a:a + 1024] @ c.T).abs()
                sim[torch.arange(sim.shape[0]), a + torch.arange(sim.shape[0])] = 0
                mx.append(sim.amax(1))
            mx = torch.cat(mx)
            out[f"{name}_nearest_neighbor_cos"] = {"median": round(float(mx.median()), 3), "p99": round(float(mx.quantile(0.99)), 3),
                                                   "frac_gt_0.9": round(float((mx > 0.9).float().mean()), 5)}
    rec(stage="spectrum", layer=i, **out)
    del Gw, Uw, Dw
torch.cuda.empty_cache()

fisher = torch.load(f"{W}/mechinterp/fisher.pt", weights_only=False)
score = {"fisher": {}, "energy": {}}
for i in range(NL):
    k = f"{i}.mlp.down_proj"
    Dw = mlps[i].down_proj.weight.float()
    col = Dw.pow(2).sum(0)
    F_col = (fisher["math_A"]["lin"][k]["F_col"] + fisher["math_B"]["lin"][k]["F_col"]).to(dev)
    score["fisher"][i] = F_col * col / D             # predicted KL from zeroing the neuron
    score["energy"][i] = torch.diag(H_h[i]) * col    # its share of output energy (diagonal)
for pol, sc in score.items():
    shares = {str(f): round(sum(float(sc[i].sort().values[:int(N * f)].sum() / sc[i].sum()) for i in range(NL)) / NL, 5)
              for f in (0.1, 0.25, 0.5, 0.75, 0.9)}
    rec(stage="neuron_share", policy=pol, bottom_fraction_holds=shares)

# ---------------------------------------------------------------- B: end-to-end KL
orig = {(i, n): getattr(mlps[i], f"{n}_proj").weight.data for i in range(NL) for n in ("gate", "up", "down")}


def put(i, n, w):
    getattr(mlps[i], f"{n}_proj").weight.data = w.to(torch.bfloat16)


def restore():
    for (i, n), w in orig.items():
        getattr(mlps[i], f"{n}_proj").weight.data = w


@torch.no_grad()
def hidden():
    return [model.model(input_ids=ev[b:b + 1].to(dev)).last_hidden_state[0, :-1].float() for b in range(NEV)]


ref = hidden()


@torch.no_grad()
def kl():
    hs = hidden()
    tot, agree, n = 0.0, 0, 0
    for r, s in zip(ref, hs):
        for c in range(0, r.shape[0], 256):
            lt = torch.log_softmax(r[c:c + 256] @ W32.T, -1)
            ls = torch.log_softmax(s[c:c + 256] @ W32.T, -1)
            tot += float((lt.exp() * (lt - ls)).sum())
            agree += int((lt.argmax(-1) == ls.argmax(-1)).sum())
            n += lt.shape[0]
    return round(tot / n, 5), round(agree / n, 4)


def entropy(q):
    c = torch.bincount((q - q.min()).long().flatten())
    c = c[c > 0].double()
    p = c / c.sum()
    return float(-(p * p.log2()).sum())


def ecsq(w, alpha):
    step = alpha * w.pow(2).mean(1, keepdim=True).sqrt()
    q = torch.round(w / step)
    return q * step, entropy(q)


rec(stage="kl_check", unchanged=kl())
for target in (4.0, 3.0, 2.0, 1.5, 1.0):
    alpha = 2 ** (2.047 - target)
    for group in (("gate",), ("up",), ("down",), ("gate", "up", "down")):
        hs = []
        for i in range(NL):
            for n in group:
                q, h_ = ecsq(orig[(i, n)].float(), alpha)
                put(i, n, q)
                hs.append(h_)
        rec(stage="arm", kind="ecsq", tensors="+".join(group), bpw=round(sum(hs) / len(hs), 3), kl=kl())
        restore()


def rank_k(i, n, k):
    if n == "down":
        E = fac[i]["down"][:, :k].to(dev)
        return E @ (E.T @ orig[(i, n)].float())
    U_, S_, V_ = fac[i][n]
    return (U_[:, :k].to(dev) * S_[:k].to(dev)) @ V_[:k].to(dev)


def bpw8(k, m, n_):
    return round(k * (m + n_) * 8 / (m * n_), 3)


for group in (("gate",), ("up",), ("down",), ("gate", "up", "down")):
    for k in RANKS:
        for i in range(NL):
            for n in group:
                put(i, n, rank_k(i, n, k))
        rec(stage="arm", kind="rank_k", tensors="+".join(group), k=k, bpw_if_8bit_factors=bpw8(k, N, D), kl=kl())
        restore()

g = torch.Generator(device=dev).manual_seed(0)
for pol in ("fisher", "energy", "random"):
    for keep in (0.9, 0.75, 0.5, 0.25):
        n_keep = int(N * keep)
        idx = {}
        for i in range(NL):
            idx[i] = (score[pol][i].topk(n_keep).indices if pol != "random"
                      else torch.randperm(N, generator=g, device=dev)[:n_keep]).sort().values
        for i in range(NL):
            w = orig[(i, "down")].float().clone()
            mask = torch.ones(N, dtype=torch.bool, device=dev)
            mask[idx[i]] = False
            w[:, mask] = 0
            put(i, "down", w)
        rec(stage="arm", kind="remove", policy=pol, keep=keep, refit=False, mlp_size=keep, kl=kl())
        for i in range(NL):
            S = idx[i]
            H = H_h[i]
            A = H[S][:, S].clone()
            A[torch.arange(n_keep), torch.arange(n_keep)] += 1e-3 * torch.diag(H).mean()
            rhs = orig[(i, "down")].float() @ H[:, S]
            sol = torch.linalg.solve(A, rhs.T).T
            w = torch.zeros_like(orig[(i, "down")], dtype=torch.float32)
            w[:, S] = sol
            put(i, "down", w)
        rec(stage="arm", kind="remove", policy=pol, keep=keep, refit=True, mlp_size=keep, kl=kl())
        restore()

del H_h, H_in, C_y, score
torch.cuda.empty_cache()

# ---------------------------------------------------------------- C: output R^2 with down refit
cfgs = [("up", k) for k in (1, 16, 64, 256)] + [("gate", k) for k in (1, 16, 64, 256)] + [("up_ecsq", 3.0), ("up_ecsq", 1.5)]
Wc = {}
for i in SAMPLE:
    for c in cfgs:
        if c[0] == "up_ecsq":
            Wc[(i, c)] = ecsq(orig[(i, "up")].float(), 2 ** (2.047 - c[1]))[0]
        else:
            Wc[(i, c)] = rank_k(i, c[0], c[1])
Cc = {(i, c): torch.zeros(N, N, device=dev) for i in SAMPLE for c in cfgs}
Bc = {(i, c): torch.zeros(N, D, device=dev) for i in SAMPLE for c in cfgs}


def h_of(i, c, x):
    m = mlps[i]
    gate = x @ Wc[(i, c)].T if c[0] == "gate" else x @ orig[(i, "gate")].float().T
    up = x @ Wc[(i, c)].T if c[0] != "gate" else x @ orig[(i, "up")].float().T
    return m.act_fn(gate) * up


handles = []
for i in SAMPLE:
    def fit_hook(_m, inp, out, i=i):
        x, y = inp[0].float().reshape(-1, D), out.float().reshape(-1, D)
        for c in cfgs:
            h = h_of(i, c, x)
            Cc[(i, c)] += h.T @ h
            Bc[(i, c)] += h.T @ y
    handles.append(mlps[i].register_forward_hook(fit_hook))
with torch.no_grad():
    for t in study_fit:
        model.model(input_ids=t["ids"].long().to(dev).unsqueeze(0))
for h_ in handles:
    h_.remove()
Dr = {}
for key in Cc:
    A = Cc[key]
    A[torch.arange(N), torch.arange(N)] += 1e-3 * torch.diag(A).mean().clamp(min=1e-12)
    Dr[key] = torch.linalg.solve(A, Bc[key]).T
del Cc, Bc
torch.cuda.empty_cache()
sse = {key: [0.0, 0.0] for key in Dr}
tot = {i: 0.0 for i in SAMPLE}
handles = []
for i in SAMPLE:
    def test_hook(_m, inp, out, i=i):
        x, y = inp[0].float().reshape(-1, D), out.float().reshape(-1, D)
        tot[i] += float(y.pow(2).sum())
        for c in cfgs:
            h = h_of(i, c, x)
            sse[(i, c)][0] += float((h @ orig[(i, "down")].float().T - y).pow(2).sum())
            sse[(i, c)][1] += float((h @ Dr[(i, c)].T - y).pow(2).sum())
    handles.append(mlps[i].register_forward_hook(test_hook))
with torch.no_grad():
    for t in study_test:
        model.model(input_ids=t["ids"].long().to(dev).unsqueeze(0))
for h_ in handles:
    h_.remove()
for (i, c), (a, b) in sse.items():
    rec(stage="r2", layer=i, cfg=c[0], value=c[1], r2_no_refit=round(1 - a / tot[i], 4), r2_refit=round(1 - b / tot[i], 4))
print("=== MLP_STRUCTURE_OK ===", flush=True)
