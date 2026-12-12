#!/usr/bin/env python3
"""Analyse fisher.pt: (1) is importance concentrated and reproducible, (2) is it
math-specific, (3) do math-selective neurons connect across layers into channels,
(4) what would reallocating bits gain at equal total rate, scored on held-out traces.

(4) is a second-order prediction for independent noise, so it only ranks policies; the real
test is a build evaluated on AIME.
"""
import argparse
import glob
import json
import math
import os

import torch
from safetensors import safe_open

ap = argparse.ArgumentParser()
ap.add_argument("--fisher", default=os.path.expanduser("~/cs6013_work/mechinterp/fisher.pt"))
ap.add_argument("--channels", type=int, default=1, help="run the cross-layer weight analysis")
args = ap.parse_args()
S = torch.load(args.fisher, weights_only=False)
A, B, G = S["math_A"], S["math_B"], S["generic"]
print("traces/tokens:", {k: (v["traces"], v["tokens"]) for k, v in S.items()})
keys = list(A["lin"])

snap = sorted(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots/*")))[0]
wm = json.load(open(f"{snap}/model.safetensors.index.json"))["weight_map"]
PFX = "model.language_model.layers."


def load(k):
    key = f"{PFX}{k}.weight"
    with safe_open(f"{snap}/{wm[key]}", "pt") as f:
        return f.get_tensor(key).float()


def rank(x):
    r = torch.zeros_like(x)
    r[x.argsort()] = torch.arange(len(x), dtype=x.dtype)
    return r


def sp(a, b):
    a, b = rank(a), rank(b)
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-12))


def share(x, f):
    s = x.sort(descending=True).values
    return float(s[:max(1, int(len(s) * f))].sum() / s.sum())


def kind(k):
    return k.split(".", 1)[1]


def norm(st, k, f):
    return st["lin"][k][f] / max(st["tokens"], 1)


# ------------------------------------------------------------------ 1+2
print("\n== importance by tensor type (F = end-to-end Fisher, A vs B = held-out math)")
print(f"{'tensor':28s} {'unit':>6s} {'top1%':>6s} {'top10%':>7s} {'A~B':>6s} {'math~gen':>9s} {'act~F':>6s} {'gen/math>4x':>12s} {'math/gen>4x':>12s} {'noise>4x':>9s}")
for kd in sorted({kind(k) for k in keys}):
    for unit, F_, act in (("row", "F_row", "out2"), ("col", "F_col", "in2")):
        rows = []
        for k in keys:
            if kind(k) != kd:
                continue
            fa, fb, fg = norm(A, k, F_), norm(B, k, F_), norm(G, k, F_)
            f = fa + fb
            ac = A["lin"][k][act] + B["lin"][k][act]
            eps = 1e-3 * f.mean()
            lg = ((f / 2 + eps) / (fg * f.mean() * 0.5 / fg.mean() + eps)).log2()
            ln = ((fa + eps) / (fb * fa.mean() / fb.mean() + eps)).log2()
            rows.append([share(f, .01), share(f, .1), sp(fa, fb), sp(f, fg), sp(ac, f),
                         float((lg < -2).float().mean()), float((lg > 2).float().mean()), float((ln.abs() > 2).float().mean())])
        r = torch.tensor(rows).mean(0).tolist()
        print(f"{kd:28s} {unit:>6s} {r[0]:6.3f} {r[1]:7.3f} {r[2]:6.3f} {r[3]:9.3f} {r[4]:6.3f} {r[5]:12.3f} {r[6]:12.3f} {r[7]:9.3f}")

print("\n== Fisher mass by layer and tensor (share of the total, A+B)")
tot = sum(float(norm(A, k, "F_row").sum() + norm(B, k, "F_row").sum()) for k in keys)
by = {}
for k in keys:
    li, kd = k.split(".", 1)
    v = float(norm(A, k, "F_row").sum() + norm(B, k, "F_row").sum()) / tot
    by[kd] = by.get(kd, 0) + v
    by[f"layer{int(li):02d}"] = by.get(f"layer{int(li):02d}", 0) + v
for k_, v in sorted(by.items(), key=lambda t: -t[1]):
    print(f"  {k_:28s} {v:.4f}")

# ------------------------------------------------------------------ 3
if args.channels:
    print("\n== cross-layer channels: do math-selective MLP neurons feed math-selective neurons?")
    print("   r = correlation of neuron selectivity in L with connection-weighted selectivity in L+1; p from 200 permutations")
    torch.set_num_threads(int(os.environ.get("THREADS", 8)))

    def sel(L):
        k = f"{L}.mlp.down_proj"
        m = norm(A, k, "in2").clamp(min=0) + norm(B, k, "in2")
        g = norm(G, k, "in2")
        return ((m / m.mean()) + 1e-3).log2() - ((g / g.mean()) + 1e-3).log2()

    for L in (2, 6, 10, 14, 18, 22, 26, 29):
        down, gate = load(f"{L}.mlp.down_proj"), load(f"{L + 1}.mlp.gate_proj")
        C = (gate @ down).pow(2)                # rows: neurons of L+1, cols: neurons of L
        s0, s1 = sel(L), sel(L + 1)
        wsum = C.sum(0).clamp(min=1e-20)
        recv = (C.T @ s1) / wsum
        a = s0 - s0.mean()
        obs = float((a * (recv - recv.mean())).sum() / (a.norm() * (recv - recv.mean()).norm()))
        g = torch.Generator().manual_seed(L)
        null = []
        for _ in range(200):
            rr = (C.T @ s1[torch.randperm(len(s1), generator=g)]) / wsum
            rr -= rr.mean()
            null.append(float((a * rr).sum() / (a.norm() * rr.norm())))
        null = torch.tensor(null)
        top = s0.topk(len(s0) // 100).indices
        conc = (C[:, top].sum(1).sort(descending=True).values[:92].sum() / C[:, top].sum()).item()
        print(f"  L{L:2d}->L{L + 1:2d}  r={obs:+.3f}  null sd={null.std():.3f}  p={(null.abs() >= abs(obs)).float().mean():.3f}"
              f"  top1% selective neurons send {conc:.3f} of their weight to the top 1% receivers")
        del C, down, gate

# ------------------------------------------------------------------ 4
print("\n== predicted effect of reallocating bits at equal total rate (40% tier: 8-bit attention, 7-bit MLP)")
print("   KL ratio on held-out math B, < 1 is better; fitted on A; rows clamped to +-CLAMP bits")


def step_now(k, w):
    q = 63 if ".mlp." in f".{kind(k)}" else 127
    return w.abs().amax(1) / q


Fa, Fb, Fg, Ga, nrow, Dl, tag = [], [], [], [], [], [], []
act, sel_all = [], []
for k in keys:
    w = load(k)
    Dl.append(step_now(k, w).double())
    Fa.append(norm(A, k, "F_row").double()); Fb.append(norm(B, k, "F_row").double())
    Fg.append(norm(G, k, "F_row").double())
    # An MLP neuron's activation is its gated product (down_proj input); raw gate output is pre-activation.
    li_, leaf_ = k.split(".", 1)
    src = f"{li_}.mlp.down_proj" if leaf_ in ("mlp.gate_proj", "mlp.up_proj") else k
    a = A["lin"][src]["in2" if src != k else "out2"].double()
    act.append(a / a.mean())
    nrow.append(torch.full((w.shape[0],), float(w.shape[1]), dtype=torch.float64))
    tag.append(torch.full((w.shape[0],), float(len(tag)), dtype=torch.float64))
Dl, Fa, Fb, Fg, act, nrow, tag = map(torch.cat, (Dl, Fa, Fb, Fg, act, nrow, tag))
fl = 1e-3 * (Fa / nrow).median()


def score(F_eval, mult):
    return float((F_eval * (Dl * mult).pow(2)).sum())


def solve(imp, clamp):
    """Row multiplier m minimizing sum imp*(D*m)^2 subject to sum n*log m = 0 and |log2 m| <= clamp."""
    want = 0.5 * (nrow / (imp * Dl.pow(2)).clamp(min=1e-40)).log2()
    lo, hi = -40.0, 40.0
    for _ in range(80):
        mid = (lo + hi) / 2
        lm = (want + mid).clamp(-clamp, clamp)
        if float((nrow * lm).sum()) > 0:
            hi = mid
        else:
            lo = mid
    return 2.0 ** (want + (lo + hi) / 2).clamp(-clamp, clamp)


def per_tensor(imp):
    out = torch.zeros_like(imp)
    for t in tag.unique():
        m = tag == t
        out[m] = imp[m].sum() / nrow[m].sum() * nrow[m]
    return out


base_b, base_g = score(Fb, 1.0), score(Fg, 1.0)
print(f"   predicted KL/token now (independent noise, no GPTQ): math B {0.5 * base_b / 12:.5f}  generic {0.5 * base_g / 12:.5f}")
imp_A = Fa + fl * nrow
for clamp in (0.5, 1.0, 2.0):
    res = {}
    res["per-tensor Fisher (layer-level, TAQ-like)"] = solve(per_tensor(imp_A), clamp)
    res["per-row Fisher, math A"] = solve(imp_A, clamp)
    res["per-row Fisher, non-math (control)"] = solve(Fg + fl * nrow, clamp)
    res["per-row activation only"] = solve(act * nrow / nrow.mean(), clamp)
    res["selectivity only (math/non-math)"] = solve(((Fa + fl * nrow) / (Fg + fl * nrow)) * nrow / nrow.mean(), clamp)
    print(f"  clamp +-{clamp} bits")
    for n_, m in res.items():
        print(f"    {n_:44s} math B {score(Fb, m) / base_b:6.3f}   non-math {score(Fg, m) / base_g:6.3f}")
    print(f"    {'oracle per-row (fitted on B itself)':44s} math B {score(Fb, solve(Fb + fl * nrow, clamp)) / base_b:6.3f}")
print(f"\n   rows {len(Fa):,}, median row bits now cannot be read from this script; rate-neutrality assumes high resolution")
print("\n== embedding rows (tied, per-row Fisher)")
ea, eb, eg = A["emb_tied"], B["emb_tied"], G["emb_tied"]
f = ea + eb
print(f"   top 1% {share(f, .01):.4f}  top 10% {share(f, .1):.4f}  A~B {sp(ea, eb):.3f}  math~non-math {sp(f, eg):.3f}")
print(f"   head role share {float((A['emb_head'] + B['emb_head']).sum() / f.sum()):.3f}, input role share {float((A['emb_in'] + B['emb_in']).sum() / f.sum()):.3f}")
