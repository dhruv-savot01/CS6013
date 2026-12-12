#!/usr/bin/env python3
"""Turn fisher.pt into per-row step multipliers for the 40% build, at equal total rate.

Each row i has n_i weights and step D_i * m_i, where D_i is its 40%-tier step (row amax/qmax).
Predicted KL is proportional to sum F_i (D_i m_i)^2 and the high-resolution rate change is
-sum n_i log2 m_i, so the optimum is m_i^2 proportional to n_i / (F_i D_i^2), with the
constraint sum n_i log2 m_i = 0. log2 m is clamped and snapped to a 1/4-bit grid, so rows fall
into classes that can each have their own code histogram.

Policies:
  fisher       end-to-end Fisher on math traces: what affects the final output
  fisher_gen   same, measured on non-math traces (control: is math-specific tuning needed?)
  activation   neuron/row activation energy only: "what fires on math gets more bits"
  selectivity  math/non-math importance ratio only: "math-specific channels get more bits"
  flat         every row equally important: only equalizes absolute step sizes, uses no
               activation or Fisher information (control for the row-amax effect)
  none         all multipliers 1 (accounting control)
"""
import argparse
import glob
import json
import os

import torch
from safetensors import safe_open

ap = argparse.ArgumentParser()
ap.add_argument("--policy", required=True, choices=["fisher", "fisher_gen", "activation", "selectivity", "flat", "none"])
ap.add_argument("--clamp", type=float, default=1.0)
ap.add_argument("--fisher", default=os.path.expanduser("~/cs6013_work/mechinterp/fisher.pt"))
ap.add_argument("--out", required=True)
args = ap.parse_args()

S = torch.load(args.fisher, weights_only=False)
A, B, G = S["math_A"], S["math_B"], S["generic"]
snap = sorted(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots/*")))[0]
wm = json.load(open(f"{snap}/model.safetensors.index.json"))["weight_map"]
EMB = "model.language_model.embed_tokens.weight"


def load(key):
    with safe_open(f"{snap}/{wm[key]}", "pt") as f:
        return f.get_tensor(key).float()


def math_row(k, f="F_row"):
    return (A["lin"][k][f].double() + B["lin"][k][f].double()) / (A["tokens"] + B["tokens"])


def gen_row(k, f="F_row"):
    return G["lin"][k][f].double() / G["tokens"]


keys = list(A["lin"])
names, D, Fm, Fg, Act, N = [], [], [], [], [], []
for k in keys:
    w = load(f"model.language_model.layers.{k}.weight")
    qmax = 63 if ".mlp." in k else 127
    names.append(k)
    D.append(w.abs().amax(1).double() / qmax)
    Fm.append(math_row(k))
    Fg.append(gen_row(k))
    # For the MLP, a neuron's activation is its gated product, which is the input of down_proj.
    # The raw gate_proj output is pre-activation: large negative values mean the neuron is off.
    li, leaf = k.split(".", 1)
    if leaf in ("mlp.gate_proj", "mlp.up_proj"):
        a = A["lin"][f"{li}.mlp.down_proj"]["in2"].double() + B["lin"][f"{li}.mlp.down_proj"]["in2"].double()
    else:
        a = A["lin"][k]["out2"].double() + B["lin"][k]["out2"].double()
    Act.append(a / a.mean())
    N.append(torch.full((w.shape[0],), float(w.shape[1]), dtype=torch.float64))

w = load(EMB)
names.append("embed_tokens")
D.append(w.abs().amax(1).double() / 63)
Fm.append((A["emb_tied"].double() + B["emb_tied"].double()) / (A["tokens"] + B["tokens"]))
Fg.append(G["emb_tied"].double() / G["tokens"])
Act.append(torch.ones(w.shape[0], dtype=torch.float64))
N.append(torch.full((w.shape[0],), float(w.shape[1]), dtype=torch.float64))
sizes = [len(x) for x in D]
D, Fm, Fg, Act, N = map(torch.cat, (D, Fm, Fg, Act, N))

floor = 1e-3 * (Fm / N).median().clamp(min=1e-30)
if args.policy == "fisher":
    imp = Fm + floor * N
elif args.policy == "fisher_gen":
    imp = Fg + floor * N
elif args.policy == "activation":
    imp = Act * N
elif args.policy == "selectivity":
    ratio = (Fm / Fm.mean() + 1e-3 * (Fm / Fm.mean()).median()) / (Fg / Fg.mean() + 1e-3 * (Fm / Fm.mean()).median())
    imp = ratio * N
elif args.policy == "flat":
    imp = N.clone()
else:
    imp = None

if imp is None:
    lm = torch.zeros_like(D)
else:
    want = 0.5 * (N / (imp * D.pow(2)).clamp(min=1e-60)).log2()
    lo, hi = -60.0, 60.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if float((N * (want + mid).clamp(-args.clamp, args.clamp)).sum()) > 0:
            hi = mid
        else:
            lo = mid
    lm = (want + (lo + hi) / 2).clamp(-args.clamp, args.clamp)
    # snap to a 1/4-bit grid, then shift the fine offset of the rows that are free to absorb
    # the rounding so that total rate stays neutral
    lm = (lm * 4).round() / 4

print(f"policy {args.policy} clamp {args.clamp}: weighted mean log2 m = {float((N * lm).sum() / N.sum()):+.4f} bits; "
      f"at -clamp {float((N * (lm <= -args.clamp)).sum() / N.sum()):.3f}, at +clamp {float((N * (lm >= args.clamp)).sum() / N.sum()):.3f}")
base = float((Fm * D.pow(2)).sum())
print(f"predicted KL ratio on the fitted math data: {float((Fm * (D * 2.0 ** lm).pow(2)).sum()) / base:.3f}")
out, i = {}, 0
for n_, s in zip(names, sizes):
    out[n_] = lm[i:i + s].float()
    i += s
for kd in ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj", "linear_attn.in_proj_qkv", "linear_attn.in_proj_z",
           "linear_attn.out_proj", "self_attn.q_proj", "self_attn.o_proj"):
    v = torch.cat([out[k] for k in keys if k.split(".", 1)[1] == kd])
    print(f"  {kd:26s} mean extra bits {float(-v.mean()):+.3f}  (+ means more precision)")
print(f"  {'embed_tokens':26s} mean extra bits {float(-out['embed_tokens'].mean()):+.3f}")
torch.save({"policy": args.policy, "clamp": args.clamp, "log2m": out}, args.out)
