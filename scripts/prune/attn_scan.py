#!/usr/bin/env python3
"""Attention-head pruning study for the 10% tier (bf16 sensitivity + where the P75 build's error sits).

Qwen3.5-4B: 24 gated-DeltaNet layers (16 key heads x 128, 32 value heads x 128; key head j feeds value heads 2j,
2j+1 via repeat_interleave) and 8 full-attention layers (3, 7, ..., 31; 16 query heads x 256 with an output gate,
4 KV heads; query head h uses KV head h // 4). A head is removed exactly by zeroing its input columns of
out_proj / o_proj; its rows in the input projections are then dead and need not be stored.

Units and the params they free (hidden 2560):
  linear value head  : v rows 128 + z rows 128 + out cols 128 + a/b rows        ~0.98M
  linear key group   : q,k rows 256 + its 2 value heads                          ~2.62M
  full query head    : q_proj rows 512 (query + gate) + o_proj cols 256         ~1.97M
  full KV group      : k,v rows 512 + its 4 query heads                          ~9.18M

Parts (KL on held-out bf16 thinking-trace tokens, same data as scripts/tenpct/kl_eval.py):
  A  ceiling: KL of the P75 10% build with one weight group put back to bf16 (where the error sits);
  B  single-unit ablation KL of every linear value head and full query head (bf16);
  C  uniform per-layer pruning at several kept fractions, units ranked by B within a layer, with and without a
     least-squares refit of out_proj/o_proj on the kept inputs (W' = W H[:,S] H[S,S]^-1, as the MLP down refit);
     plus 25% MLP neuron pruning with refit (act score) at bf16 as the reference point.

    python scripts/prune/attn_scan.py --student ~/cs6013_work/nl/t10_P75_act_hf --out ~/cs6013_work/prune/attn_scan.json
"""
import argparse
import json
import os
import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

ap = argparse.ArgumentParser()
ap.add_argument("--student", default="")
ap.add_argument("--n", type=int, default=8, help="eval sequences for parts A and C")
ap.add_argument("--n_single", type=int, default=4, help="eval sequences for single-unit ablations (part B)")
ap.add_argument("--n_calib", type=int, default=16, help="calibration sequences for the refit Grams")
ap.add_argument("--seqlen", type=int, default=2048)
ap.add_argument("--offset", type=int, default=1_000_000)
ap.add_argument("--out", required=True)
ap.add_argument("--only-mlp-ref", action="store_true", help="skip parts A-C, run only the MLP 25%% reference")
a = ap.parse_args()

all_ids = torch.load(os.path.expanduser("~/cs6013_work/calib/thinking_traces.pt"))["ids"].long()
ids = all_ids[a.offset:a.offset + a.n * a.seqlen].reshape(a.n, a.seqlen)
cal = all_ids[:a.n_calib * a.seqlen].reshape(a.n_calib, a.seqlen)  # calibration region (offset 0), disjoint
dev = "cuda"
T = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-4B", dtype=torch.bfloat16).to(dev).eval()
layers = T.model.layers
LIN = [i for i, l in enumerate(layers) if hasattr(l, "linear_attn")]
FULL = [i for i, l in enumerate(layers) if hasattr(l, "self_attn")]
res = {"lin_layers": LIN, "full_layers": FULL, "tokens": a.n * (a.seqlen - 1)}
t0 = time.time()


def log(msg):
    print(f"[attn {time.time() - t0:6.0f}s] {msg}", flush=True)


def oproj(li):
    l = layers[li]
    return l.linear_attn.out_proj if li in LIN else l.self_attn.o_proj


with torch.inference_mode():
    REF = [T.model(input_ids=ids[i:i + 1].to(dev)).last_hidden_state[0, :-1] for i in range(a.n)]


def kl_of(M, n=None):
    n = n or a.n
    tot, cnt = 0.0, 0
    with torch.inference_mode():
        for i in range(n):
            hs = M.model(input_ids=ids[i:i + 1].to(dev)).last_hidden_state[0, :-1]
            for c in range(0, hs.shape[0], 512):
                lt = F.log_softmax(T.lm_head(REF[i][c:c + 512]).float(), -1)
                ls = F.log_softmax(M.lm_head(hs[c:c + 512]).float(), -1)
                tot += float((lt.exp() * (lt - ls)).sum())
                cnt += lt.shape[0]
    return tot / cnt


# ---------------- A: error ceiling of the P75 build ----------------
if a.student and not a.only_mlp_ref:
    S = AutoModelForCausalLM.from_pretrained(a.student, dtype=torch.bfloat16).to(dev).eval()
    tp = dict(T.named_parameters())
    groups = {
        "linear_attn": lambda n: ".linear_attn." in n,
        "full_attn": lambda n: ".self_attn." in n,
        "attn_all": lambda n: ".linear_attn." in n or ".self_attn." in n,
        "mlp": lambda n: ".mlp." in n,
        "embed": lambda n: "embed_tokens" in n,
    }
    A = {"student": a.student, "base": kl_of(S)}
    log(f"A base KL {A['base']:.4f}")
    for g, f in groups.items():
        sp = {n: p for n, p in S.named_parameters() if f(n)}
        bak = {n: p.detach().cpu().clone() for n, p in sp.items()}
        with torch.no_grad():
            for n, p in sp.items():
                p.copy_(tp[n])
        A[g] = kl_of(S)
        log(f"A {g} -> bf16: KL {A[g]:.4f}")
        with torch.no_grad():
            for n, p in sp.items():
                p.copy_(bak[n].to(dev))
    res["A"] = A
    del S
    torch.cuda.empty_cache()
    json.dump(res, open(a.out, "w"), indent=1)

# ---------------- masks on out_proj / o_proj inputs ----------------
MASK = {}  # li -> (4096,) bf16 mask on the out_proj input


def pre_hook(li):
    def hook(_m, args):
        m = MASK.get(li)
        if m is None:
            return None
        return (args[0] * m,) + tuple(args[1:])
    return hook


for li in range(len(layers)):
    oproj(li).register_forward_pre_hook(pre_hook(li))
VD = 128  # linear value head dim
QD = 256  # full query head dim (o_proj input slice)


def head_mask(li, drop):
    width = VD if li in LIN else QD
    m = torch.ones(oproj(li).in_features, device=dev, dtype=torch.bfloat16)
    for h in drop:
        m[h * width:(h + 1) * width] = 0
    return m


# ---------------- B: single-unit ablations ----------------
B = {}
for li in ([] if a.only_mlp_ref else LIN + FULL):
    nh = 32 if li in LIN else 16
    B[li] = []
    for h in range(nh):
        MASK[li] = head_mask(li, [h])
        B[li].append(kl_of(T, a.n_single))
    MASK.pop(li)
    log(f"B L{li:2d} ({'lin' if li in LIN else 'full'}): min {min(B[li]):.5f} med "
        f"{sorted(B[li])[nh // 2]:.5f} max {max(B[li]):.5f}")
res["B"] = {str(k): v for k, v in B.items()}
json.dump(res, open(a.out, "w"), indent=1)

# ---------------- Grams of out_proj / o_proj / down_proj inputs (calibration region) ----------------
H, HD = {}, {}


def gram_hook(store, li):
    def hook(_m, args):
        x = args[0].reshape(-1, args[0].shape[-1]).float()
        store[li] = store.get(li, 0) + x.T @ x
    return hook


hs = [oproj(li).register_forward_pre_hook(gram_hook(H, li)) for li in range(len(layers))]
hs += [layers[li].mlp.down_proj.register_forward_pre_hook(gram_hook(HD, li)) for li in range(len(layers))]
with torch.inference_mode():
    for i in range(a.n_calib):
        T.model(input_ids=cal[i:i + 1].to(dev))
for h in hs:
    h.remove()
log("Grams collected")


def refit(W, Hm, keep_idx):
    """W' (zeros on dropped columns) minimizing ||W x - W' x||^2 under E[x x^T] = Hm with x restricted to keep_idx."""
    Hs = Hm[keep_idx][:, keep_idx]
    damp = 1e-2 * Hs.diagonal().mean()
    sol = torch.linalg.solve(Hs + damp * torch.eye(len(keep_idx), device=dev),
                             (W.float() @ Hm[:, keep_idx]).T)  # (k, out) = W'^T on the kept columns
    Wn = torch.zeros_like(W)
    Wn[:, keep_idx] = sol.T.to(W.dtype)
    return Wn


def apply_prune(spec, do_refit):
    """spec: li -> list of dropped heads. Returns backups for restore."""
    bak = {}
    for li, drop in spec.items():
        if not drop:
            continue
        m = head_mask(li, drop)
        if do_refit:
            lin = oproj(li)
            bak[li] = lin.weight.detach().clone()
            keep_idx = torch.nonzero(m > 0).flatten()
            with torch.no_grad():
                lin.weight.copy_(refit(lin.weight.data, H[li], keep_idx))
        MASK[li] = m
    return bak


def restore(bak):
    MASK.clear()
    with torch.no_grad():
        for li, w in bak.items():
            oproj(li).weight.copy_(w)


def lowest(li, k, group=1):
    """k lowest-damage units in layer li; group=2 for linear key groups (value heads 2j, 2j+1), 4 for full KV."""
    s = B[li]
    if group == 1:
        return sorted(range(len(s)), key=s.__getitem__)[:k]
    g = [sum(s[j * group:(j + 1) * group]) for j in range(len(s) // group)]
    return [j * group + t for j in sorted(range(len(g)), key=g.__getitem__)[:k] for t in range(group)]


C = []


def run(name, spec, do_refit):
    bak = apply_prune(spec, do_refit)
    kl = kl_of(T)
    restore(bak)
    C.append({"arm": name, "refit": do_refit, "kl": kl})
    log(f"C {name:34s} refit={int(do_refit)}: KL {kl:.4f}")
    res["C"] = C
    json.dump(res, open(a.out, "w"), indent=1)


prunable = [li for li in LIN + FULL if li not in (0, 1)]  # layers 0-1 kept whole, as in the MLP pruning
for keep in (() if a.only_mlp_ref else (0.875, 0.75, 0.625, 0.5)):
    for rf in (False, True):
        lin = {li: lowest(li, round(32 * (1 - keep))) for li in prunable if li in LIN}
        full = {li: lowest(li, round(16 * (1 - keep))) for li in prunable if li in FULL}
        run(f"lin vheads keep {keep}", lin, rf)
        run(f"full qheads keep {keep}", full, rf)
        run(f"both keep {keep}", {**lin, **full}, rf)
for rf in (() if a.only_mlp_ref else (False, True)):
    run("lin keygroups keep 0.75", {li: lowest(li, 4, 2) for li in prunable if li in LIN}, rf)
    run("full kvgroups keep 0.75", {li: lowest(li, 1, 4) for li in prunable if li in FULL}, rf)
    # random control at 0.75 (same seed for both), shows whether the ranking matters
    g = torch.Generator().manual_seed(0)
    rnd = {li: torch.randperm(32 if li in LIN else 16, generator=g)[:8 if li in LIN else 4].tolist() for li in prunable}
    run("both random keep 0.75", rnd, rf)

# reference: 25% MLP neuron pruning with down refit, act score E[a^2] ||W_down col||^2, layers 2-31, at bf16
if a.only_mlp_ref and os.path.exists(a.out):
    res = json.load(open(a.out))
    C = res.get("C", [])
bak = {}
for li in range(2, len(layers)):
    dp = layers[li].mlp.down_proj
    with torch.no_grad():
        score = HD[li].diagonal() * dp.weight.detach().float().pow(2).sum(0)
        keep_idx = torch.sort(torch.topk(score, int(0.75 * dp.in_features) // 128 * 128).indices).values
    bak[li] = dp.weight.detach().clone()
    with torch.no_grad():
        dp.weight.copy_(refit(dp.weight.data, HD[li], keep_idx))
kl = kl_of(T)
C.append({"arm": "mlp neurons keep 0.75 (act)", "refit": True, "kl": kl})
log(f"C mlp neurons keep 0.75 (act) refit=1: KL {kl:.4f}")
res["C"] = C
json.dump(res, open(a.out, "w"), indent=1)
log(f"-> {a.out}")
