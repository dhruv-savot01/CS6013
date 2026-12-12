#!/usr/bin/env python3
"""Does CLAQ (Wang et al., arXiv:2405.17233) help on Qwen3.5-4B?

The authors' code is not public (github.com/fayuge/CLAQ returns 404), so this is a reimplementation
from the paper's text. Read-only with respect to the frozen submissions.

Part A: is the paper's premise true here? Column outlier statistics on every 2-D text matrix.
Part B: rate/distortion on real tensors with cached Hessians. Error is tr(E H E^T)/tr(W H W^T) on a
held-out Hessian (research20/hess_eval); GPTQ uses a different one (research20/hess). AIME is not used.

Rates are all-in and differ from the paper's labels, which leave out some costs:
  label  mean column bits + 16 * reserved fraction (what the paper's "2.12" appears to count)
  real   fixed-length codes + per-column bf16 codebook + reserved values + position mask entropy
  ec     same as real, with order-0 entropy-coded codes in place of fixed-length codes

Interpretations where the paper is silent or ambiguous:
  - "mean of W" in Eq. 3 is taken as mean |W| (the signed mean is about 0).
  - K-means runs on the error-compensated column, in GPTQ's column order.
  - Reserved outliers keep their error-compensated value at 16 bits.
  - 3.12/3.24 use B={3,4}; the paper gives B={3,4} as an example but no exact fusion split.
"""
import json
import math
import os
import random
import sys
import time

import torch

ROOT = os.path.expanduser("~/cs6013_work")
sys.path.insert(0, f"{ROOT}/research20")
import qlib as Q  # noqa: E402

OUT = f"{ROOT}/claq"
STATS = f"{OUT}/stats.jsonl"
BENCH = f"{OUT}/bench.jsonl"
dev = "cuda"
HESS_FIT = Q.HESS
HESS_EVAL = f"{ROOT}/research20/hess_eval"
SEP = (3.0, 5.0, 7.0, 13.0)
TENSORS = os.environ.get("CLAQ_TENSORS", ",".join([
    "layers.14.mlp.gate_proj", "layers.14.mlp.up_proj", "layers.14.mlp.down_proj",
    "layers.14.linear_attn.in_proj_qkv", "layers.15.self_attn.q_proj", "layers.15.self_attn.o_proj",
    "layers.30.mlp.gate_proj", "layers.30.mlp.down_proj"])).split(",")
RATES = (1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 3.5, 4.0, 4.5)
LUT_MAX = 3.25
OR_TOP_SHARE = 0.28  # Appendix C, Setting 2
OR_TOP_COLS = 0.10


def h2(p):
    if p <= 0 or p >= 1:
        return 0.0
    return -(p * math.log2(p) + (1 - p) * math.log2(1 - p))


def hist_entropy(c):
    c = c.double()
    p = c[c > 0] / c.sum()
    return float(-(p * p.log2()).sum())


def code_entropy(codes):
    return hist_entropy(torch.bincount((codes.long().flatten() + 128).clamp(0, 255), minlength=256))


def outlier_ratio(W, S):
    return (W.abs() > W.abs().mean() * S).float().mean(0)


def rank(x):
    r = torch.zeros_like(x, dtype=torch.float64)
    r[x.argsort()] = torch.arange(x.numel(), device=x.device, dtype=torch.float64)
    return r


def spearman(a, b):
    ra, rb = rank(a + 1e-12 * torch.rand_like(a)), rank(b)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    return float((ra * rb).sum() / (ra.norm() * rb.norm()).clamp(min=1e-12))


@torch.no_grad()
def part_a():
    """Column outlier statistics for every 2-D text matrix."""
    wm = json.load(open(Q.SNAP + "model.safetensors.index.json"))["weight_map"]
    names = sorted(k[len(Q.PFX):-len(".weight")] for k in wm
                   if k.startswith(Q.PFX + "layers.") and k.endswith(".weight"))
    done = set()
    if os.path.exists(STATS):
        done = {json.loads(line)["tensor"] for line in open(STATS)}
    with open(STATS, "a") as f:
        for name in names:
            if name in done:
                continue
            W = Q.load(name)
            if W.dim() != 2 or min(W.shape) < 64:
                continue
            W = W.to(dev)
            A = W.abs()
            sig = W.pow(2).mean().sqrt()
            rec = dict(tensor=name, shape=list(W.shape), mean_abs=float(A.mean()), rms=float(sig),
                       max_over_mean=float(A.max() / A.mean()),
                       kurtosis=float(W.pow(4).mean() / sig.pow(4)))
            for S in SEP:
                R = outlier_ratio(W, S)
                tot = R.sum()
                k = max(1, W.shape[1] // 10)
                rec[f"S{S:g}"] = dict(rate=float(R.mean()), zero_cols=float((R == 0).float().mean()),
                                      top10_share=float(R.topk(k).values.sum() / tot) if tot > 0 else None)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            del W, A
    print(f"[{time.time() - T0:.0f}s] part A done", flush=True)


class Ctx:
    """One coordinate system (identity or rotated) with its GPTQ factor and held-out Hessian."""

    def __init__(self, W, Hfit, Heval, R=None):
        if R is not None:
            W, Hfit, Heval = W @ R.T, R @ Hfit @ R.T, R @ Heval @ R.T
        self.W, self.Heval = W, Heval
        self.denom = ((W @ Heval) * W).sum()
        H = Hfit.double().clone()
        dead = torch.diag(H) == 0
        H[dead, dead] = 1
        H += 0.01 * torch.diag(H).mean() * torch.eye(H.shape[0], device=dev, dtype=H.dtype)
        self.U = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True).float()
        self.d = 1 / torch.diag(self.U).double().pow(2)  # cost per unit squared error in LDLQ order
        self.Hdiag = torch.diag(H)

    def hw(self, Wh):
        E = self.W - Wh
        return float(((E @ self.Heval) * E).sum() / self.denom), float(E.norm() / self.W.norm())


@torch.no_grad()
def ldlq(W, U, qcol, ob=128):
    W = W.clone()
    n = W.shape[1]
    out = torch.zeros_like(W)
    for j1 in range(0, n, ob):
        j2 = min(j1 + ob, n)
        errs = torch.zeros(W.shape[0], j2 - j1, device=W.device)
        for j in range(j1, j2):
            x = W[:, j]
            q = qcol(x, j)
            out[:, j] = q
            e = (x - q) / U[j, j]
            errs[:, j - j1] = e
            if j + 1 < j2:
                W[:, j + 1:j2] -= e[:, None] * U[j, j + 1:j2][None, :]
        if j2 < n:
            W[:, j2:] -= errs @ U[j1:j2, j2:]
    return out


def row_rms(W):
    return W.pow(2).mean(1).sqrt().clamp(min=1e-12)


@torch.no_grad()
def solve_alpha(y, h_target):
    y = y.flatten()
    if y.numel() > 4_000_000:
        y = y[:: y.numel() // 4_000_000]
    lo, hi = 0.02, 8.0
    for _ in range(18):
        mid = math.sqrt(lo * hi)
        if code_entropy(torch.round(y / mid).clamp(-127, 127)) > h_target:
            lo = mid
        else:
            hi = mid
    return math.sqrt(lo * hi)


@torch.no_grad()
def ecsq_run(c, rate, lut=False, gains=None):
    """Our pipeline's scalar stage: row-RMS step, optional per-tensor centroid LUT, optional column gains."""
    W, U = c.W, c.U
    R, C = W.shape
    rms = row_rms(W)
    g = gains if gains is not None else torch.ones(C, device=dev)
    y = W / (rms[:, None] * g[None, :])
    side = 16 / C + (16 / R if gains is not None else 0)
    h_target = rate - side
    alpha = solve_alpha(y, h_target)
    for _ in range(2):
        tab = torch.arange(256, device=dev, dtype=torch.float32) - 128
        if lut:
            z = y.flatten()
            z = z[:: max(1, z.numel() // 4_000_000)] / alpha
            k = torch.round(z).clamp(-127, 127).long() + 128
            s = torch.zeros(256, device=dev, dtype=torch.float64).index_add_(0, k, z.double())
            n = torch.bincount(k, minlength=256).double()
            ok = n >= 16
            tab[ok] = (s[ok] / n[ok]).float()
        step = alpha * rms
        codes = torch.zeros(R, C, dtype=torch.int8, device=dev)

        def qcol(x, j):
            sj = step * g[j]
            k = torch.round(x / sj).clamp(-127, 127)
            codes[:, j] = k.to(torch.int8)
            return tab[k.long() + 128] * sj

        Wh = ldlq(W, U, qcol)
        h = code_entropy(codes)
        alpha *= 2 ** (h - h_target)  # GPTQ inflates entropy at low rate; one correction
    return Wh, h + side, dict(H_codes=h)


def km1d(xs, K, iters=15):
    """Lloyd on a sorted 1-D sample, quantile start. Returns centroids rounded to bf16."""
    n = xs.numel()
    pos = ((torch.arange(K, device=xs.device) * 2 + 1) * n // (2 * K)).clamp(max=n - 1)
    c = xs[pos].clone()
    cs = torch.cat([torch.zeros(1, device=xs.device, dtype=torch.float64), xs.double().cumsum(0)])
    zero = torch.zeros(1, dtype=torch.long, device=xs.device)
    full = torch.full((1,), n, dtype=torch.long, device=xs.device)
    for _ in range(iters):
        idx = torch.searchsorted(xs, (c[:-1] + c[1:]) / 2)
        lo, hi = torch.cat([zero, idx]), torch.cat([idx, full])
        cnt = hi - lo
        new = ((cs[hi] - cs[lo]) / cnt.clamp(min=1)).float()
        c = torch.where(cnt > 0, new, c)
    return c.to(torch.bfloat16).float()


@torch.no_grad()
def claq_run(c, bits, rside, rowscale=False):
    """Per-column K-means + GPTQ. bits: per-column width. rside: outliers kept per side per column."""
    W, U = c.W, c.U
    R, C = W.shape
    rms = row_rms(W) if rowscale else None
    bl = bits.tolist()
    rl = rside.tolist()
    hist = {b: torch.zeros(1 << b, device=dev, dtype=torch.float64) for b in set(bl)}

    def qcol(x, j):
        b, r = bl[j], rl[j]
        K = 1 << b
        y = x / rms if rowscale else x
        xs, order = y.sort()
        core = xs[r:R - r] if r else xs
        cen = km1d(core, K)
        bnd = (cen[:-1] + cen[1:]) / 2
        idx = torch.searchsorted(core, bnd)
        n = core.numel()
        edges = torch.cat([torch.zeros(1, dtype=torch.long, device=dev), idx,
                           torch.full((1,), n, dtype=torch.long, device=dev)])
        hist[b] += (edges[1:] - edges[:-1]).double()
        q = cen[torch.bucketize(y, bnd)]
        if r:
            keep = torch.cat([order[:r], order[-r:]])
            q[keep] = y[keep].to(torch.bfloat16).float()
        return q * rms if rowscale else q

    Wh = ldlq(W, U, qcol)
    numel = R * C
    nres = 2 * rside
    fixed = float(((R - nres) * bits).sum())
    ec = sum(float(h.sum()) * hist_entropy(h) for h in hist.values())
    side = float((2.0 ** bits.double()).sum()) * 16 + float(nres.sum()) * 16
    side += sum(R * h2(v / R) for v in nres.tolist())
    side += C * h2(float((bits == bits.max()).float().mean()))
    if rowscale:
        side += R * 16
    info = dict(label=float(bits.double().mean()) + 16 * float(nres.sum()) / numel,
                bpw_ec=(ec + side) / numel, res_frac=float(nres.sum()) / numel)
    return Wh, (fixed + side) / numel, info


def col_order(kind, c, Wid):
    C = Wid.shape[1]
    g = torch.Generator(device="cpu").manual_seed(0)
    noise = torch.rand(C, generator=g).to(dev).double()
    if kind == "rand":
        return noise.argsort(descending=True)
    if kind == "dj":
        return c.d.argsort(descending=True)
    S = float(kind[1:])
    # Columns tied at the same ratio are ordered at random, not by position.
    return (outlier_ratio(Wid, S).double() + noise * 1e-9).argsort(descending=True)


def plan(order, R, C, lo, hi, frac, or_bits):
    bits = torch.full((C,), lo, dtype=torch.long, device=dev)
    if frac > 0:
        bits[order[: round(frac * C)]] = hi
    rside = torch.zeros(C, dtype=torch.long, device=dev)
    if or_bits > 0:
        total = or_bits / 16 * R * C
        ntop = round(OR_TOP_COLS * C)
        rside[order[:ntop]] = round(total * OR_TOP_SHARE / ntop / 2)
        rside[order[ntop:]] = round(total * (1 - OR_TOP_SHARE) / (C - ntop) / 2)
    return bits, rside


def col_gains(c):
    """High-resolution optimum for LDLQ: step^2 * d_j constant across columns, capped at +-1 bit."""
    g = (c.d / c.d.log().mean().exp()).pow(-0.5).float().clamp(0.5, 2.0)
    return g / g.log().mean().exp()


def load_h(name, d):
    Q.HESS = d
    h = Q.hess_for(name)
    Q.HESS = HESS_FIT
    if h is None:
        raise SystemExit(f"no Hessian for {name} in {d}")
    return h.to(dev).float()


def part_b():
    done = set()
    if os.path.exists(BENCH):
        done = {(r["tensor"], r["arm"]) for r in map(json.loads, open(BENCH))}
    with open(BENCH, "a") as f:
        for name in TENSORS:
            W = Q.load(name).to(dev)
            R_, C = W.shape
            Hf, He = load_h(name, HESS_FIT), load_h(name, HESS_EVAL)
            cid = Ctx(W, Hf, He)
            rot = Q.rht_matrix(C).to(dev)
            crt = Ctx(W, Hf, He, rot)
            del rot

            def rec(arm, ctx, fn):
                if (name, arm) in done:
                    return
                t = time.time()
                Wh, bpw, info = fn()
                hw, rel = ctx.hw(Wh)
                r = dict(tensor=name, arm=arm, bpw=bpw, hw=hw, relerr=rel, sec=time.time() - t, **info)
                f.write(json.dumps(r) + "\n")
                f.flush()
                print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)

            # Sensitivity check: do the paper's outlier columns line up with what GPTQ's cost says matters?
            if (name, "corr") not in done:
                out = dict(tensor=name, arm="corr")
                for S in (5.0, 7.0, 13.0):
                    Rj = outlier_ratio(W, S).double()
                    out[f"nonzero_S{S:g}"] = float((Rj > 0).float().mean())
                    out[f"rho_d_S{S:g}"] = spearman(Rj, cid.d)
                    out[f"rho_Hjj_S{S:g}"] = spearman(Rj, cid.Hdiag)
                out["d_p95_over_p50"] = float(cid.d.quantile(0.95) / cid.d.median())
                f.write(json.dumps(out) + "\n")
                f.flush()
                print(json.dumps(out), flush=True)

            # Baselines: what the submissions already use.
            for r in RATES:
                rec(f"ecsq@{r}", cid, lambda r=r: ecsq_run(cid, r))
                rec(f"ecsq_rht@{r}", crt, lambda r=r: ecsq_run(crt, r))
                if r <= LUT_MAX:
                    rec(f"ecsq_lut_rht@{r}", crt, lambda r=r: ecsq_run(crt, r, lut=True))
            # CLAQ's column-adaptive idea carried into ECSQ, with fractional rather than 2-level precision.
            for r in (1.5, 2.25, 3.25):
                rec(f"ecsq_cw@{r}", cid, lambda r=r: ecsq_run(cid, r, gains=col_gains(cid)))
                rec(f"ecsq_cw_rht@{r}", crt, lambda r=r: ecsq_run(crt, r, gains=col_gains(crt)))

            # Single-precision K-means (paper section 3.1).
            for b in (1, 2, 3, 4):
                rec(f"km{b}", cid, lambda b=b: claq_run(cid, *plan(col_order("rand", cid, W), R_, C, b, b, 0, 0)))
            for b in (2, 3):
                rec(f"km{b}_rs", cid, lambda b=b: claq_run(cid, *plan(col_order("rand", cid, W), R_, C, b, b, 0, 0), rowscale=True))
                rec(f"km{b}_rht", crt, lambda b=b: claq_run(crt, *plan(col_order("rand", crt, W), R_, C, b, b, 0, 0)))

            # Adaptive precision alone, outlier reservation alone, then the paper's fusion settings.
            # Each runs with the paper's order (S=13), an adapted S, and two controls.
            for o in ("o13", "o5", "rand", "dj"):
                order = col_order(o, cid, W)
                rec(f"ap2.2/{o}", cid, lambda: claq_run(cid, *plan(order, R_, C, 2, 4, 0.10, 0)))
                rec(f"or2.13/{o}", cid, lambda: claq_run(cid, *plan(order, R_, C, 2, 2, 0, 0.13)))
                rec(f"f2.12/{o}", cid, lambda: claq_run(cid, *plan(order, R_, C, 2, 4, 0.025, 0.07)))
                rec(f"f2.24/{o}", cid, lambda: claq_run(cid, *plan(order, R_, C, 2, 4, 0.05, 0.13)))
                rec(f"f3.12/{o}", cid, lambda: claq_run(cid, *plan(order, R_, C, 3, 4, 0.05, 0.07)))
                rec(f"f3.24/{o}", cid, lambda: claq_run(cid, *plan(order, R_, C, 3, 4, 0.10, 0.13)))
                # Not in the paper: needed to compare at the 10% tier's 1.5 b/w.
                rec(f"mix1.5/{o}", cid, lambda: claq_run(cid, *plan(order, R_, C, 1, 2, 0.50, 0)))
            del W, Hf, He, cid, crt
            torch.cuda.empty_cache()
            print(f"[{time.time() - T0:.0f}s] {name} done", flush=True)


if __name__ == "__main__":
    T0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    random.seed(0)
    torch.manual_seed(0)
    with torch.no_grad():
        part_a()
        part_b()
