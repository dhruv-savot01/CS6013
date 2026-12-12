#!/usr/bin/env python3
"""Two follow-ups to claq_bench.py.

1. Is the reimplementation sound? The paper reports CLAQ beating plain GPTQ at the same nominal bits, so
   K-means here should beat official-style GPTQ: fixed-rate, asymmetric, per-row min/max, no groups.
   The same-tensor comparison has to use the same rates, so both are shown with their true rates.
2. Why did column-level ECSQ steps help on layers.30.mlp.down_proj and hurt elsewhere? Measure more
   tensors, with error on both the fit Hessian and the held-out Hessian to expose any overfit.
"""
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(__file__))
import claq_bench as B  # noqa: E402
import qlib as Q  # noqa: E402

OUT = f"{B.OUT}/checks.jsonl"
dev = B.dev
MAIN = B.TENSORS
EXTRA = [f"layers.{i}.mlp.{n}_proj" for i in (0, 3, 14, 15, 30, 31) for n in ("down", "gate")]


@torch.no_grad()
def gptq_fixed(c, bits):
    W, U = c.W, c.U
    R, C = W.shape
    lo = torch.minimum(W.amin(1), torch.zeros(R, device=dev))
    hi = torch.maximum(W.amax(1), torch.zeros(R, device=dev))
    scale = (hi - lo).clamp(min=1e-12) / (2 ** bits - 1)
    zero = torch.round(-lo / scale)

    def qcol(x, j):
        k = (torch.round(x / scale) + zero).clamp(0, 2 ** bits - 1)
        return (k - zero) * scale

    return ldlq_out(W, U, qcol), bits + 32 / C, {}


def ldlq_out(W, U, qcol):
    return B.ldlq(W, U, qcol)


def hw_on(c, Wh, H):
    E = c.W - Wh
    return float(((E @ H) * E).sum() / ((c.W @ H) * c.W).sum())


def main():
    done = set()
    if os.path.exists(OUT):
        done = {(r["tensor"], r["arm"]) for r in map(json.loads, open(OUT))}
    with open(OUT, "a") as f:
        for name in dict.fromkeys(MAIN + EXTRA):
            W = Q.load(name).to(dev)
            R_, C = W.shape
            Hf, He = B.load_h(name, B.HESS_FIT), B.load_h(name, B.HESS_EVAL)
            c = B.Ctx(W, Hf, He)

            def rec(arm, fn):
                if (name, arm) in done:
                    return
                Wh, bpw, _ = fn()
                r = dict(tensor=name, arm=arm, bpw=bpw, hw=hw_on(c, Wh, He), hw_fit=hw_on(c, Wh, Hf))
                f.write(json.dumps(r) + "\n")
                f.flush()
                print(json.dumps(r), flush=True)

            if name in MAIN:
                order = B.col_order("rand", c, W)
                for b in (2, 3, 4):
                    rec(f"gptq{b}", lambda b=b: gptq_fixed(c, b))
                    rec(f"km{b}", lambda b=b: B.claq_run(c, *B.plan(order, R_, C, b, b, 0, 0)))
            for r in (1.5, 3.25):
                rec(f"ecsq@{r}", lambda r=r: B.ecsq_run(c, r))
                rec(f"cw@{r}", lambda r=r: B.ecsq_run(c, r, gains=B.col_gains(c)))
            if (name, "cdiag") not in done:
                dj = c.d
                rec2 = dict(tensor=name, arm="cdiag", am_over_gm=float(dj.mean() / dj.log().mean().exp()),
                            d_max_over_med=float(dj.max() / dj.median()),
                            col_rms_p5=float(W.pow(2).mean(0).sqrt().quantile(0.05) / W.pow(2).mean(0).sqrt().median()),
                            fit_eval_diag_rho=B.spearman(torch.diag(Hf).double(), torch.diag(He).double()))
                f.write(json.dumps(rec2) + "\n")
                f.flush()
                print(json.dumps(rec2), flush=True)
            del W, Hf, He, c
            torch.cuda.empty_cache()


if __name__ == "__main__":
    B.T0 = time.time()
    with torch.no_grad():
        main()
