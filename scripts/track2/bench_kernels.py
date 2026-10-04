#!/usr/bin/env python3
"""Track 2: do the 40% / 20% / 10% formats speed up the linear layers on CUDA?

Times Qwen3.5-4B's real linear shapes on one GPU in the weight formats each
tier would use if it were deployed with a fixed-width kernel, rather than
restored to dense bf16 (which is what the Track 1 submissions do, so they run
at bf16 speed):

  bf16      torch F.linear (cuBLAS), the baseline and the Track 1 runtime.
  w8a16     Marlin, uint8 channelwise (40% tier: 8-bit attn / 7-bit MLP codes
            in a byte container; entropy coding is undone at load).
  w4a16     Marlin, uint4 channelwise (20% tier: >= 99.7% of ECSQ codes fit
            4 bits; the rest would go to a sparse outlier side channel).
  lut2      Triton GEMV over 2-bit codes + 4-entry LUT + per-row scale
            (proxy for the 10% tier's 1.5-bit trellis / LUT codes; a real
            QTIP decoder reads 1.5 b/w, so this is a conservative stand-in).
  had128    online block-128 Hadamard on the activations (needed by the
            rotated 20%/10% formats, applied on input and output).
  lora8     unmerged rank-8 adapter (x A^T) B^T: a deployed 20%/10% model
            cannot fold the adapter into fixed-width codes.

Decode at batch M is memory-bound for small M: time ~ bytes of weights read.

    python scripts/track2/bench_kernels.py --out evaluation/results/track2_bench.json
"""

from __future__ import annotations

import argparse
import json

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

# (name, out_features N, in_features K, count per model)
SHAPES = [
    ("mlp.gate_proj", 9216, 2560, 32),
    ("mlp.up_proj", 9216, 2560, 32),
    ("mlp.down_proj", 2560, 9216, 32),
    ("linear_attn.in_proj_qkv", 8192, 2560, 24),
    ("linear_attn.in_proj_z", 4096, 2560, 24),
    ("linear_attn.out_proj", 2560, 4096, 24),
    ("self_attn.q_proj", 8192, 2560, 8),
    ("self_attn.k_proj", 1024, 2560, 8),
    ("self_attn.v_proj", 1024, 2560, 8),
    ("self_attn.o_proj", 2560, 4096, 8),
    ("lm_head", 248320, 2560, 1),
]


@triton.jit
def lut_gemv_kernel(x_ptr, w_ptr, lut_ptr, s_ptr, y_ptr, N, K,
                    BITS: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    PER: tl.constexpr = 32 // BITS
    WORDS: tl.constexpr = BLOCK_K // PER
    pid = tl.program_id(0)
    rn = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    kw = K // PER
    shifts = (tl.arange(0, PER) * BITS).to(tl.int32)
    for k0 in range(0, K, BLOCK_K):
        rw = k0 // PER + tl.arange(0, WORDS)
        words = tl.load(w_ptr + rn[:, None] * kw + rw[None, :], mask=rn[:, None] < N, other=0)
        codes = (words[:, :, None] >> shifts[None, None, :]) & ((1 << BITS) - 1)
        codes = tl.reshape(codes, (BLOCK_N, BLOCK_K))
        vals = tl.load(lut_ptr + codes)
        x = tl.load(x_ptr + k0 + tl.arange(0, BLOCK_K)).to(tl.float32)
        acc += tl.sum(vals * x[None, :], axis=1)
    s = tl.load(s_ptr + rn, mask=rn < N, other=0.0)
    tl.store(y_ptr + rn, (acc * s).to(tl.float16), mask=rn < N)


def pack_codes(codes: torch.Tensor, bits: int) -> torch.Tensor:
    n, k = codes.shape
    per = 32 // bits
    c = codes.to(torch.int64).view(n, k // per, per)
    sh = torch.arange(per, device=codes.device, dtype=torch.int64) * bits
    return ((c << sh).sum(-1) & 0xFFFFFFFF).to(torch.int64).to(torch.uint32).view(torch.int32)


def lut_gemv(x, packed, lut, scale, n, k, bits):
    y = torch.empty(n, device=x.device, dtype=torch.float16)
    BLOCK_N, BLOCK_K = 16, 256
    lut_gemv_kernel[(triton.cdiv(n, BLOCK_N),)](x, packed, lut, scale, y, n, k,
                                                BITS=bits, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)
    return y


def timeit(fn, iters=200, warm=25):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(iters):
        fn()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / iters * 1e3  # microseconds


def hadamard128(dev):
    h = torch.tensor([[1.0]], device=dev)
    while h.shape[0] < 128:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return (h / 128 ** 0.5).to(torch.float16)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--ms", default="1,8,32,128")
    args = ap.parse_args()
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.quantization.utils.marlin_utils import marlin_make_workspace_new
    from vllm.model_executor.layers.quantization.utils.marlin_utils_test import marlin_quantize
    from vllm.scalar_type import scalar_types

    dev = torch.device("cuda")
    torch.manual_seed(0)
    ms = [int(m) for m in args.ms.split(",")]
    H = hadamard128(dev)
    res = {"gpu": torch.cuda.get_device_name(0), "shapes": {}}
    ws = marlin_make_workspace_new(dev)

    # correctness check of the LUT kernel
    n, k = 512, 2560
    codes = torch.randint(0, 4, (n, k), device=dev)
    lut = torch.tensor([-1.5, -0.5, 0.5, 1.5], device=dev)
    sc = torch.rand(n, device=dev) + 0.5
    x = torch.randn(k, device=dev, dtype=torch.float16)
    ref = (lut[codes] * sc[:, None]).half() @ x
    got = lut_gemv(x, pack_codes(codes, 2), lut, sc, n, k, 2)
    err = ((got.float() - ref.float()).norm() / ref.float().norm()).item()
    print(f"[check] lut2 gemv rel err {err:.2e}", flush=True)
    assert err < 1e-2

    for name, n, k, cnt in SHAPES:
        w = (torch.randn(n, k, device=dev) * 0.02).half()
        row = {"N": n, "K": k, "count": cnt}
        q = {}
        for tag, qt in (("w8a16", scalar_types.uint8b128), ("w4a16", scalar_types.uint4b8)):
            _, qw, s = marlin_quantize(w.t().contiguous(), qt, -1)
            q[tag] = (qw, s, qt)
        codes = torch.randint(0, 4, (n, k), device=dev)
        packed2 = pack_codes(codes, 2)
        lut = torch.tensor([-1.5, -0.5, 0.5, 1.5], device=dev)
        sc = torch.rand(n, device=dev)
        A = (torch.randn(8, k, device=dev) * 0.01).half()
        B = (torch.randn(n, 8, device=dev) * 0.01).half()
        for m in ms:
            x = torch.randn(m, k, device=dev, dtype=torch.float16)
            t = {"bf16": timeit(lambda: F.linear(x, w))}
            for tag, (qw, s, qt) in q.items():
                t[tag] = timeit(lambda: ops.marlin_gemm(x, None, qw, None, s, None, None, None, ws, qt,
                                                        size_m=m, size_n=n, size_k=k))
            if m == 1:
                x1 = x[0].contiguous()
                t["lut2"] = timeit(lambda: lut_gemv(x1, packed2, lut, sc, n, k, 2))
            t["had128_in"] = timeit(lambda: (x.view(-1, 128) @ H).view(m, k))
            t["lora8"] = timeit(lambda: F.linear(F.linear(x, A), B))
            row[f"M{m}"] = t
            print(f"{name:26s} M={m:4d} " + " ".join(f"{a} {b:8.1f}us" for a, b in t.items()), flush=True)
        res["shapes"][name] = row
        del w, q
        torch.cuda.empty_cache()

    # per-token totals over the whole text model (all linears, times their count)
    tot = {}
    for m in ms:
        def s(key, only=None):
            return sum(r[f"M{m}"][key] * r["count"] for nm, r in res["shapes"].items()
                       if key in r[f"M{m}"] and (only is None or only(nm)))
        bf = s("bf16")
        row = {"bf16": bf, "w8a16 (40% tier)": s("w8a16"), "w4a16": s("w4a16"),
               "w4a16 + had128 in/out + lora8 (20% tier)": s("w4a16") + 2 * s("had128_in") + s("lora8")}
        if m == 1:
            row["lut2 + had128 in/out + lora8 (10% tier proxy)"] = s("lut2") + 2 * s("had128_in") + s("lora8")
            row["lut2 alone"] = s("lut2")
        tot[f"M{m}"] = {k2: {"us": v, "speedup_vs_bf16": bf / v} for k2, v in row.items()}
        print(f"\n== per-token linear-layer time, M={m}")
        for k2, v in row.items():
            print(f"   {k2:48s} {v/1e3:8.2f} ms   x{bf / v:5.2f}")
    res["model_totals"] = tot
    json.dump(res, open(args.out, "w"), indent=1)
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
