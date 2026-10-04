#!/usr/bin/env python3
"""Track 2, realistic version: all decoder linears + lm_head of Qwen3.5-4B,
each with its *own* weights (so nothing is served from L2), captured in one
CUDA graph per format (so per-kernel launch overhead disappears, as in vLLM's
graph-captured decode). Reports the per-token time of the linear stack.

Formats (what each tier would run with a fixed-width kernel):
  bf16          cuBLAS, = the Track 1 runtime of every tier after decompress
  40%           Marlin W8A16 channelwise everywhere
  20%           Marlin W4A16 (k/v at W8A16) + block-128 Hadamard on input and
                output of every linear + unmerged int8-equivalent rank-8 LoRA
  20% (no lora) the same without the adapter, to show its cost
  10%           2-bit LUT GEMV (Triton, tuned) for the trellis tensors (MLP,
                lin-attn qkv; a proxy for 1.5 b/w QTIP codes), W4A16 for the
                rest, Hadamard in/out, rank-16 LoRA. M=1 only (GEMV kernel).

    python scripts/track2/bench_graph.py --out evaluation/results/track2_graph.json
"""

from __future__ import annotations

import argparse
import json

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

LAYER_SHAPES = {  # name: (N, K)
    "gate": (9216, 2560), "up": (9216, 2560), "down": (2560, 9216),
    "qkv": (8192, 2560), "z": (4096, 2560), "out": (2560, 4096),
    "q": (8192, 2560), "k": (1024, 2560), "v": (1024, 2560), "o": (2560, 4096),
}
LIN_ATTN = ["qkv", "z", "out"]
FULL_ATTN = ["q", "k", "v", "o"]
MLP = ["gate", "up", "down"]
TRELLIS = {"gate", "up", "down", "qkv"}
N_LAYERS, FULL_EVERY = 32, 4  # layers 3, 7, ..., 31 are full attention


def model_linears():
    out = []
    for li in range(N_LAYERS):
        names = (FULL_ATTN if li % FULL_EVERY == FULL_EVERY - 1 else LIN_ATTN) + MLP
        out += [(f"L{li}.{n}", n, *LAYER_SHAPES[n]) for n in names]
    out.append(("lm_head", "lm_head", 248320, 2560))
    return out


@triton.autotune(
    configs=[triton.Config({"BLOCK_N": bn, "BLOCK_K": bk}, num_warps=w)
             for bn in (8, 16, 32) for bk in (256, 512) for w in (2, 4, 8)],
    key=["N", "K"])
@triton.jit
def lut2_gemv_kernel(x_ptr, w_ptr, s_ptr, y_ptr, N, K, l0, l1, l2, l3,
                     BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    WORDS: tl.constexpr = BLOCK_K // 16
    pid = tl.program_id(0)
    rn = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    kw = K // 16
    shifts = (tl.arange(0, 16) * 2).to(tl.int32)
    for k0 in range(0, K, BLOCK_K):
        rw = k0 // 16 + tl.arange(0, WORDS)
        words = tl.load(w_ptr + rn[:, None] * kw + rw[None, :], mask=rn[:, None] < N, other=0)
        c = (words[:, :, None] >> shifts[None, None, :]) & 3
        c = tl.reshape(c, (BLOCK_N, BLOCK_K))
        v = tl.where(c == 0, l0, tl.where(c == 1, l1, tl.where(c == 2, l2, l3)))
        x = tl.load(x_ptr + k0 + tl.arange(0, BLOCK_K)).to(tl.float32)
        acc += tl.sum(v * x[None, :], axis=1)
    s = tl.load(s_ptr + rn, mask=rn < N, other=0.0)
    tl.store(y_ptr + rn, (acc * s).to(tl.float16), mask=rn < N)


def lut2(x, packed, scale, y, n, k):
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_N"]),)
    lut2_gemv_kernel[grid](x, packed, scale, y, n, k, -1.5, -0.5, 0.5, 1.5)
    return y


def hadamard128(dev):
    h = torch.tensor([[1.0]], device=dev)
    while h.shape[0] < 128:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return (h / 128 ** 0.5).to(torch.float16)


def time_graph(fn, iters=50):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(iters):
        g.replay()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / iters  # ms


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.quantization.utils.marlin_utils import marlin_make_workspace_new
    from vllm.model_executor.layers.quantization.utils.marlin_utils_test import marlin_quantize
    from vllm.scalar_type import scalar_types

    dev = torch.device("cuda")
    torch.manual_seed(0)
    H = hadamard128(dev)
    lins = model_linears()
    U8, U4 = scalar_types.uint8b128, scalar_types.uint4b8
    res = {"gpu": torch.cuda.get_device_name(0), "n_linears": len(lins), "formats": {}}

    # LUT kernel sanity + autotune warm-up on every distinct shape
    for n, k in {(n, k) for _, _, n, k in lins}:
        codes = torch.randint(0, 4, (n, k), device=dev, dtype=torch.int64)
        sh = torch.arange(16, device=dev, dtype=torch.int64) * 2
        packed = ((codes.view(n, k // 16, 16) << sh).sum(-1) & 0xFFFFFFFF).to(torch.uint32).view(torch.int32)
        sc = torch.rand(n, device=dev) + 0.5
        x = torch.randn(k, device=dev, dtype=torch.float16)
        y = torch.empty(n, device=dev, dtype=torch.float16)
        lut = torch.tensor([-1.5, -0.5, 0.5, 1.5], device=dev)
        ref = ((lut[codes] * sc[:, None]) @ x.float())
        err = ((lut2(x, packed, sc, y, n, k).float() - ref).norm() / ref.norm()).item()
        print(f"[check] lut2 {n}x{k} rel err {err:.1e}", flush=True)
        assert err < 1e-2

    ws = marlin_make_workspace_new(dev, 16)

    def build(fmt):
        """Return a list of per-linear closures (x -> y) with distinct weights."""
        ops_list = []
        for name, kind, n, k in lins:
            if fmt == "bf16":
                w = torch.randn(n, k, device=dev, dtype=torch.float16) * 0.02
                ops_list.append((kind, n, k, ("dense", w)))
                continue
            if fmt == "10%" and kind in TRELLIS:
                packed = torch.randint(-2**31, 2**31 - 1, (n, k // 16), device=dev, dtype=torch.int32)
                ops_list.append((kind, n, k, ("lut2", packed, torch.rand(n, device=dev))))
                continue
            qt = U8 if (fmt == "40%" or kind in ("k", "v")) else U4
            w = torch.randn(k, n, device=dev, dtype=torch.float16) * 0.02
            _, qw, s = marlin_quantize(w, qt, -1)
            del w
            ops_list.append((kind, n, k, ("marlin", qw, s, qt)))
        return ops_list

    def runner(ops_list, m, rot, rank):
        xs = {k: torch.randn(m, k, device=dev, dtype=torch.float16) for k in (2560, 4096, 9216)}
        ys = {}
        lora = {}
        for i, (kind, n, k, op) in enumerate(ops_list):
            if rank:
                lora[i] = (torch.randn(rank, k, device=dev, dtype=torch.float16) * 0.01,
                           torch.randn(n, rank, device=dev, dtype=torch.float16) * 0.01)
            if op[0] == "lut2":
                ys[i] = torch.empty(n, device=dev, dtype=torch.float16)

        def fn():
            for i, (kind, n, k, op) in enumerate(ops_list):
                x = xs[k]
                if rot:
                    x = (x.view(-1, 128) @ H).view(m, k)
                if op[0] == "dense":
                    y = F.linear(x, op[1])
                elif op[0] == "marlin":
                    y = ops.marlin_gemm(x, None, op[1], None, op[2], None, None, None, ws, op[3],
                                        size_m=m, size_n=n, size_k=k)
                else:
                    y = lut2(x[0], op[1], op[2], ys[i], n, k).view(1, n)
                if rot:
                    y = (y.reshape(-1, 128) @ H).view(m, n)
                if rank:
                    a, b = lora[i]
                    y = y + F.linear(F.linear(x, a), b)
        return fn

    plans = [("bf16", "bf16", False, 0), ("40%", "40%", False, 0),
             ("20% (no lora)", "20%", True, 0), ("20%", "20%", True, 8),
             ("10% (no lora)", "10%", True, 0), ("10%", "10%", True, 16)]
    built = {}
    for label, fmt, rot, rank in plans:
        if fmt not in built:
            for f in list(built):
                del built[f]
            torch.cuda.empty_cache()
            built[fmt] = build(fmt)
        row = {}
        for m in ((1,) if fmt == "10%" else (1, 8, 32)):
            ms = time_graph(runner(built[fmt], m, rot, rank))
            row[f"M{m}"] = ms
        res["formats"][label] = row
        print(f"{label:16s} " + "  ".join(f"M={k[1:]}: {v:6.2f} ms" for k, v in row.items()), flush=True)

    base = res["formats"]["bf16"]
    print("\n== per-token time of all 249 linears (CUDA graph), speedup vs bf16")
    for label, row in res["formats"].items():
        print(f"   {label:16s} " + "  ".join(f"M={k[1:]}: {v:6.2f} ms x{base[k] / v:4.2f}" for k, v in row.items()))
    json.dump(res, open(args.out, "w"), indent=1)
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
