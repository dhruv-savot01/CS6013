"""10% tier (<= 1.60 b/w all-in): ECSQ + GPTQ + RHT with Hessian-refit
reconstruction tables and a frequency-aware, lm_head-aware embedding.

Forked from ecsq_submission (20% tier). Per linear weight:

1. Randomized Hadamard rotation of both dims (QuIP#, arXiv:2402.04396).
2. Uniform decision grid with per-row step alpha * RMS(row). alpha is solved
   so the code entropy hits the tensor type's target rate; after one GPTQ
   pass the measured entropy is used to correct alpha and GPTQ is re-run
   (GPTQ's error feedback inflates entropy noticeably at ~1.5 bits).
3. GPTQ/LDLQ rounding (arXiv:2210.17323) whose reconstruction values come
   from a per-tensor lookup table (LUT) instead of the bin midpoints. The LUT
   starts at the bin centroids of the weight distribution and is then refit
   by least squares in the layer's Hessian metric, given the codes:
   min_v tr((W - S.v[Q]) H (W - S.v[Q])^T) -- a K-unknown linear system.
   At 1.5 bits a Gaussian loses 2.38 dB to the RD bound with midpoint
   reconstruction and 1.53 dB with centroids (measured; ECSQ theory: Chou,
   Lookabaugh & Gray, IEEE T-IT 1989; Gish & Pierce 1968).
4. Static per-tensor range coding of the codes (constriction).

Rates (bits/weight of code entropy) come from measured per-group KL
sensitivity via reverse water-filling (docs/research_40_20_tiers.md).

Embedding (tied with lm_head, 15% of params): rows are split by whether the
token occurs in math-domain text (MetaMathQA/GSM8K train + bf16 thinking
traces on MetaMathQA train; assets/token_counts.pt). Seen rows get a high
rate, unseen rows a low one (no hard pruning: bf16 still predicts "unseen"
tokens). GPTQ runs against the lm_head Hessian of the final normed hidden
states of the (already quantized) model, blended with identity for the
input-embedding role. Only the input dim is rotated, so row classes stay
separable.

linear_attn.in_proj_a/b (rate >= 8): per-row absmax INT8 + GPTQ. Fixes a bug
in the 20% recipe, whose entropy bisection cannot reach 8 bits under the
+-127 clamp, collapsed alpha to 1e-3 and clipped those gates to 0.127 RMS
(93% relative error).

Env overrides: CS6013_RATES (JSON dict merged into RATES), CS6013_RATE_SCALE,
CS6013_RATE_EMB_SEEN, CS6013_RATE_EMB_UNSEEN, CS6013_EARLY_BOOST,
CS6013_LUT (0 = midpoints), CS6013_REFIT (0 = centroid LUT only).
"""

from __future__ import annotations

import gc
import json
import math
import os
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoModelForImageTextToText

from . import rangecode
from .calibration import load_calibration

USE_ROTATION = os.environ.get("CS6013_ROTATE", "1") != "0"
USE_LUT = os.environ.get("CS6013_LUT", "1") != "0"
USE_REFIT = os.environ.get("CS6013_REFIT", "1") != "0"
USE_ROWFIT = os.environ.get("CS6013_ROWFIT", "1") != "0"
# Trellis-coded quantization (QTIP-style bitshift trellis, arXiv:2406.11235)
# for the tensor kinds listed in CS6013_TRELLIS as "kind=k/V,kind=k/V";
# rate = k/V bits per weight. State L bits, random Gaussian codebook.
TRELLIS = {kv.split("=")[0]: tuple(int(x) for x in kv.split("=")[1].split("/"))
           for kv in os.environ.get("CS6013_TRELLIS", "").split(",") if kv}
TRELLIS_L = int(os.environ.get("CS6013_TRELLIS_L", 12))
TRELLIS_TILE = int(os.environ.get("CS6013_TRELLIS_TILE", 64))  # rows per sequence; 16 cols per LDLQ block
TRELLIS_SCALE = float(os.environ.get("CS6013_TRELLIS_SCALE", 1.0))
TRELLIS_SEED = 0x7E11
RATE_TOL = float(os.environ.get("CS6013_RATE_TOL", 0.03))

# MLP neuron pruning combined with higher-rate trellis on the kept neurons (off by default).
#   CS6013_PRUNE_PLAN   JSON file {"<layer>": {"keep": <neurons, multiple of 128>, "k": <trellis k, V=2>}}
#   CS6013_PRUNE_KEEP   uniform kept fraction for layers 2-31 (used when no plan), CS6013_PRUNE_K its trellis k
#   CS6013_PRUNE_SCORE  "act" (local: E[a_j^2] * ||W_down[:, j]||^2, Wanda-like) or a .pt of per-layer
#                       neuron scores (scripts/prune/neuron_attrib.py) with key CS6013_PRUNE_SCORE_KEY
#   Kept neurons: gate/up rows and down columns; down is refit by least squares on the kept activations,
#   W_d' = W_d H[:, S] H[S, S]^-1, before quantization. Pruned neurons are restored as zeros.
PRUNE_PLAN_FILE = os.environ.get("CS6013_PRUNE_PLAN", "")
PRUNE_KEEP = float(os.environ.get("CS6013_PRUNE_KEEP", 1.0))
PRUNE_K = int(os.environ.get("CS6013_PRUNE_K", 3))
PRUNE_V = int(os.environ.get("CS6013_PRUNE_V", 2))  # trellis vector length: rate = k/V
PRUNE_SCORE = os.environ.get("CS6013_PRUNE_SCORE", "act")
PRUNE_SCORE_KEY = os.environ.get("CS6013_PRUNE_SCORE_KEY", "attr")
PRUNE_REFIT = os.environ.get("CS6013_PRUNE_REFIT", "1") != "0"
MLP_ERR_SAMPLES = int(os.environ.get("CS6013_MLPERR_SAMPLES", 4))  # per-layer MLP output error report
KEEP_SUFFIX = ".__keep"

HADAMARD_BLOCK = 128
NSAMPLES = int(os.environ.get("CS6013_NSAMPLES", 128))
SEQLEN = 2048

ROTATION_SEED = 0x5EED
PERCDAMP = 0.01
GPTQ_BLOCKSIZE = 128
CODE_OFFSET = 128

PACKED_SUFFIX = ".__q"
SCALE_SUFFIX = ".__scale"
HIST_SUFFIX = ".__hist"
LUT_SUFFIX = ".__lut"
ROWCLASS_SUFFIX = ".__rowclass"
EMB_KEY = "model.language_model.embed_tokens.weight"

SIDECAR_GLOBS = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "vocab.json",
    "merges.txt",
)

# Target code entropy (bits/weight) per tensor type: reverse water-filling of
# measured KL sensitivities (research20/sens.jsonl) at ~1.55 b/w average.
RATE_SCALE = float(os.environ.get("CS6013_RATE_SCALE", 1.0))
RATES = {
    "mlp.gate_proj": 1.42,
    "mlp.up_proj": 1.42,
    "mlp.down_proj": 1.52,
    "linear_attn.in_proj_qkv": 1.52,
    "linear_attn.in_proj_z": 1.35,
    "linear_attn.in_proj_a": 8.0,
    "linear_attn.in_proj_b": 8.0,
    "linear_attn.out_proj": 2.25,
    "self_attn.q_proj": 1.6,
    "self_attn.k_proj": 3.0,
    "self_attn.v_proj": 3.0,
    "self_attn.o_proj": 2.4,
}
RATES.update(json.loads(os.environ.get("CS6013_RATES", "{}")))
RATE_EMB_SEEN = float(os.environ.get("CS6013_RATE_EMB_SEEN", 3.0))
RATE_EMB_UNSEEN = float(os.environ.get("CS6013_RATE_EMB_UNSEEN", 0.9))
EMB_HESS_BLEND = float(os.environ.get("CS6013_EMB_BLEND", 1.0))
EARLY_LAYERS = (0, 1)
EARLY_BOOST = float(os.environ.get("CS6013_EARLY_BOOST", 0.5))

TOKEN_COUNTS = Path(__file__).parent / "assets" / "token_counts.pt"


def _rate_for(name: str) -> float:
    parts = name.split(".")
    li = int(parts[3])
    kind = ".".join(parts[4:-1])
    r = RATES[kind]
    if r >= 8.0:
        return r
    return (r + (EARLY_BOOST if li in EARLY_LAYERS else 0.0)) * RATE_SCALE


def _entropy_bits(q: torch.Tensor) -> float:
    _, counts = torch.unique(q, return_counts=True)
    p = counts.double() / counts.sum()
    return float(-(p * torch.log2(p)).sum())


def _row_rms(w: torch.Tensor) -> torch.Tensor:
    return w.pow(2).mean(dim=1).sqrt().clamp(min=1e-12)


def _sample_rows(x: torch.Tensor, n: int = 1024) -> torch.Tensor:
    if x.shape[0] > n:
        idx = torch.linspace(0, x.shape[0] - 1, n, device=x.device).long()
        x = x[idx]
    return x


def _rtn_entropy(xn: torch.Tensor, alpha: float) -> float:
    return _entropy_bits(torch.round(xn / alpha).clamp(-127, 127))


def _solve_alpha(xn: torch.Tensor, rate: float) -> float:
    """alpha such that RTN codes of the RMS-normalized sample ``xn`` have
    order-0 entropy ``rate`` (log-space bisection; entropy decreases in alpha)."""
    lo, hi = 1e-3, 64.0
    for _ in range(40):
        mid = (lo * hi) ** 0.5
        if _rtn_entropy(xn, mid) > rate:
            lo = mid
        else:
            hi = mid
    return (lo * hi) ** 0.5


def _centroid_lut(xn: torch.Tensor, alpha: float) -> torch.Tensor:
    """256-entry table (index = code + 128) of bin centroids in step units."""
    y = xn.reshape(-1) / alpha
    q = torch.round(y).clamp(-127, 127).long() + CODE_OFFSET
    lut = torch.arange(256, dtype=torch.float32, device=xn.device) - CODE_OFFSET
    if not USE_LUT:
        return lut
    s = torch.zeros(256, dtype=torch.float64, device=xn.device).index_add_(0, q, y.double())
    n = torch.bincount(q, minlength=256).double()
    ok = n >= 16
    lut[ok] = (s[ok] / n[ok]).float()
    return lut


# ---------------------------------------------------------------------------
# Randomized Hadamard transform
# ---------------------------------------------------------------------------


def _largest_pow2_divisor(n: int, cap: int) -> int:
    b = 1
    while b * 2 <= cap and n % (b * 2) == 0:
        b *= 2
    return b


def _fwht_lastdim(x: torch.Tensor, block: int) -> torch.Tensor:
    if block < 2:
        return x
    shape = x.shape
    y = x.reshape(-1, block).clone()
    h = 1
    while h < block:
        y = y.view(-1, block // (2 * h), 2, h)
        a = y[:, :, 0, :].clone()
        b = y[:, :, 1, :].clone()
        y[:, :, 0, :] = a + b
        y[:, :, 1, :] = a - b
        y = y.view(-1, block)
        h *= 2
    return (y * (block**-0.5)).reshape(shape)


def _signs(n: int, seed: int, device, dtype) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    bits = torch.randint(0, 2, (n,), generator=g, dtype=torch.int8)
    return (bits.to(dtype) * 2 - 1).to(device)


def _tensor_seeds(name: str) -> tuple[int, int]:
    acc = 0
    for ch in name.encode("utf-8"):
        acc = (acc * 131 + ch) & 0xFFFFFFFF
    return (ROTATION_SEED ^ acc) & 0x7FFFFFFF, (ROTATION_SEED ^ acc ^ 0xA5A5A5) & 0x7FFFFFFF


def _rotate(w: torch.Tensor, name: str, inverse: bool, cols_only: bool = False) -> torch.Tensor:
    out_dim, in_dim = w.shape
    b_out = _largest_pow2_divisor(out_dim, HADAMARD_BLOCK)
    b_in = _largest_pow2_divisor(in_dim, HADAMARD_BLOCK)
    s_out, s_in = _tensor_seeds(name)
    d_v = _signs(in_dim, s_in, w.device, w.dtype).unsqueeze(0)
    if cols_only:
        if not inverse:
            return _fwht_lastdim(w * d_v, b_in)
        return _fwht_lastdim(w, b_in) * d_v
    d_u = _signs(out_dim, s_out, w.device, w.dtype).unsqueeze(1)
    if not inverse:
        w = w * d_u * d_v
        w = _fwht_lastdim(w, b_in)
        return _fwht_lastdim(w.t().contiguous(), b_out).t().contiguous()
    w = _fwht_lastdim(w, b_in)
    w = _fwht_lastdim(w.t().contiguous(), b_out).t().contiguous()
    return w * d_u * d_v


def _rotate_hessian(h: torch.Tensor, name: str) -> torch.Tensor:
    in_dim = h.shape[0]
    b_in = _largest_pow2_divisor(in_dim, HADAMARD_BLOCK)
    _, s_in = _tensor_seeds(name)
    d_v = _signs(in_dim, s_in, h.device, h.dtype)
    h = h * d_v.unsqueeze(0) * d_v.unsqueeze(1)
    h = _fwht_lastdim(h, b_in)
    return _fwht_lastdim(h.t().contiguous(), b_in).t().contiguous()


# ---------------------------------------------------------------------------
# GPTQ with LUT reconstruction
# ---------------------------------------------------------------------------


def _hinv_upper(h: torch.Tensor) -> torch.Tensor:
    in_dim = h.shape[0]
    base_damp = PERCDAMP * torch.mean(torch.diag(h)).clamp(min=1e-8)
    diag = torch.arange(in_dim, device=h.device)
    for mult in (1.0, 10.0, 100.0, 1000.0):
        trial = h.clone()
        trial[diag, diag] += base_damp * mult
        try:
            c = torch.linalg.cholesky(trial)
            return torch.linalg.cholesky(torch.cholesky_inverse(c), upper=True)
        except Exception:  # noqa: BLE001
            continue
    raise RuntimeError("Hessian failed to factorize even at 1000x damping")


def _gptq_lut(w: torch.Tensor, hinv: torch.Tensor, step: torch.Tensor,
              lut_rows: torch.Tensor) -> torch.Tensor:
    """GPTQ/LDLQ with uniform decisions round(w/step) and reconstruction
    lut[row_class, code] * step. ``lut_rows`` is (rows, 256): each row's table.
    Returns int16 codes in [-127, 127]."""
    out_dim, in_dim = w.shape
    w = w.clone()
    q_out = torch.zeros(out_dim, in_dim, dtype=torch.int16, device=w.device)
    s = step
    for i1 in range(0, in_dim, GPTQ_BLOCKSIZE):
        i2 = min(i1 + GPTQ_BLOCKSIZE, in_dim)
        w1 = w[:, i1:i2].clone()
        err1 = torch.zeros_like(w1)
        hinv1 = hinv[i1:i2, i1:i2]
        for j in range(i2 - i1):
            wj = w1[:, j]
            qj = torch.round(wj / s).clamp(-127, 127)
            q_out[:, i1 + j] = qj.to(torch.int16)
            rec = lut_rows.gather(1, (qj.long() + CODE_OFFSET).unsqueeze(1)).squeeze(1) * s
            err = (wj - rec) / hinv1[j, j]
            w1[:, j:] -= err.unsqueeze(1) * hinv1[j, j:].unsqueeze(0)
            err1[:, j] = err
        if i2 < in_dim:
            w[:, i2:] -= err1 @ hinv[i1:i2, i2:]
    return q_out


def _refit_lut(w: torch.Tensor, h: torch.Tensor, codes: torch.Tensor, step: torch.Tensor,
               rowclass: torch.Tensor | None, luts: torch.Tensor, chunk: int = 8192) -> torch.Tensor:
    """Least-squares LUT given codes, in the metric tr(E H E^T).
    Unknowns: one value per (row class, code) that occurs. Returns new luts
    (n_classes, 256)."""
    out_dim, _ = w.shape
    ncls = luts.shape[0]
    if rowclass is None:
        rowclass = torch.zeros(out_dim, dtype=torch.long, device=w.device)
    label = rowclass.unsqueeze(1) * 256 + (codes.long() + CODE_OFFSET)
    present = torch.unique(label)
    k = present.numel()
    remap = torch.full((ncls * 256,), -1, dtype=torch.long, device=w.device)
    remap[present] = torch.arange(k, device=w.device)
    A = torch.zeros(k, k, dtype=torch.float64, device=w.device)
    b = torch.zeros(k, dtype=torch.float64, device=w.device)
    for r0 in range(0, out_dim, chunk):
        r1 = min(r0 + chunk, out_dim)
        lab = remap[label[r0:r1]]
        sc = step[r0:r1].unsqueeze(1)
        wh = w[r0:r1] @ h
        ph = []
        for c in range(k):
            m = (lab == c)
            if not bool(m.any()):
                ph.append(None)
                continue
            pc = m.to(torch.float32) * sc
            b[c] += float((pc * wh).sum())
            ph.append((pc, pc @ h))
        for c in range(k):
            if ph[c] is None:
                continue
            pch = ph[c][1]
            for c2 in range(c, k):
                if ph[c2] is None:
                    continue
                v = float((pch * ph[c2][0]).sum())
                A[c, c2] += v
                if c2 != c:
                    A[c2, c] += v
        del ph, wh
    ridge = 1e-9 * A.diagonal().mean().clamp(min=1e-30)
    init = luts.reshape(-1)[present].double()
    v = torch.linalg.solve(A + ridge * torch.eye(k, dtype=A.dtype, device=A.device),
                           b + ridge * init)
    new = luts.clone().reshape(-1)
    new[present] = v.float()
    return new.reshape(ncls, 256)


def _refit_rowscale(w: torch.Tensor, h: torch.Tensor, y: torch.Tensor, step: torch.Tensor,
                    chunk: int = 16384) -> torch.Tensor:
    """Per-row least-squares step given unit-step reconstructions ``y``:
    s_r = (w_r H y_r^T) / (y_r H y_r^T), rounded to fp16 as stored."""
    out = step.clone()
    for r0 in range(0, w.shape[0], chunk):
        yh = y[r0:r0 + chunk] @ h
        num = (yh * w[r0:r0 + chunk]).sum(1)
        den = (yh * y[r0:r0 + chunk]).sum(1)
        ok = den > 0
        out[r0:r0 + chunk][ok] = (num[ok] / den[ok]).clamp(min=1e-8)
    return out.half().float()


def _proxy_err(w: torch.Tensor, h: torch.Tensor, wq: torch.Tensor) -> float:
    e = w - wq
    return float(((e @ h) * e).sum() / ((w @ h) * w).sum().clamp(min=1e-30))


def quantize_matrix(w: torch.Tensor, h: torch.Tensor, rates: list[float],
                    rowclass: torch.Tensor | None = None, tag: str = "") -> dict:
    """ECSQ+GPTQ+LUT quantization of an (already rotated) matrix against
    Hessian ``h``. ``rates[c]`` is the target entropy of row class c (rate
    >= 8 means per-row absmax INT8). Returns codes, steps, luts, stats."""
    out_dim, in_dim = w.shape
    ncls = len(rates)
    if rowclass is None:
        rowclass = torch.zeros(out_dim, dtype=torch.long, device=w.device)
    h = h.clone()
    dead = torch.diag(h) == 0
    h[dead, dead] = 1.0
    w = w.clone()
    w[:, dead] = 0.0
    hinv = _hinv_upper(h)
    rms = _row_rms(w)

    alphas, luts = [], torch.zeros(ncls, 256, dtype=torch.float32, device=w.device)
    ident = torch.arange(256, dtype=torch.float32, device=w.device) - CODE_OFFSET
    samples = []
    for c in range(ncls):
        xn = _sample_rows((w[rowclass == c] / rms[rowclass == c].unsqueeze(1)))
        samples.append(xn)
        if rates[c] >= 8.0:
            alphas.append(None)
            luts[c] = ident
        else:
            a = _solve_alpha(xn, rates[c])
            alphas.append(a)
            luts[c] = _centroid_lut(xn, a).half().float()

    def steps_for(al):
        st = torch.empty(out_dim, dtype=torch.float32, device=w.device)
        for c in range(ncls):
            m = rowclass == c
            if al[c] is None:
                st[m] = w[m].abs().amax(dim=1).clamp(min=1e-8) / 127.0
            else:
                st[m] = al[c] * rms[m]
        return st.half().float()  # stored as fp16: quantize against what is stored

    step = steps_for(alphas)
    codes = _gptq_lut(w, hinv, step, luts[rowclass])
    ents = [(_entropy_bits(codes[rowclass == c]) if bool((rowclass == c).any()) else 0.0) for c in range(ncls)]
    # GPTQ inflates entropy at low rate: model it as RTN at a smaller
    # effective alpha, correct alpha by that ratio, and re-run once.
    redo = False
    for c in range(ncls):
        if alphas[c] is None or abs(ents[c] - rates[c]) <= RATE_TOL:
            continue
        a_eff = _solve_alpha(samples[c], ents[c])
        a_tgt = _solve_alpha(samples[c], rates[c])
        new_a = a_tgt * alphas[c] / a_eff
        luts[c] = _centroid_lut(samples[c], new_a).half().float()
        alphas[c] = new_a
        redo = True
    if redo:
        step = steps_for(alphas)
        codes = _gptq_lut(w, hinv, step, luts[rowclass])
        ents = [(_entropy_bits(codes[rowclass == c]) if bool((rowclass == c).any()) else 0.0) for c in range(ncls)]

    deq0 = luts[rowclass].gather(1, codes.long() + CODE_OFFSET) * step.unsqueeze(1)
    err0 = _proxy_err(w, h, deq0)
    err1 = err0
    if USE_REFIT and any(a is not None for a in alphas):
        new = _refit_lut(w, h, codes, step, rowclass if ncls > 1 else None, luts).half().float()
        for c in range(ncls):
            if alphas[c] is None:
                new[c] = ident
        deq1 = new[rowclass].gather(1, codes.long() + CODE_OFFSET) * step.unsqueeze(1)
        err1 = _proxy_err(w, h, deq1)
        if err1 < err0:
            luts = new
        else:
            err1 = err0
    if USE_ROWFIT and any(a is not None for a in alphas):
        y = luts[rowclass].gather(1, codes.long() + CODE_OFFSET)
        st2 = _refit_rowscale(w, h, y, step)
        for c in range(ncls):
            if alphas[c] is None:
                st2[rowclass == c] = step[rowclass == c]
        e2 = _proxy_err(w, h, y * st2.unsqueeze(1))
        if e2 < err1:
            step, err1 = st2, e2
    print(f"[q] {tag} rates={[round(r, 2) for r in rates]} H={[round(e, 3) for e in ents]} "
          f"redo={int(redo)} hw_err {err0:.4f}->{err1:.4f}", flush=True)
    return {"codes": codes, "step": step, "luts": luts, "rowclass": rowclass, "ents": ents}


# ---------------------------------------------------------------------------
# Trellis-coded quantization (bitshift trellis, QTIP arXiv:2406.11235)
# ---------------------------------------------------------------------------


def trellis_table(L: int, V: int) -> torch.Tensor:
    """Random Gaussian codebook: state -> V-dim reconstruction (unit scale)."""
    g = torch.Generator(device="cpu").manual_seed(TRELLIS_SEED + 31 * L + V)
    return torch.randn(1 << L, V, generator=g)


def _viterbi(x: torch.Tensor, table: torch.Tensor, k: int) -> torch.Tensor:
    """Min-MSE path through the bitshift trellis s' = ((s << k) & (S-1)) | b
    for each row of ``x`` (B, n, V). Returns states (B, n)."""
    B, n, V = x.shape
    S = table.shape[0]
    K = 1 << k
    P = S // K
    tT = table.t().contiguous()
    cn = (table * table).sum(1).unsqueeze(0).expand(B, S)
    cost = torch.addmm(cn, x[:, 0], tT, alpha=-2.0)
    bp = torch.empty(n, B, P, dtype=torch.uint8, device=x.device)
    for t in range(1, n):
        m, arg = cost.view(B, K, P).min(1)
        bp[t] = arg.to(torch.uint8)
        cost = torch.addmm(cn, x[:, t], tT, alpha=-2.0).view(B, P, K).add_(m.unsqueeze(2)).view(B, S)
    s = cost.argmin(1)
    states = torch.empty(B, n, dtype=torch.long, device=x.device)
    for t in range(n - 1, -1, -1):
        states[:, t] = s
        if t > 0:
            p = s // K
            j = bp[t].gather(1, p.unsqueeze(1)).squeeze(1).long()
            s = j * P + p
    return states


def quantize_matrix_trellis(w: torch.Tensor, h: torch.Tensor, k: int, V: int, tag: str = "") -> dict:
    """BlockLDLQ (16-column blocks) with a trellis quantizer on 64x16 tiles
    (one 1024-weight sequence per tile). Rate k/V b/w + 16 bits/sequence."""
    R, C = w.shape
    tile, L = TRELLIS_TILE, TRELLIS_L
    assert R % tile == 0 and C % 16 == 0 and 16 % V == 0, (R, C, V)
    h = h.clone()
    dead = torch.diag(h) == 0
    h[dead, dead] = 1.0
    w = w.clone()
    w[:, dead] = 0.0
    hinv = _hinv_upper(h)
    table = trellis_table(L, V).to(w.device)
    K = 1 << k
    step = (_row_rms(w) * TRELLIS_SCALE).half().float()
    nblk, B, n = C // 16, R // tile, tile * 16 // V
    syms = torch.empty(nblk, B, n - 1, dtype=torch.uint8, device=w.device)
    s0 = torch.empty(nblk, B, dtype=torch.int16, device=w.device)
    Y = torch.empty_like(w)
    W = w.clone()
    for i1 in range(0, C, GPTQ_BLOCKSIZE):
        i2 = min(i1 + GPTQ_BLOCKSIZE, C)
        w1 = W[:, i1:i2].clone()
        err1 = torch.zeros_like(w1)
        hinv1 = hinv[i1:i2, i1:i2]
        for j in range(0, i2 - i1, 16):
            blk = w1[:, j:j + 16]
            x = (blk / step.unsqueeze(1)).reshape(B, n, V)
            st = _viterbi(x, table, k)
            bi = (i1 + j) // 16
            s0[bi] = st[:, 0].to(torch.int16)
            syms[bi] = (st[:, 1:] & (K - 1)).to(torch.uint8)
            y = table[st].reshape(R, 16)
            Y[:, i1 + j:i1 + j + 16] = y
            err = torch.linalg.solve_triangular(hinv1[j:j + 16, j:j + 16], blk - y * step.unsqueeze(1),
                                                upper=True, left=False)
            w1[:, j + 16:] -= err @ hinv1[j:j + 16, j + 16:]
            err1[:, j:j + 16] = err
        if i2 < C:
            W[:, i2:] -= err1 @ hinv[i1:i2, i2:]
    err0 = _proxy_err(w, h, Y * step.unsqueeze(1))
    err1v = err0
    if USE_ROWFIT:
        st2 = _refit_rowscale(w, h, Y, step)
        e2 = _proxy_err(w, h, Y * st2.unsqueeze(1))
        if e2 < err0:
            step, err1v = st2, e2
    print(f"[q] {tag} trellis L{L} k{k} V{V} hw_err {err0:.4f}->{err1v:.4f}", flush=True)
    return {"Y": Y, "step": step, "syms": syms, "s0": s0, "L": L, "k": k, "V": V, "tile": tile}


def _store_trellis(compressed: dict, name: str, res: dict) -> None:
    compressed[name + PACKED_SUFFIX], compressed[name + HIST_SUFFIX] = rangecode.encode(
        res["syms"].reshape(-1).contiguous().cpu())
    compressed[name + ".__ts0"] = res["s0"].reshape(-1).cpu()
    compressed[name + SCALE_SUFFIX] = res["step"].to(torch.float16).cpu()
    key = f"__trellis_table_L{res['L']}_V{res['V']}"
    if key not in compressed:
        compressed[key] = trellis_table(res["L"], res["V"]).to(torch.float32)


def _dequant(codes, step, luts, rowclass):
    return luts[rowclass].gather(1, codes.long() + CODE_OFFSET) * step.unsqueeze(1)


def _store(compressed: dict, name: str, res: dict) -> None:
    codes, rowclass = res["codes"], res["rowclass"]
    ncls = res["luts"].shape[0]
    for c in range(ncls):
        sfx = "" if c == 0 else f"_c{c}"
        sel = codes[rowclass == c] if ncls > 1 else codes
        packed = (sel.to(torch.int16) + CODE_OFFSET).to(torch.uint8).contiguous().cpu()
        compressed[name + PACKED_SUFFIX + sfx], compressed[name + HIST_SUFFIX + sfx] = rangecode.encode(packed)
        compressed[name + LUT_SUFFIX + sfx] = res["luts"][c].to(torch.float16).cpu()
    compressed[name + SCALE_SUFFIX] = res["step"].to(torch.float16).cpu()
    if ncls > 1:
        compressed[name + ROWCLASS_SUFFIX] = torch.from_numpy(
            __import__("numpy").packbits(rowclass.cpu().numpy().astype("uint8")))


# ---------------------------------------------------------------------------
# MLP neuron pruning
# ---------------------------------------------------------------------------


def _prune_plan(n_layers: int, n_neurons: int) -> dict[int, dict]:
    if PRUNE_PLAN_FILE:
        plan = {int(k): v for k, v in json.loads(Path(PRUNE_PLAN_FILE).read_text()).items()}
    elif PRUNE_KEEP < 1.0:
        keep = int(round(PRUNE_KEEP * n_neurons / 128)) * 128
        plan = {li: {"keep": keep, "k": PRUNE_K, "V": PRUNE_V} for li in range(n_layers) if li not in EARLY_LAYERS}
    else:
        plan = {}
    return {li: v for li, v in plan.items() if int(v["keep"]) < n_neurons}


# Per-layer trellis rates from the plan file for tensors that are not pruned (KL-knapsack plans,
# scripts/prune/knapsack_plan.py): {"<layer>": {"keep": n_neurons, "k": k, "V": V} -> all MLP linears of that
# layer at k/V, and optional "qkv_k"/"qkv_V" -> linear_attn.in_proj_qkv of that layer at qkv_k/qkv_V.
RATE_OVERRIDE: dict[tuple[int, str], tuple[int, int]] = {}


def _rate_overrides(n_neurons: int) -> dict[tuple[int, str], tuple[int, int]]:
    out = {}
    if not PRUNE_PLAN_FILE:
        return out
    for k, v in json.loads(Path(PRUNE_PLAN_FILE).read_text()).items():
        li = int(k)
        if int(v["keep"]) >= n_neurons:
            for m in ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
                out[(li, m)] = (int(v["k"]), int(v.get("V", 2)))
        if "qkv_k" in v:
            out[(li, "linear_attn.in_proj_qkv")] = (int(v["qkv_k"]), int(v.get("qkv_V", 2)))
    return out


_SCORES = None


def _neuron_scores(li: int, h_down: torch.Tensor, w_down: torch.Tensor) -> torch.Tensor:
    global _SCORES
    if PRUNE_SCORE == "act":
        return torch.diag(h_down) * w_down.pow(2).sum(0)
    if _SCORES is None:
        _SCORES = torch.load(PRUNE_SCORE, map_location="cpu", weights_only=False)[PRUNE_SCORE_KEY]
    return _SCORES[li].to(h_down.device).float()


def _prune_mlp(block: nn.Module, li: int, hessians: dict, counts: dict, keep: int) -> dict:
    """Choose kept neurons and return pruned (unrotated) weights and Hessians for gate/up/down."""
    mlp = block.mlp
    wg, wu, wd = (getattr(mlp, n).weight.detach().float() for n in ("gate_proj", "up_proj", "down_proj"))
    hd = hessians["mlp.down_proj"] / max(counts["mlp.down_proj"], 1)
    score = _neuron_scores(li, hd, wd)
    idx = torch.sort(torch.topk(score, keep).indices).values
    mask = torch.zeros(wd.shape[1], dtype=torch.bool, device=wd.device)
    mask[idx] = True
    hss = hd[idx][:, idx]
    wd_k = wd[:, idx]
    if PRUNE_REFIT:
        damp = 1e-3 * torch.diag(hss).mean().clamp(min=1e-8)
        a = hss + damp * torch.eye(keep, device=hss.device)
        wd_k = torch.linalg.solve(a, (wd @ hd[:, idx]).t()).t()
    print(f"[prune] L{li} keep {keep}/{wd.shape[1]} score={PRUNE_SCORE}:{PRUNE_SCORE_KEY} "
          f"score-share {float(score[idx].sum() / score.sum().clamp(min=1e-30)):.3f}", flush=True)
    return {"mask": mask, "idx": idx,
            "mlp.gate_proj": (wg[idx], None), "mlp.up_proj": (wu[idx], None),
            "mlp.down_proj": (wd_k, hss * max(counts["mlp.down_proj"], 1))}


# ---------------------------------------------------------------------------
# Attention-head pruning (off by default), the attention analogue of the MLP neuron pruning above.
#   CS6013_ATTN_KEEP_LIN / CS6013_ATTN_KEEP_FULL  uniform kept fraction of units in layers 2-31
#   CS6013_ATTN_PLAN   JSON {"<layer>": kept fraction}, overrides the uniform fractions per layer
#   CS6013_ATTN_UNIT_LIN   "group" (key head j + its value heads 2j, 2j+1) or "vhead"
#   CS6013_ATTN_UNIT_FULL  "qhead" or "kvgroup" (KV head g + query heads 4g..4g+3)
#   CS6013_ATTN_SCORE  "act" (head output energy through out_proj/o_proj, tr(W_h H_hh W_h^T)) or the JSON written
#                      by scripts/prune/attn_scan.py (single-head ablation KL, key "B")
# A dropped head's rows in the input projections and its columns of out_proj/o_proj are not stored (restored as
# zeros); out_proj/o_proj are refit by least squares on the kept inputs. Kept tensors get the equal-cost rate:
# base rate x full size / kept size (trellis tensors: nearest k/V with V in {2, 4}).
# ---------------------------------------------------------------------------
ATTN_KEEP_LIN = float(os.environ.get("CS6013_ATTN_KEEP_LIN", 1.0))
ATTN_KEEP_FULL = float(os.environ.get("CS6013_ATTN_KEEP_FULL", 1.0))
ATTN_PLAN_FILE = os.environ.get("CS6013_ATTN_PLAN", "")
ATTN_UNIT_LIN = os.environ.get("CS6013_ATTN_UNIT_LIN", "group")
ATTN_UNIT_FULL = os.environ.get("CS6013_ATTN_UNIT_FULL", "qhead")
ATTN_SCORE = os.environ.get("CS6013_ATTN_SCORE", "act")
_ATTN_B = None


def _attn_keep(li: int, is_lin: bool) -> float:
    if li in EARLY_LAYERS:
        return 1.0
    if ATTN_PLAN_FILE:
        plan = json.loads(Path(ATTN_PLAN_FILE).read_text())
        if str(li) in plan:
            return float(plan[str(li)])
    return ATTN_KEEP_LIN if is_lin else ATTN_KEEP_FULL


def _head_scores(li: int, w_o: torch.Tensor, h_o: torch.Tensor, width: int) -> torch.Tensor:
    """Importance of each head feeding out_proj/o_proj (larger = keep)."""
    global _ATTN_B
    if ATTN_SCORE != "act":
        if _ATTN_B is None:
            _ATTN_B = json.loads(Path(ATTN_SCORE).read_text())["B"]
        return torch.tensor(_ATTN_B[str(li)], device=w_o.device, dtype=torch.float32)
    nh = w_o.shape[1] // width
    out = torch.empty(nh, device=w_o.device)
    for h in range(nh):
        s = slice(h * width, (h + 1) * width)
        out[h] = (w_o[:, s] @ h_o[s, s] * w_o[:, s]).sum()
    return out


def _attn_prune(block: nn.Module, li: int, hessians: dict, counts: dict) -> dict:
    """{lname: (pruned W, pruned Hessian or None, axis, keep mask over that axis)} for the attention linears."""
    is_lin = hasattr(block, "linear_attn")
    keep = _attn_keep(li, is_lin)
    if keep >= 1.0:
        return {}
    dev = next(block.parameters()).device
    if is_lin:
        at = block.linear_attn
        nk, nv, dk, dv = at.num_k_heads, at.num_v_heads, at.head_k_dim, at.head_v_dim
        oname, width, rep = "linear_attn.out_proj", dv, nv // nk
    else:
        at = block.self_attn
        cfg = at.config
        nq, nkv = cfg.num_attention_heads, cfg.num_key_value_heads
        dq = getattr(cfg, "head_dim", cfg.hidden_size // nq)
        oname, width, rep = "self_attn.o_proj", dq, nq // nkv
    w_o = block.get_submodule(oname).weight.detach().float()
    h_o = hessians[oname] / max(counts[oname], 1)
    sc = _head_scores(li, w_o, h_o, width)  # per value head / per query head
    n_units = len(sc)
    grouped = (ATTN_UNIT_LIN == "group") if is_lin else (ATTN_UNIT_FULL == "kvgroup")
    if grouped:  # rank groups of `rep` consecutive heads (they share one key / KV head)
        gs = sc.reshape(-1, rep).sum(1)
        kg = max(1, round(keep * len(gs)))
        kept_groups = torch.topk(gs, kg).indices
        kept_heads = (kept_groups[:, None] * rep + torch.arange(rep, device=dev)[None]).flatten()
    else:
        kept_heads = torch.topk(sc, max(1, round(keep * n_units))).indices
    hk = torch.zeros(n_units, dtype=torch.bool, device=dev)
    hk[kept_heads] = True
    gk = hk.reshape(-1, rep).any(1)  # key / KV head kept if any of its heads is kept

    def expand(m, w):
        return m.repeat_interleave(w)

    out = {}

    def rows(lname, mask):
        w = block.get_submodule(lname).weight.detach().float()
        out[lname] = (w[mask], None, 0, mask)

    if is_lin:
        vmask = expand(hk, dv)
        rows("linear_attn.in_proj_qkv", torch.cat([expand(gk, dk), expand(gk, dk), vmask]))
        rows("linear_attn.in_proj_z", vmask)
        rows("linear_attn.in_proj_a", hk)
        rows("linear_attn.in_proj_b", hk)
        omask = vmask
    else:
        rows("self_attn.q_proj", expand(hk, 2 * dq))  # per head: query then gate (view(..., head_dim * 2))
        if not gk.all():
            rows("self_attn.k_proj", expand(gk, dq))
            rows("self_attn.v_proj", expand(gk, dq))
        omask = expand(hk, dq)
    idx = torch.nonzero(omask).flatten()
    hss = h_o[idx][:, idx]
    w_k = w_o[:, idx]
    if PRUNE_REFIT:
        damp = 1e-3 * torch.diag(hss).mean().clamp(min=1e-8)
        w_k = torch.linalg.solve(hss + damp * torch.eye(len(idx), device=dev), (w_o @ h_o[:, idx]).t()).t()
    out[oname] = (w_k, hss * max(counts[oname], 1), 1, omask)
    print(f"[aprune] L{li} {'lin' if is_lin else 'full'} keep {int(hk.sum())}/{n_units} heads "
          f"({int(gk.sum())}/{len(gk)} {'key' if is_lin else 'kv'} heads) score={ATTN_SCORE if ATTN_SCORE == 'act' else 'kl'} "
          f"share {float(sc[hk].sum() / sc.sum().clamp(min=1e-30)):.3f}", flush=True)
    return out


def _equal_cost(kind: str, base_rate: float, frac: float):
    """Rate for a pruned tensor keeping `frac` of its weights: ('trellis', k, V) or ('ecsq', rate)."""
    if base_rate >= 8.0:
        return ("ecsq", base_rate)
    r = base_rate / frac
    if kind in TRELLIS:  # V=4 only for k <= 8 (k10/V4 on L=12 was measured broken: proxy error 0.80)
        for V in (2, 4):
            k = r * V
            if abs(k - round(k)) < 0.13 and (V == 2 or round(k) <= 8):
                return ("trellis", int(round(k)), V)
        return ("trellis", max(1, int(round(r * 2))), 2)
    return ("ecsq", r)


# ---------------------------------------------------------------------------
# Submission interface
# ---------------------------------------------------------------------------


def _block_linears(block: nn.Module) -> dict[str, nn.Linear]:
    return {n: m for n, m in block.named_modules() if isinstance(m, nn.Linear)}


def _tied_alias_keys(model: nn.Module, state_dict: dict) -> set[str]:
    tied = getattr(model, "_tied_weights_keys", None) or ()
    keys = set(tied.keys()) if isinstance(tied, dict) else set(tied)
    keys &= set(state_dict)
    if not keys:
        seen: dict[int, str] = {}
        for name, t in state_dict.items():
            ptr = t.data_ptr()
            if ptr == 0:
                continue
            if ptr in seen:
                keys.add(name)
            else:
                seen[ptr] = name
    return keys


def _fp32_tensors(checkpoint_path: Path) -> dict[str, torch.Tensor]:
    from safetensors import safe_open

    out: dict[str, torch.Tensor] = {}
    for f in sorted(checkpoint_path.glob("*.safetensors")):
        with safe_open(str(f), "pt") as s:
            for k in s.keys():
                if s.get_slice(k).get_dtype() == "F32":
                    out[k] = s.get_tensor(k)
    return out


def _copy_sidecars(checkpoint_path: Path, output_path: Path) -> None:
    for name in SIDECAR_GLOBS:
        src = checkpoint_path / name
        if src.is_file():
            (output_path / name).write_bytes(src.read_bytes())


def compress_checkpoint(model_name: str, checkpoint_path: str, output_path: str) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_dir = Path(checkpoint_path)
    out_dir = Path(output_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = AutoModelForImageTextToText.from_pretrained(
        str(ckpt_dir), dtype=torch.bfloat16, device_map="cpu", trust_remote_code=True)
    model.eval()
    model.config.use_cache = False

    calib = load_calibration(str(ckpt_dir), NSAMPLES, SEQLEN)
    lm = model.model.language_model
    layers = lm.layers
    compressed: dict[str, torch.Tensor] = {}
    meta: dict[str, tuple] = {}

    lm.embed_tokens = lm.embed_tokens.to(device)
    if hasattr(lm, "rotary_emb"):
        lm.rotary_emb = lm.rotary_emb.to(device)

    hidden_size = getattr(model.config, "hidden_size", None)
    if hidden_size is None:
        hidden_size = model.config.text_config.hidden_size
    hidden = torch.zeros(NSAMPLES, SEQLEN, hidden_size, dtype=torch.bfloat16)
    cached_kwargs: dict = {}

    class _Done(Exception):
        pass

    class _Catcher(nn.Module):
        def __init__(self, mod):
            super().__init__()
            self.mod = mod
            self.i = 0

        def forward(self, hs, **kw):
            hidden[self.i] = hs.squeeze(0).cpu()
            self.i += 1
            cached_kwargs.update({
                k: v for k, v in kw.items()
                if k not in ("past_key_value", "past_key_values", "use_cache")
            })
            raise _Done

    layers[0] = _Catcher(layers[0])
    for i in range(NSAMPLES):
        try:
            model(input_ids=calib[i:i + 1].to(device))
        except _Done:
            pass
    layers[0] = layers[0].mod
    lm.embed_tokens = lm.embed_tokens.cpu()
    if device == "cuda":
        torch.cuda.empty_cache()

    stats: dict[str, dict] = {}
    plan = _prune_plan(len(layers), layers[0].mlp.down_proj.in_features)
    RATE_OVERRIDE.update(_rate_overrides(layers[0].mlp.down_proj.in_features))
    if RATE_OVERRIDE:
        print(f"[plan] per-layer rate overrides: {len(RATE_OVERRIDE)} tensors", flush=True)
    if plan:
        print(f"[prune] plan: {json.dumps({str(k): v for k, v in sorted(plan.items())})}", flush=True)
    for li in range(len(layers)):
        block = layers[li].to(device)
        linears = _block_linears(block)
        hessians = {
            n: torch.zeros(m.in_features, m.in_features, dtype=torch.float32, device=device)
            for n, m in linears.items()
        }
        counts = {n: 0 for n in linears}

        def make_hook(name):
            def hook(_mod, inp, _out):
                x = inp[0].detach().reshape(-1, inp[0].shape[-1]).to(torch.float32)
                hessians[name] += 2.0 * (x.t() @ x)
                counts[name] += x.shape[0]
            return hook

        handles = [m.register_forward_hook(make_hook(n)) for n, m in linears.items()]
        mlp_in: list[torch.Tensor] = []
        handles.append(block.mlp.register_forward_hook(
            lambda _m, inp, _o: mlp_in.append(inp[0].detach()) if len(mlp_in) < MLP_ERR_SAMPLES else None))
        with torch.no_grad():
            for i in range(NSAMPLES):
                block(hidden[i:i + 1].to(device), **cached_kwargs)
        for h in handles:
            h.remove()
        with torch.no_grad():
            mlp_ref = [block.mlp(x).float() for x in mlp_in]
        pr = _prune_mlp(block, li, hessians, counts, int(plan[li]["keep"])) if li in plan else None
        if pr is not None:
            kp = f"model.language_model.layers.{li}.mlp"
            compressed[kp + KEEP_SUFFIX] = torch.from_numpy(
                __import__("numpy").packbits(pr["mask"].cpu().numpy().astype("uint8")))
        pa = _attn_prune(block, li, hessians, counts)
        for lname, (_w, _h, _ax, amask) in pa.items():
            compressed[f"model.language_model.layers.{li}.{lname}.weight{KEEP_SUFFIX}"] = torch.from_numpy(
                __import__("numpy").packbits(amask.cpu().numpy().astype("uint8")))

        for lname, mod in linears.items():
            full = f"model.language_model.layers.{li}.{lname}.weight"
            w = mod.weight.detach().to(torch.float32)
            h = hessians[lname] / max(counts[lname], 1)
            pruned = pr is not None and lname in pr
            if pruned:
                w, hp = pr[lname]
                if hp is not None:
                    h = hp / max(counts[lname], 1)
            apruned = lname in pa
            if apruned:
                w, hp, a_axis, amask = pa[lname]
                if hp is not None:
                    h = hp / max(counts[lname], 1)
            if USE_ROTATION:
                w = _rotate(w, full, inverse=False)
                h = _rotate_hessian(h, full)
            kind = ".".join(full.split(".")[4:-1])
            rot = "both" if USE_ROTATION else "none"
            if pruned:
                k, V = int(plan[li]["k"]), int(plan[li].get("V", 2))
                res = quantize_matrix_trellis(w, h, k, V, tag=f"L{li}.{lname}.pruned")
                _store_trellis(compressed, full, res)
                meta[full] = {"shape": tuple(w.shape), "trellis": (res["L"], k, V, res["tile"]), "rotate": rot,
                              "prune": {"key": f"model.language_model.layers.{li}.mlp{KEEP_SUFFIX}",
                                        "axis": 1 if lname == "mlp.down_proj" else 0,
                                        "full_shape": tuple(mod.weight.shape)}}
                stats[full] = {"rate": k / V, "n": w.numel(), "keep": int(plan[li]["keep"])}
                deq = res["Y"] * res["step"].unsqueeze(1)
            elif apruned:
                base = TRELLIS[kind][0] / TRELLIS[kind][1] if kind in TRELLIS else _rate_for(full)
                opt = _equal_cost(kind, base, w.numel() / mod.weight.numel())
                pmeta = {"key": full + KEEP_SUFFIX, "axis": a_axis, "full_shape": tuple(mod.weight.shape)}
                if opt[0] == "trellis":
                    k, V = opt[1], opt[2]
                    res = quantize_matrix_trellis(w, h, k, V, tag=f"L{li}.{lname}.apruned")
                    _store_trellis(compressed, full, res)
                    meta[full] = {"shape": tuple(w.shape), "trellis": (res["L"], k, V, res["tile"]), "rotate": rot,
                                  "prune": pmeta}
                    stats[full] = {"rate": k / V, "n": w.numel(), "keep_frac": w.numel() / mod.weight.numel()}
                    deq = res["Y"] * res["step"].unsqueeze(1)
                else:
                    res = quantize_matrix(w, h, [opt[1]], tag=f"L{li}.{lname}.apruned")
                    _store(compressed, full, res)
                    meta[full] = {"shape": tuple(w.shape), "classes": 1, "rotate": rot, "prune": pmeta}
                    stats[full] = {"rate": opt[1], "H": res["ents"][0], "n": w.numel(),
                                   "keep_frac": w.numel() / mod.weight.numel()}
                    deq = _dequant(res["codes"], res["step"], res["luts"], res["rowclass"])
            elif (kind in TRELLIS or (li, kind) in RATE_OVERRIDE) and not (li in EARLY_LAYERS and EARLY_BOOST > 0):
                k, V = RATE_OVERRIDE.get((li, kind)) or TRELLIS[kind]
                res = quantize_matrix_trellis(w, h, k, V, tag=f"L{li}.{lname}")
                _store_trellis(compressed, full, res)
                meta[full] = {"shape": tuple(mod.weight.shape), "trellis": (res["L"], k, V, res["tile"]), "rotate": rot}
                stats[full] = {"rate": k / V, "n": w.numel()}
                deq = res["Y"] * res["step"].unsqueeze(1)
            else:
                rate = _rate_for(full)
                res = quantize_matrix(w, h, [rate], tag=f"L{li}.{lname}")
                _store(compressed, full, res)
                meta[full] = {"shape": tuple(mod.weight.shape), "classes": 1, "rotate": rot}
                stats[full] = {"rate": rate, "H": res["ents"][0], "n": w.numel()}
                deq = _dequant(res["codes"], res["step"], res["luts"], res["rowclass"])
            if USE_ROTATION:
                deq = _rotate(deq, full, inverse=True)
            if pruned:
                fullw = torch.zeros(mod.weight.shape, dtype=torch.float32, device=deq.device)
                if lname == "mlp.down_proj":
                    fullw[:, pr["idx"]] = deq
                else:
                    fullw[pr["idx"]] = deq
                deq = fullw
            if apruned:
                fullw = torch.zeros(mod.weight.shape, dtype=torch.float32, device=deq.device)
                if a_axis == 1:
                    fullw[:, amask] = deq
                else:
                    fullw[amask] = deq
                deq = fullw
            mod.weight.data = deq.to(device=device, dtype=torch.bfloat16)
            del hessians[lname], res, deq

        with torch.no_grad():
            num = sum(float((block.mlp(x).float() - r).pow(2).sum()) for x, r in zip(mlp_in, mlp_ref))
            den = sum(float(r.pow(2).sum()) for r in mlp_ref)
            stats[f"layer{li}.mlp_rel_err"] = num / max(den, 1e-30)
            print(f"[mlperr] L{li} keep={plan[li]['keep'] if li in plan else 'all'} "
                  f"k={plan[li]['k'] if li in plan else '-'} V={plan[li].get('V', 2) if li in plan else '-'} rel_err {num / max(den, 1e-30):.5f}", flush=True)
        del mlp_in, mlp_ref, pr, pa
        with torch.no_grad():
            for i in range(NSAMPLES):
                out = block(hidden[i:i + 1].to(device), **cached_kwargs)
                hidden[i] = (out[0] if isinstance(out, tuple) else out).squeeze(0).cpu()

        layers[li] = block.cpu()
        del block, hessians
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
        print(f"[compress] block {li + 1}/{len(layers)} done", flush=True)

    # --- tied embedding: frequency-aware rows, lm_head Hessian ----------------
    full_sd = model.state_dict()
    tied = _tied_alias_keys(model, full_sd)
    norm = lm.norm.to(device)
    hl = torch.zeros(hidden_size, hidden_size, dtype=torch.float32, device=device)
    with torch.no_grad():
        for i in range(NSAMPLES):
            x = norm(hidden[i:i + 1].to(device)).reshape(-1, hidden_size).float()
            hl += x.t() @ x
    hl /= NSAMPLES * SEQLEN
    norm.cpu()
    hb = hl / hl.diagonal().mean() + EMB_HESS_BLEND * torch.eye(hidden_size, device=device)

    emb = full_sd[EMB_KEY].detach().to(device=device, dtype=torch.float32)
    tc = torch.load(TOKEN_COUNTS)["counts"]
    seen = torch.zeros(emb.shape[0], dtype=torch.bool)
    seen[: tc.numel()] = tc[: emb.shape[0]] > 0
    # class 0 = seen (high rate), class 1 = unseen (low rate)
    rowclass = (~seen).long().to(device)
    w = _rotate(emb, EMB_KEY, inverse=False, cols_only=True) if USE_ROTATION else emb
    h = _rotate_hessian(hb, EMB_KEY) if USE_ROTATION else hb
    res = quantize_matrix(w, h, [RATE_EMB_SEEN, RATE_EMB_UNSEEN], rowclass=rowclass, tag="embed")
    _store(compressed, EMB_KEY, res)
    meta[EMB_KEY] = {"shape": tuple(emb.shape), "classes": 2, "rotate": "cols" if USE_ROTATION else "none"}
    n_seen = int(seen.sum())
    stats[EMB_KEY] = {"rate": [RATE_EMB_SEEN, RATE_EMB_UNSEEN], "H": res["ents"], "n_seen": n_seen}
    print(f"[compress] embedding: {n_seen} seen rows @ {res['ents'][0]:.3f}, "
          f"{emb.shape[0] - n_seen} unseen @ {res['ents'][1]:.3f}", flush=True)
    del emb, w, res
    if device == "cuda":
        torch.cuda.empty_cache()

    fp32_src = _fp32_tensors(ckpt_dir)
    for name, tensor in full_sd.items():
        if name not in meta and name not in tied:
            src = fp32_src.get(name)
            compressed[name] = (src if src is not None else tensor.detach().cpu()).contiguous()

    torch.save(
        {
            "format": "tenpct_v1",
            "recipe": "ecsq_gptq_rht_lut_v1",
            "model_name": model_name,
            "hadamard_block": HADAMARD_BLOCK,
            "rotation_seed": ROTATION_SEED,
            "code_offset": CODE_OFFSET,
            "rates": {**RATES, "emb_seen": RATE_EMB_SEEN, "emb_unseen": RATE_EMB_UNSEEN,
                      "scale": RATE_SCALE, "early_boost": EARLY_BOOST,
                      "trellis": TRELLIS, "trellis_L": TRELLIS_L,
                      "prune": {str(k): v for k, v in plan.items()}, "prune_score": PRUNE_SCORE},
            "coder": "range_v1",
            "meta": meta,
            "stats": stats,
            "tied_aliases": sorted(tied),
            "state_dict": compressed,
        },
        out_dir / "compressed.pt",
    )
    _copy_sidecars(ckpt_dir, out_dir)

    coded = sum(v.numel() * v.element_size() for k, v in compressed.items() if PACKED_SUFFIX in k)
    n_q = sum(math.prod(m["shape"]) for m in meta.values())
    print(f"[compress] quantized {len(meta)} tensors ({n_q:,} params -> "
          f"{coded * 8 / max(n_q, 1):.3f} coded bits/weight)", flush=True)
