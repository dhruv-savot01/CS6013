"""ECSQ + GPTQ + RHT with sensitivity-allocated rates (20% tier, stage 1).

Each linear weight is rotated (randomized Hadamard), then GPTQ-quantized on
a uniform grid whose step is alpha * RMS(row). alpha is solved per tensor so
the codes' order-0 entropy hits that tensor type's target rate, and the codes
are range-coded, so storage tracks the target. This is entropy-constrained
scalar quantization (ECSQ): at matched entropy it beats a clamped INT3 grid
(measured: 2.1x lower output error than the old amax/3 INT3 path).

Target rates (bits/weight) come from measured end-to-end KL sensitivity per
tensor type, allocated by reverse water-filling under a 3.20 b/w all-in
budget. Overrides: CS6013_RATE_SCALE multiplies every rate except the 8-bit
a/b gates.

References: GPTQ (arXiv:2210.17323); QuIP#/RHT (arXiv:2402.04396); ECSQ
(Chou, Lookabaugh & Gray, IEEE T-IT 1989; Gish & Pierce, IEEE T-IT 1968);
math-trace calibration (arXiv:2504.04823); sensitivity on Gated DeltaNet
gates (arXiv:2609.04098); constriction range coder.
"""

from __future__ import annotations

import gc
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForImageTextToText

from . import rangecode
from .calibration import load_calibration

BITS_ATTN = int(os.environ.get("CS6013_BITS_ATTN", 8))
BITS_MLP = int(os.environ.get("CS6013_BITS_MLP", 7))
BITS_EMB = int(os.environ.get("CS6013_BITS_EMB", 7))
# The grid is symmetric, codes in [-qmax, qmax] with step = row amax / qmax.
# With entropy coding the rate follows log2(qmax), not a power-of-two width,
# so qmax may be any integer <= 127 (e.g. 90 ~ "7.5 bits").
QMAX_ATTN = int(os.environ.get("CS6013_QMAX_ATTN", 2 ** (BITS_ATTN - 1) - 1))
QMAX_MLP = int(os.environ.get("CS6013_QMAX_MLP", 2 ** (BITS_MLP - 1) - 1))
QMAX_EMB = int(os.environ.get("CS6013_QMAX_EMB", 2 ** (BITS_EMB - 1) - 1))
USE_ENTROPY = True
USE_ROTATION = os.environ.get("CS6013_ROTATE", "1") != "0"

HADAMARD_BLOCK = 128
# group >= in_features means one step per output row (1 << 20 exceeds every dim)
GROUP_SIZE = int(os.environ.get("CS6013_GROUP", 1 << 20))
NSAMPLES = 128
SEQLEN = 2048

ROTATION_SEED = 0x5EED
PERCDAMP = 0.01
GPTQ_BLOCKSIZE = 128

PACKED_SUFFIX = ".__q"
SCALE_SUFFIX = ".__scale"
HIST_SUFFIX = ".__hist"
EMB_KEY = "model.language_model.embed_tokens.weight"

# Config/tokenizer sidecar files copied verbatim so decompress.py can rebuild
# the model architecture from --checkpoint_path alone, with no network access.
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


def _qrange(qmax: int) -> tuple[int, int, float]:
    return -qmax, qmax, float(qmax)


def _qmax_for(name: str) -> int:
    return QMAX_MLP if ".mlp." in name else QMAX_ATTN


# Target order-0 entropy (bits/weight) per tensor type.
RATE_SCALE = float(os.environ.get("CS6013_RATE_SCALE", 1.0))
RATES = {
    # rev 2: +0.25 MLP, +0.2 lin-attn qkv/z, paid for by the freq-aware embedding
    "mlp.gate_proj": 3.25,
    "mlp.up_proj": 3.25,
    "mlp.down_proj": 3.35,
    "linear_attn.in_proj_qkv": 3.3,
    "linear_attn.in_proj_z": 3.2,
    "linear_attn.in_proj_a": 8.0,
    "linear_attn.in_proj_b": 8.0,
    "linear_attn.out_proj": 3.75,
    "self_attn.q_proj": 3.25,
    "self_attn.k_proj": 4.5,
    "self_attn.v_proj": 4.5,
    "self_attn.o_proj": 4.0,
}
RATE_EMB = float(os.environ.get("CS6013_RATE_EMB", 3.0))
# frequency-aware embedding (used when compression/emb_seen_mask.bin exists)
RATE_EMB_HI = float(os.environ.get("CS6013_RATE_EMB_HI", 3.1))
RATE_EMB_LO = float(os.environ.get("CS6013_RATE_EMB_LO", 1.7))
EARLY_LAYERS = (0, 1)
EARLY_BOOST = 0.5


def _rate_for(name: str) -> float:
    if name == EMB_KEY:
        return RATE_EMB * RATE_SCALE
    parts = name.split(".")
    li = int(parts[3])
    kind = ".".join(parts[4:-1])
    r = RATES[kind]
    if r >= 8.0:
        return r
    return (r + (EARLY_BOOST if li in EARLY_LAYERS else 0.0)) * RATE_SCALE


def _entropy_bits(q: torch.Tensor) -> float:
    vals, counts = torch.unique(q, return_counts=True)
    p = counts.double() / counts.sum()
    return float(-(p * torch.log2(p)).sum())


def _solve_row_step(w: torch.Tensor, rate: float) -> torch.Tensor:
    """Per-row step alpha * RMS(row), alpha bisected so RTN codes on (a
    sample of) the rows have order-0 entropy ``rate``. GPTQ changes the code
    histogram only slightly, so the coded size lands close to the target."""
    rms = w.pow(2).mean(dim=1, keepdim=True).sqrt().clamp(min=1e-12)
    x = w / rms
    if x.shape[0] > 1024:
        idx = torch.linspace(0, x.shape[0] - 1, 1024, device=x.device).long()
        x = x[idx]
    lo, hi = 1e-3, 64.0  # log-space bisection on alpha
    for _ in range(40):
        mid = (lo * hi) ** 0.5
        h = _entropy_bits(torch.round(x / mid).clamp(-127, 127))
        if h > rate:
            lo = mid
        else:
            hi = mid
    alpha = (lo * hi) ** 0.5
    return (alpha * rms.squeeze(1)).to(torch.float32)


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


def _rotate(w: torch.Tensor, name: str, inverse: bool) -> torch.Tensor:
    out_dim, in_dim = w.shape
    b_out = _largest_pow2_divisor(out_dim, HADAMARD_BLOCK)
    b_in = _largest_pow2_divisor(in_dim, HADAMARD_BLOCK)
    s_out, s_in = _tensor_seeds(name)
    d_u = _signs(out_dim, s_out, w.device, w.dtype).unsqueeze(1)
    d_v = _signs(in_dim, s_in, w.device, w.dtype).unsqueeze(0)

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
# Code packing + entropy coding
# ---------------------------------------------------------------------------


def _pack_codes(q: torch.Tensor, qmax: int) -> torch.Tensor:
    """Codes in [-qmax, qmax] -> uint8 with a fixed +128 offset, one per byte.
    The range coder prices the byte alphabet by its histogram, so packing
    narrower codes more densely would gain nothing."""
    _ = qmax
    return (q.to(torch.int16) + 128).to(torch.uint8).contiguous()


def _quantize_rtn(w: torch.Tensor, name: str, group: int, qmax: int):
    """Rotate + group-wise RTN. Used for the embedding, which has no Hessian."""
    qmin, qmax, sdiv = _qrange(qmax)
    out_dim, in_dim = w.shape
    x = _rotate(w, name, inverse=False) if USE_ROTATION else w
    g = group if in_dim % group == 0 else in_dim
    blk = x.reshape(out_dim, in_dim // g, g)
    if g == in_dim:
        scale = _solve_row_step(x, _rate_for(name)).reshape(out_dim, 1)
    else:
        scale = blk.abs().amax(dim=2).clamp(min=1e-8) / sdiv
    q = torch.round(blk / scale.unsqueeze(-1)).clamp(qmin, qmax)
    return q.reshape(out_dim, in_dim).to(torch.int8), scale.to(torch.float16)


# ---------------------------------------------------------------------------
# GPTQ
# ---------------------------------------------------------------------------


def _gptq_quantize(
    w: torch.Tensor, h: torch.Tensor, group: int, qmax: int,
    row_step: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Hessian-aware quantization of one layer (GPTQ/LDLQ)."""
    qmin, qmax, sdiv = _qrange(qmax)
    out_dim, in_dim = w.shape
    w = w.clone()
    g = group if in_dim % group == 0 else in_dim

    dead = torch.diag(h) == 0
    h[dead, dead] = 1.0
    w[:, dead] = 0.0

    base_damp = PERCDAMP * torch.mean(torch.diag(h)).clamp(min=1e-8)
    diag = torch.arange(in_dim, device=h.device)
    hinv = None
    for mult in (1.0, 10.0, 100.0, 1000.0):
        trial = h.clone()
        trial[diag, diag] += base_damp * mult
        try:
            c = torch.linalg.cholesky(trial)
            hinv = torch.linalg.cholesky(torch.cholesky_inverse(c), upper=True)
            break
        except Exception:  # noqa: BLE001 - torch raises _LinAlgError subclasses
            continue
    if hinv is None:
        raise RuntimeError("Hessian failed to factorize even at 1000x damping")

    q_out = torch.zeros(out_dim, in_dim, dtype=torch.int8, device=w.device)
    scales = torch.zeros(out_dim, in_dim // g, dtype=torch.float32, device=w.device)

    for i1 in range(0, in_dim, GPTQ_BLOCKSIZE):
        i2 = min(i1 + GPTQ_BLOCKSIZE, in_dim)
        count = i2 - i1
        w1 = w[:, i1:i2].clone()
        q1 = torch.zeros_like(w1, dtype=torch.int8)
        err1 = torch.zeros_like(w1)
        hinv1 = hinv[i1:i2, i1:i2]

        for j in range(count):
            col = i1 + j
            if col % g == 0:
                if row_step is not None:
                    scales[:, col // g] = row_step
                else:
                    blk = w[:, col : col + g]
                    scales[:, col // g] = blk.abs().amax(dim=1).clamp(min=1e-8) / sdiv

            s = scales[:, col // g]
            d = hinv1[j, j]
            wj = w1[:, j]
            qj = torch.round(wj / s).clamp(qmin, qmax)
            q1[:, j] = qj.to(torch.int8)

            err = (wj - qj * s) / d
            w1[:, j:] -= err.unsqueeze(1) * hinv1[j, j:].unsqueeze(0)
            err1[:, j] = err

        q_out[:, i1:i2] = q1
        if i2 < in_dim:
            w[:, i2:] -= err1 @ hinv[i1:i2, i2:]

    return _pack_codes(q_out.cpu(), qmax), scales.to(torch.float16).cpu()


# ---------------------------------------------------------------------------
# Submission interface
# ---------------------------------------------------------------------------


def _block_linears(block: nn.Module) -> dict[str, nn.Linear]:
    return {n: m for n, m in block.named_modules() if isinstance(m, nn.Linear)}


def _tied_alias_keys(model: nn.Module, state_dict: dict) -> set[str]:
    """Keys that alias another entry (e.g. tied lm_head/embed_tokens) rather
    than being distinct storage; state_dict() lists both, so skip one at
    compress time and rebuild it with tie_weights() at restore."""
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


def quantize_checkpoint(model_name: str, checkpoint_path: str, output_path: str) -> None:
    """Compress the local base-model checkpoint at ``checkpoint_path`` into a
    self-contained directory at ``output_path``: config/tokenizer sidecars
    (copied verbatim) plus ``compressed.pt`` (packed, entropy-coded codes).

    ``model_name`` is stored for identification only; it is never used to
    fetch anything over the network.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_dir = Path(checkpoint_path)
    out_dir = Path(output_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = AutoModelForImageTextToText.from_pretrained(
        str(ckpt_dir), dtype=torch.bfloat16, device_map="cpu", trust_remote_code=True)
    model.eval()
    model.config.use_cache = False

    calib = load_calibration(str(ckpt_dir), NSAMPLES, SEQLEN)
    layers = model.model.language_model.layers
    compressed: dict[str, torch.Tensor] = {}
    meta: dict[str, tuple] = {}

    # --- seed the activations flowing into block 0 -------------------------
    model.model.language_model.embed_tokens = model.model.language_model.embed_tokens.to(device)
    if hasattr(model.model.language_model, "rotary_emb"):
        model.model.language_model.rotary_emb = model.model.language_model.rotary_emb.to(device)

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
    model.model.language_model.embed_tokens = model.model.language_model.embed_tokens.cpu()
    if device == "cuda":
        torch.cuda.empty_cache()

    # --- quantize block by block ------------------------------------------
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
        with torch.no_grad():
            for i in range(NSAMPLES):
                block(hidden[i:i + 1].to(device), **cached_kwargs)
        for h in handles:
            h.remove()

        for lname, mod in linears.items():
            full = f"model.language_model.layers.{li}.{lname}.weight"
            qmax = 127  # clamp only; the ECSQ step sets the rate
            w = mod.weight.detach().to(torch.float32)
            h = hessians[lname] / max(counts[lname], 1)

            if USE_ROTATION:
                w = _rotate(w, full, inverse=False)
                h = _rotate_hessian(h, full)

            rate = _rate_for(full)
            # An 8-bit entropy target is unreachable inside the +-127 clamp: the
            # alpha bisection collapses to its floor and clips the row to
            # +-0.127 RMS (measured relerr 0.94 on linear_attn.in_proj_a/b, the
            # most sensitive tensors). Use plain per-row absmax INT8 there.
            row_step = None if rate >= 8.0 else _solve_row_step(w, rate)
            packed, scale = _gptq_quantize(w, h, GROUP_SIZE, qmax, row_step=row_step)
            compressed[full + PACKED_SUFFIX], compressed[full + HIST_SUFFIX] = rangecode.encode(packed)
            compressed[full + SCALE_SUFFIX] = scale
            meta[full] = (tuple(mod.weight.shape), qmax, tuple(packed.shape))

            # write the quantized weight back so later blocks calibrate
            # against the activations the compressed model will actually
            # produce
            deq = _dequantize_codes(packed, scale, tuple(mod.weight.shape), GROUP_SIZE, qmax)
            if USE_ROTATION:
                deq = _rotate(deq.to(device), full, inverse=True)
            mod.weight.data = deq.to(device=device, dtype=torch.bfloat16)

            del hessians[lname]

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

    # --- the tied embedding ------------------------------------------------
    full_sd = model.state_dict()
    tied = _tied_alias_keys(model, full_sd)

    unrotated: list[str] = []
    mask_file = Path(__file__).with_name("emb_seen_mask.bin")
    if QMAX_EMB and EMB_KEY in full_sd and EMB_KEY not in meta:
        emb = full_sd[EMB_KEY].detach().to(torch.float32)
        if mask_file.is_file() and RATE_EMB_LO > 0:
            # Frequency-aware embedding: rows of tokens that occur in math
            # text (incl. the model's own thinking traces and all special
            # tokens) get RATE_EMB_HI, all other rows RATE_EMB_LO. No rotation:
            # RHT mixes rows in blocks of 128 and would blend the two classes.
            # The two classes are range-coded as separate streams.
            V = emb.shape[0]
            seen = torch.from_numpy(np.unpackbits(np.fromfile(mask_file, dtype=np.uint8))[:V].astype(bool))
            e = emb.to(device)
            step = torch.empty(V, device=device)
            step[seen.to(device)] = _solve_row_step(e[seen.to(device)], RATE_EMB_HI * RATE_SCALE)
            step[~seen.to(device)] = _solve_row_step(e[~seen.to(device)], RATE_EMB_LO * RATE_SCALE)
            q = torch.round(e / step[:, None]).clamp(-127, 127).to(torch.int8).cpu()
            packed = _pack_codes(q, 127)
            compressed[EMB_KEY + PACKED_SUFFIX], compressed[EMB_KEY + HIST_SUFFIX] = rangecode.encode(packed[seen])
            compressed[EMB_KEY + ".__q2"], compressed[EMB_KEY + ".__hist2"] = rangecode.encode(packed[~seen])
            compressed[EMB_KEY + ".__rowmask"] = torch.from_numpy(np.fromfile(mask_file, dtype=np.uint8))
            compressed[EMB_KEY + SCALE_SUFFIX] = step.to(torch.float16).cpu().reshape(V, 1)
            meta[EMB_KEY] = (tuple(emb.shape), 127, tuple(packed.shape))
            unrotated.append(EMB_KEY)
            print(f"[compress] embedding {tuple(emb.shape)} -> freq-aware ECSQ: {int(seen.sum())} seen rows at "
                  f"{RATE_EMB_HI:.2f}, {int((~seen).sum())} at {RATE_EMB_LO:.2f} b/w targets", flush=True)
        else:
            q, scale = _quantize_rtn(emb.to(device), EMB_KEY, GROUP_SIZE, 127)
            q, scale = q.cpu(), scale.cpu()
            packed = _pack_codes(q, 127)
            compressed[EMB_KEY + PACKED_SUFFIX], compressed[EMB_KEY + HIST_SUFFIX] = rangecode.encode(packed)
            compressed[EMB_KEY + SCALE_SUFFIX] = scale
            meta[EMB_KEY] = (tuple(emb.shape), QMAX_EMB, tuple(packed.shape))
            print(f"[compress] embedding {tuple(emb.shape)} -> ECSQ {_rate_for(EMB_KEY):.2f} b/w target", flush=True)

    # Everything else (vision tower, norms, biases, non-tied embeddings)
    # passes through untouched in bf16 -- it is not scored (Track 1 memory
    # accounting excludes visual.* params) and/or too small to matter.
    # Tensors the base checkpoint stores in fp32 (linear_attn.A_log and
    # linear_attn.norm.weight) were downcast when the model was loaded in
    # bf16; pass them through from the safetensors files at full precision.
    fp32_src = _fp32_tensors(ckpt_dir)
    for name, tensor in full_sd.items():
        if name not in meta and name not in tied:
            src = fp32_src.get(name)
            compressed[name] = (src if src is not None else tensor.detach().cpu()).contiguous()
    print(f"[compress] kept {sum(n in compressed for n in fp32_src)} fp32 tensor(s) at fp32", flush=True)

    torch.save(
        {
            "format": "near_lossless_v2",
            "recipe": "ecsq_gptq_rht_v1",
            "model_name": model_name,
            "rotation": USE_ROTATION,
            "hadamard_block": HADAMARD_BLOCK,
            "group_size": GROUP_SIZE,
            "rotation_seed": ROTATION_SEED,
            "entropy_coded": USE_ENTROPY,
            "rates": {**RATES, "emb": RATE_EMB, "emb_hi": RATE_EMB_HI, "emb_lo": RATE_EMB_LO, "scale": RATE_SCALE},
            "coder": "range_v1",
            "meta": meta,
            "tied_aliases": sorted(tied),
            "unrotated": unrotated,
            "state_dict": compressed,
        },
        out_dir / "compressed.pt",
    )
    _copy_sidecars(ckpt_dir, out_dir)

    n_q = sum(s[0][0] * s[0][1] for s in meta.values())
    coded = sum(v.numel() * v.element_size() for k, v in compressed.items() if k.endswith(PACKED_SUFFIX))
    print(
        f"[compress] ECSQ rate_scale={RATE_SCALE} emb={RATE_EMB} "
        f"entropy={'on' if USE_ENTROPY else 'off'} | quantized {len(meta)} tensors "
        f"({n_q:,} params -> {coded * 8 / max(n_q, 1):.3f} coded bits/weight), "
        f"skipped {len(tied)} tied alias(es)"
    )

    del model, compressed
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# Imported by the block loop above to re-dequantize during compression
# (later blocks must calibrate against the activations the compressed model
# will actually produce). Defined here so compression/ has no dependency on
# decompression/.
def _dequantize_codes(
    packed: torch.Tensor, scale: torch.Tensor, shape: tuple[int, int], group: int, qmax: int
) -> torch.Tensor:
    _ = qmax
    out_dim, in_dim = shape
    q = (packed.to(torch.int16) - 128).to(device=scale.device, dtype=torch.float32)
    g = group if in_dim % group == 0 else in_dim
    q = q.reshape(out_dim, in_dim // g, g)
    return (q * scale.to(torch.float32).unsqueeze(-1)).reshape(out_dim, in_dim)
