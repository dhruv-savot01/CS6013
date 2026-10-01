"""Near-lossless GPTQ at 7-8 bits with range-coded codes (40% tier).

Recipe (defaults; each overridable by env var for ablations):
    attention projections -> GPTQ, qmax CS6013_QMAX_ATTN (127, "8 bit")
    MLP projections       -> GPTQ, qmax CS6013_QMAX_MLP  (63,  "7 bit")
    tied embedding        -> RTN,  qmax CS6013_QMAX_EMB  (63,  "7 bit")
    scales                -> one fp16 step per output row (CS6013_GROUP)
    rotation              -> off (CS6013_ROTATE=1 turns RHT on)
    codes                 -> one per byte, static range coding per tensor
    fp32 tensors          -> linear_attn.A_log / linear_attn.norm kept fp32

Why no rotation: RHT makes weight blocks close to i.i.d. Gaussian, which
*maximizes* code entropy for a given step, so it fights the entropy coder.

Why qmax and not a bit width: once codes are entropy-coded the rate is set by
the step size (about log2(qmax) + const bits), so any integer qmax <= 127
gives a usable rate between the power-of-two widths.

References: Frantar et al., GPTQ (arXiv:2210.17323); Gish & Pierce,
"Asymptotically efficient quantizing" (IEEE T-IT 1968) for uniform step +
entropy coding; constriction range coder (github.com/bamler-lab/constriction).
"""

from __future__ import annotations

import gc
import os
from pathlib import Path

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
USE_ROTATION = os.environ.get("CS6013_ROTATE", "0") != "0"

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
    scale = blk.abs().amax(dim=2).clamp(min=1e-8) / sdiv
    q = torch.round(blk / scale.unsqueeze(-1)).clamp(qmin, qmax)
    return q.reshape(out_dim, in_dim).to(torch.int8), scale.to(torch.float16)


# ---------------------------------------------------------------------------
# GPTQ
# ---------------------------------------------------------------------------


def _gptq_quantize(
    w: torch.Tensor, h: torch.Tensor, group: int, qmax: int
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


def compress_checkpoint(model_name: str, checkpoint_path: str, output_path: str) -> None:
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
            qmax = _qmax_for(full)
            w = mod.weight.detach().to(torch.float32)
            h = hessians[lname] / max(counts[lname], 1)

            if USE_ROTATION:
                w = _rotate(w, full, inverse=False)
                h = _rotate_hessian(h, full)

            packed, scale = _gptq_quantize(w, h, GROUP_SIZE, qmax)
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

    if QMAX_EMB and EMB_KEY in full_sd and EMB_KEY not in meta:
        emb = full_sd[EMB_KEY].detach().to(torch.float32)
        q, scale = _quantize_rtn(emb, EMB_KEY, GROUP_SIZE, QMAX_EMB)
        packed = _pack_codes(q, QMAX_EMB)
        compressed[EMB_KEY + PACKED_SUFFIX], compressed[EMB_KEY + HIST_SUFFIX] = rangecode.encode(packed)
        compressed[EMB_KEY + SCALE_SUFFIX] = scale
        meta[EMB_KEY] = (tuple(emb.shape), QMAX_EMB, tuple(packed.shape))
        print(f"[compress] embedding {tuple(emb.shape)} -> qmax {QMAX_EMB}", flush=True)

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
            "model_name": model_name,
            "rotation": USE_ROTATION,
            "hadamard_block": HADAMARD_BLOCK,
            "group_size": GROUP_SIZE,
            "rotation_seed": ROTATION_SEED,
            "entropy_coded": USE_ENTROPY,
            "qmax": {"attn": QMAX_ATTN, "mlp": QMAX_MLP, "emb": QMAX_EMB},
            "coder": "range_v1",
            "meta": meta,
            "tied_aliases": sorted(tied),
            "state_dict": compressed,
        },
        out_dir / "compressed.pt",
    )
    _copy_sidecars(ckpt_dir, out_dir)

    n_q = sum(s[0][0] * s[0][1] for s in meta.values())
    coded = sum(v.numel() * v.element_size() for k, v in compressed.items() if k.endswith(PACKED_SUFFIX))
    print(
        f"[compress] qmax attn={QMAX_ATTN} mlp={QMAX_MLP} emb={QMAX_EMB} "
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
