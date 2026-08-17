"""RHT + INT4 submission: randomized Hadamard incoherence processing, then
group-wise symmetric INT4 round-to-nearest.

This is stage A of the QTIP build-out. It implements only the *incoherence
processing* half of QuIP/QuIP#/QTIP -- no calibration data, no adaptive
rounding, no trellis -- so that the effect of the rotation can be measured in
isolation against the identical quantizer with the rotation switched off.

Why rotation helps
------------------
Quantization step size is set by the largest magnitude in a group:
``scale = max|w| / 7``. LLM weight matrices have outlier channels whose entries
are tens of times the typical magnitude, so the grid stretches to cover them
and the bulk of the weights collapse onto a handful of levels near zero. At 8
bits there are levels to spare and this costs nothing; at 4 bits it is the
dominant error source.

Multiplying by a random orthogonal matrix fixes this. With ``y = H D w`` (H a
normalized Hadamard matrix, D a random +-1 diagonal), each output coordinate is
a random-signed sum of all ``n`` inputs, so ``y_i ~ ||w||/sqrt(n)`` -- the RMS
value -- and ``max|y| / RMS ~ sqrt(2 log n)``. For n=128 that is about 3.1,
versus ratios of 50-100x in the raw weights. A single outlier is smeared across
the whole block instead of dominating it.

Orthogonal transforms preserve error norm, so the smaller error bought in the
rotated space survives the inverse rotation intact, and arrives spread evenly
across the matrix rather than concentrated.

Storage cost of the rotation: **4 bytes** (the PRNG seed). The Hadamard matrix
is never materialized -- it is applied by the fast Walsh-Hadamard butterfly in
O(n log n) -- and the sign diagonal is regenerated from the seed at restore
time. This is the piece that makes incoherence processing free.

Track 1 note
------------
Because the restored checkpoint is dense bf16, the rotation is applied and
undone entirely at compression time and is invisible to inference. No
activation rotation is needed, unlike the QuIP/QuaRot inference path.

Blocking
--------
A Sylvester Hadamard matrix needs a power-of-two order, and Qwen3-4B's
dimensions (2560, 4096, 9728, 1024) are not powers of two. We use a
block-diagonal rotation instead: split each axis into blocks of
``HADAMARD_BLOCK`` and rotate within each block. All the relevant dimensions
are divisible by 128. Mixing within a 128-wide block already attenuates an
outlier by ~sqrt(128) ~ 11x, which captures most of the available benefit.

References
----------
Chee et al., "QuIP: 2-Bit Quantization of Large Language Models With Guarantees"
(arXiv:2307.13304), Sec. 3 -- incoherence processing.
Tseng et al., "QuIP#: Even Better LLM Quantization with Hadamard Incoherence
and Lattice Codebooks" (arXiv:2402.04396), Sec. 3 -- randomized Hadamard
transform replacing QuIP's Kronecker factorization.

Environment overrides
---------------------
``CS6013_ROTATE=0``      disable the rotation (ablation control).
``CS6013_HAD_BLOCK=N``   Hadamard block size (default 128).
``CS6013_GROUP=N``       quantization group size (default 128).
"""

from __future__ import annotations

import os
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM

# int4 symmetric-ish grid: scale from the group amax, clamped to the full
# [-8, 7] two's-complement range so no level is wasted.
QMIN, QMAX = -8, 7
SCALE_DIV = 7.0

HADAMARD_BLOCK = int(os.environ.get("CS6013_HAD_BLOCK", 128))
GROUP_SIZE = int(os.environ.get("CS6013_GROUP", 128))
USE_ROTATION = os.environ.get("CS6013_ROTATE", "1") != "0"

# Base seed for the sign diagonals. Each tensor derives its own two seeds from
# this plus a stable hash of its name, so restore needs only this one integer.
ROTATION_SEED = 0x5EED

PACKED_SUFFIX = ".__q4"
SCALE_SUFFIX = ".__scale"


# ---------------------------------------------------------------------------
# Fast Walsh-Hadamard transform
# ---------------------------------------------------------------------------


def _largest_pow2_divisor(n: int, cap: int) -> int:
    """Largest power of two that divides ``n``, capped at ``cap``."""
    b = 1
    while b * 2 <= cap and n % (b * 2) == 0:
        b *= 2
    return b


def _fwht_lastdim(x: torch.Tensor, block: int) -> torch.Tensor:
    """Normalized block-diagonal Walsh-Hadamard transform along the last axis.

    ``x`` has last dimension divisible by ``block``; each contiguous run of
    ``block`` entries is transformed independently. The result is scaled by
    ``block ** -0.5`` so the transform is orthogonal, hence symmetric and its
    own inverse.
    """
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
    """Deterministic +-1 vector of length ``n`` from ``seed``."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    bits = torch.randint(0, 2, (n,), generator=g, dtype=torch.int8)
    return (bits.to(dtype) * 2 - 1).to(device)


def _tensor_seeds(name: str) -> tuple[int, int]:
    """Two stable per-tensor seeds derived from the global seed and the name."""
    # Deterministic across processes and Python versions (unlike hash()).
    acc = 0
    for ch in name.encode("utf-8"):
        acc = (acc * 131 + ch) & 0xFFFFFFFF
    return (ROTATION_SEED ^ acc) & 0x7FFFFFFF, (ROTATION_SEED ^ acc ^ 0xA5A5A5) & 0x7FFFFFFF


def _rotate(w: torch.Tensor, name: str, inverse: bool) -> torch.Tensor:
    """Apply (or undo) the two-sided randomized Hadamard transform.

    Forward:  ``W' = H_out (D_u W D_v) H_in``
    Inverse:  ``W  = D_u (H_out W' H_in) D_v``

    ``H`` is symmetric and orthogonal, so the same butterfly serves both
    directions; only the order of the sign flips relative to the transform
    changes.
    """
    out_dim, in_dim = w.shape
    b_out = _largest_pow2_divisor(out_dim, HADAMARD_BLOCK)
    b_in = _largest_pow2_divisor(in_dim, HADAMARD_BLOCK)
    s_out, s_in = _tensor_seeds(name)
    d_u = _signs(out_dim, s_out, w.device, w.dtype).unsqueeze(1)
    d_v = _signs(in_dim, s_in, w.device, w.dtype).unsqueeze(0)

    if not inverse:
        w = w * d_u * d_v
        w = _fwht_lastdim(w, b_in)
        w = _fwht_lastdim(w.t().contiguous(), b_out).t().contiguous()
        return w

    w = _fwht_lastdim(w, b_in)
    w = _fwht_lastdim(w.t().contiguous(), b_out).t().contiguous()
    return w * d_u * d_v


# ---------------------------------------------------------------------------
# Group-wise INT4 quantization with 4-bit packing
# ---------------------------------------------------------------------------


def _quantize_int4(w: torch.Tensor, group: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Group-wise symmetric INT4 RTN along the input axis.

    Returns ``(packed_uint8, scales_fp16)``. Two 4-bit codes share each output
    byte, so the stored tensor is half the element count -- this is what makes
    ``count_total_size`` report an honest 4 bits per weight rather than 8.
    """
    out_dim, in_dim = w.shape
    g = group if in_dim % group == 0 else in_dim
    wf = w.detach().to(torch.float32).reshape(out_dim, in_dim // g, g)

    scale = wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / SCALE_DIV
    q = torch.round(wf / scale).clamp(QMIN, QMAX).to(torch.int8)
    q = q.reshape(out_dim, in_dim)

    # Pack pairs of nibbles: low nibble = even index, high nibble = odd index.
    u = (q.to(torch.int16) - QMIN).to(torch.uint8)  # [0, 15]
    if in_dim % 2 == 1:
        u = torch.cat([u, torch.zeros(out_dim, 1, dtype=torch.uint8)], dim=1)
    packed = (u[:, 0::2] | (u[:, 1::2] << 4)).contiguous()

    return packed, scale.squeeze(-1).to(torch.float16).contiguous()


def _dequantize_int4(
    packed: torch.Tensor, scale: torch.Tensor, shape: tuple[int, int], group: int
) -> torch.Tensor:
    """Inverse of :func:`_quantize_int4`, returning fp32."""
    out_dim, in_dim = shape
    lo = (packed & 0x0F).to(torch.int16)
    hi = (packed >> 4).to(torch.int16)
    u = torch.stack([lo, hi], dim=2).reshape(out_dim, -1)[:, :in_dim]
    q = (u + QMIN).to(torch.float32)

    g = group if in_dim % group == 0 else in_dim
    q = q.reshape(out_dim, in_dim // g, g)
    return (q * scale.to(torch.float32).unsqueeze(-1)).reshape(out_dim, in_dim)


# ---------------------------------------------------------------------------
# Submission interface
# ---------------------------------------------------------------------------


def _linear_weight_names(model: nn.Module) -> set[str]:
    names: set[str] = set()
    for module_name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            names.add(f"{module_name}.weight" if module_name else "weight")
    return names


def _tied_alias_keys(model: nn.Module, state_dict: dict) -> set[str]:
    """State-dict keys that are aliases of another entry, not distinct tensors.

    Qwen3 sets ``tie_word_embeddings=True``, so ``lm_head.weight`` and
    ``model.embed_tokens.weight`` are the *same* storage -- yet both keys show
    up in ``state_dict()``. Treating them independently is doubly wrong:

    1. ``lm_head.weight`` matches ``nn.Linear`` and gets quantized while
       ``embed_tokens.weight`` is passed through in bf16, so the payload
       carries two copies of one 389M-param tensor.
    2. ``load_state_dict`` writes both keys into the same storage, so whichever
       key is applied last silently overwrites the other.

    Skip the alias entirely and let ``tie_weights()`` rebuild it at restore.
    """
    tied = getattr(model, "_tied_weights_keys", None) or ()
    keys = set(tied.keys()) if isinstance(tied, dict) else set(tied)
    keys &= set(state_dict)

    # Fall back to storage identity for models that do not declare the attr.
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


def convert_from_hf_checkpoint(
    model_name: str,
    output_path: str,
    sparsity: float = 0.5,
) -> None:
    """Rotate, INT4-quantize, and save every ``nn.Linear`` weight.

    Parameters
    ----------
    model_name:
        HF model id or local path.
    output_path:
        Destination ``torch.save`` file.
    sparsity:
        Accepted for ``eval_submission.py --sparsity`` compatibility. Unused.
    """
    _ = sparsity

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.bfloat16,
        device_map="cpu",
        trust_remote_code=True,
    )
    target_names = _linear_weight_names(model)
    state_dict = model.state_dict()
    tied = _tied_alias_keys(model, state_dict)
    target_names -= tied

    compressed: dict[str, torch.Tensor] = {}
    meta: dict[str, tuple[int, int]] = {}
    n_quant = 0

    for name, tensor in state_dict.items():
        if name in tied:
            continue  # rebuilt by tie_weights() at restore
        if name in target_names and tensor.ndim == 2:
            w = tensor.detach().to(torch.float32)
            if USE_ROTATION:
                w = _rotate(w, name, inverse=False)
            packed, scale = _quantize_int4(w, GROUP_SIZE)
            compressed[name + PACKED_SUFFIX] = packed
            compressed[name + SCALE_SUFFIX] = scale
            meta[name] = tuple(tensor.shape)
            n_quant += tensor.numel()
        else:
            compressed[name] = tensor.detach().cpu().contiguous()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": "rht_int4_group",
            "model_name": model_name,
            "rotation": USE_ROTATION,
            "hadamard_block": HADAMARD_BLOCK,
            "group_size": GROUP_SIZE,
            "rotation_seed": ROTATION_SEED,
            "shapes": meta,
            "tied_aliases": sorted(tied),
            "state_dict": compressed,
        },
        out,
    )

    n_keep = sum(t.numel() for k, t in compressed.items() if k in state_dict)
    bits = 4 + 16.0 / GROUP_SIZE
    print(
        f"[rht_int4] rotation={'on' if USE_ROTATION else 'OFF'} "
        f"had_block={HADAMARD_BLOCK} group={GROUP_SIZE} | "
        f"quantized {len(meta)} Linear weights ({n_quant:,} params @ {bits:.3f} bits), "
        f"kept {n_keep:,} params in bf16, "
        f"skipped {len(tied)} tied alias(es): {sorted(tied)}"
    )

    del model, state_dict, compressed
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def convert_to_hf_checkpoint(
    model_name: str,
    checkpoint_path: str,
    output_path: str,
) -> None:
    """Restore an RHT+INT4 checkpoint into a dense bf16 HF model directory."""
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if payload.get("format") != "rht_int4_group":
        raise ValueError(
            f"Unexpected checkpoint format: {payload.get('format')!r}; "
            "expected 'rht_int4_group'"
        )

    compressed = payload["state_dict"]
    shapes = payload["shapes"]
    group = payload["group_size"]
    rotated = payload["rotation"]

    # Restore has to reproduce the exact rotation used at compression time.
    global HADAMARD_BLOCK, ROTATION_SEED
    HADAMARD_BLOCK = payload["hadamard_block"]
    ROTATION_SEED = payload["rotation_seed"]

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.bfloat16,
        device_map="cpu",
        trust_remote_code=True,
    )
    original = model.state_dict()
    tied = set(payload.get("tied_aliases", ()))

    restored: dict[str, torch.Tensor] = {}
    for name, orig in original.items():
        if name in tied:
            continue  # restored by tie_weights() below
        if name in shapes:
            w = _dequantize_int4(
                compressed[name + PACKED_SUFFIX],
                compressed[name + SCALE_SUFFIX],
                shapes[name],
                group,
            )
            if rotated:
                w = _rotate(w, name, inverse=True)
            restored[name] = w.to(orig.dtype)
        elif name in compressed:
            restored[name] = compressed[name].to(orig.dtype)
        else:
            raise KeyError(f"Parameter '{name}' missing from compressed checkpoint")

        if restored[name].shape != orig.shape:
            raise ValueError(
                f"Shape mismatch for '{name}': restored "
                f"{tuple(restored[name].shape)} vs original {tuple(orig.shape)}"
            )

    missing, unexpected = model.load_state_dict(restored, strict=False)
    stray = [k for k in missing if k not in tied]
    if stray or unexpected:
        raise RuntimeError(f"load_state_dict mismatch: missing={stray} unexpected={list(unexpected)}")
    model.tie_weights()

    out = Path(output_path)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)

    del model, original, restored, compressed
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
