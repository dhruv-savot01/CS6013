"""Restore a mixed-precision entropy-coded checkpoint to dense fp16.

Self-contained (does not import from ``compression/``): the rotation and
packing primitives are small, and duplicating them keeps compression and
decompression independently readable.

Checkpoint layout produced by ``compress.py``:
  model.safetensors  -- packed/entropy-coded code tensors, per-group scales,
                        and every unquantized tensor passed through
  quant_config.json  -- per-tensor {shape, bits, packed_shape}, rotation seed,
                        group size, entropy flag, tied aliases
"""
from __future__ import annotations

import json
import zlib
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoModelForImageTextToText

PACKED_SUFFIX = ".__q"
SCALE_SUFFIX = ".__scale"
FORMAT_VERSION = "mixed_entropy_mm_v1"


# ---------------------------------------------------------------------------
# Randomized Hadamard transform (must match compression/quantize.py exactly)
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


def _tensor_seeds(name: str, rotation_seed: int) -> tuple[int, int]:
    acc = 0
    for ch in name.encode("utf-8"):
        acc = (acc * 131 + ch) & 0xFFFFFFFF
    return (rotation_seed ^ acc) & 0x7FFFFFFF, (rotation_seed ^ acc ^ 0xA5A5A5) & 0x7FFFFFFF


def _rotate_inverse(w: torch.Tensor, name: str, rotation_seed: int, had_block: int) -> torch.Tensor:
    out_dim, in_dim = w.shape
    b_out = _largest_pow2_divisor(out_dim, had_block)
    b_in = _largest_pow2_divisor(in_dim, had_block)
    s_out, s_in = _tensor_seeds(name, rotation_seed)
    d_u = _signs(out_dim, s_out, w.device, w.dtype).unsqueeze(1)
    d_v = _signs(in_dim, s_in, w.device, w.dtype).unsqueeze(0)

    w = _fwht_lastdim(w, b_in)
    w = _fwht_lastdim(w.t().contiguous(), b_out).t().contiguous()
    return w * d_u * d_v


# ---------------------------------------------------------------------------
# Code unpacking + entropy decoding
# ---------------------------------------------------------------------------


def _unpack_codes(packed: torch.Tensor, shape: tuple[int, int], bits: int) -> torch.Tensor:
    """Codes are stored two-per-byte (nibbles) for every width <= 4."""
    qmin = -(2 ** (bits - 1))
    out_dim, in_dim = shape
    lo = (packed & 0x0F).to(torch.int16)
    hi = (packed >> 4).to(torch.int16)
    u = torch.stack([lo, hi], dim=2).reshape(out_dim, -1)[:, :in_dim]
    return (u + qmin).to(torch.float32)


def _decode(blob: torch.Tensor, packed_shape: tuple[int, int], entropy_coded: bool) -> torch.Tensor:
    if not entropy_coded:
        return blob.reshape(packed_shape)
    raw = zlib.decompress(bytes(blob.cpu().numpy().tobytes()))
    return torch.frombuffer(bytearray(raw), dtype=torch.uint8).clone().reshape(packed_shape)


def _dequantize_codes(packed: torch.Tensor, scale: torch.Tensor,
                      shape: tuple[int, int], group: int, bits: int) -> torch.Tensor:
    out_dim, in_dim = shape
    q = _unpack_codes(packed, shape, bits)
    g = group if in_dim % group == 0 else in_dim
    q = q.reshape(out_dim, in_dim // g, g)
    return (q * scale.to(torch.float32).unsqueeze(-1)).reshape(out_dim, in_dim)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def decompress(model_name: str, checkpoint_path: str, output_path: str) -> None:
    """Read the compressed checkpoint directory at ``checkpoint_path`` and write
    a dense fp16 Hugging Face checkpoint to ``output_path``."""
    ckpt_dir = Path(checkpoint_path)
    quant_config = json.loads((ckpt_dir / "quant_config.json").read_text())
    if quant_config.get("format") != FORMAT_VERSION:
        raise ValueError(
            f"Unexpected checkpoint format: {quant_config.get('format')!r}; "
            f"expected {FORMAT_VERSION!r}")

    meta = quant_config["meta"]
    group = quant_config["group_size"]
    rotated = quant_config["rotation"]
    rotation_seed = quant_config["rotation_seed"]
    had_block = quant_config["hadamard_block"]
    entropy_coded = quant_config.get("entropy_coded", True)
    tied = set(quant_config.get("tied_aliases", ()))

    compressed: dict[str, torch.Tensor] = {}
    with safe_open(str(ckpt_dir / "model.safetensors"), framework="pt") as f:
        for key in f.keys():
            compressed[key] = f.get_tensor(key)

    model = AutoModelForImageTextToText.from_pretrained(
        model_name, dtype=torch.float16, device_map="cpu", trust_remote_code=True)
    original = model.state_dict()

    restored: dict[str, torch.Tensor] = {}
    for name, orig in original.items():
        if name in tied:
            continue  # rebuilt by tie_weights() below
        if name in meta:
            m = meta[name]
            shape, bits = tuple(m["shape"]), m["bits"]
            packed = _decode(compressed[name + PACKED_SUFFIX],
                             tuple(m["packed_shape"]), entropy_coded)
            w = _dequantize_codes(packed, compressed[name + SCALE_SUFFIX], shape, group, bits)
            if rotated:
                w = _rotate_inverse(w, name, rotation_seed, had_block)
            restored[name] = w.to(orig.dtype)
        elif name in compressed:
            restored[name] = compressed[name].to(orig.dtype)
        else:
            raise KeyError(f"Parameter '{name}' missing from compressed checkpoint")

        if restored[name].shape != orig.shape:
            raise ValueError(
                f"Shape mismatch for '{name}': restored "
                f"{tuple(restored[name].shape)} vs original {tuple(orig.shape)}")

    missing, unexpected = model.load_state_dict(restored, strict=False)
    stray = [k for k in missing if k not in tied]
    if stray or unexpected:
        raise RuntimeError(
            f"load_state_dict mismatch: missing={stray} unexpected={list(unexpected)}")
    model.tie_weights()

    out = Path(output_path)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)

    for fname in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                  "vocab.json", "merges.txt", "chat_template.jinja",
                  "preprocessor_config.json", "video_preprocessor_config.json"):
        src = ckpt_dir / fname
        if src.exists():
            (out / fname).write_bytes(src.read_bytes())

    print(f"[decompress] restored fp16 model saved to {out}", flush=True)
    del model, original, restored, compressed
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# Backwards-compatible alias: the entry point in decompress.py imports this name.
decompress_checkpoint = decompress
