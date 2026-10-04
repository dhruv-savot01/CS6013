"""Reconstruct the dense bf16 checkpoint from the compressed payload.

Runs entirely from local files (``--checkpoint_path``): the model
architecture is rebuilt from the ``config.json`` shipped inside the
compressed checkpoint directory, never by name from the Hugging Face Hub, so
this works with no network access. ``--model_name`` is accepted for
identification only and is not used to fetch anything.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForImageTextToText, AutoTokenizer

from . import rangecode

PACKED_SUFFIX = ".__q"
SCALE_SUFFIX = ".__scale"
HIST_SUFFIX = ".__hist"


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


def _rotate_inverse(w: torch.Tensor, name: str, rotation_seed: int, hadamard_block: int) -> torch.Tensor:
    out_dim, in_dim = w.shape
    b_out = _largest_pow2_divisor(out_dim, hadamard_block)
    b_in = _largest_pow2_divisor(in_dim, hadamard_block)
    s_out, s_in = _tensor_seeds(name, rotation_seed)
    d_u = _signs(out_dim, s_out, w.device, w.dtype).unsqueeze(1)
    d_v = _signs(in_dim, s_in, w.device, w.dtype).unsqueeze(0)

    w = _fwht_lastdim(w, b_in)
    w = _fwht_lastdim(w.t().contiguous(), b_out).t().contiguous()
    return w * d_u * d_v


def _dequantize_codes(
    packed: torch.Tensor, scale: torch.Tensor, shape: tuple[int, int], group: int
) -> torch.Tensor:
    """uint8 codes (offset +128) times per-group fp16 steps."""
    out_dim, in_dim = shape
    q = (packed.to(torch.int16) - 128).to(torch.float32).reshape(out_dim, in_dim)
    g = group if in_dim % group == 0 else in_dim
    q = q.reshape(out_dim, in_dim // g, g)
    return (q * scale.to(torch.float32).unsqueeze(-1)).reshape(out_dim, in_dim)


def decompress_checkpoint(model_name: str, checkpoint_path: str, output_path: str) -> None:
    _ = model_name  # identification only; never used to fetch anything

    ckpt_dir = Path(checkpoint_path)
    out_dir = Path(output_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    payload = torch.load(ckpt_dir / "compressed.pt", map_location="cpu", weights_only=False)
    if payload.get("format") != "near_lossless_v2":
        raise ValueError(f"Unexpected checkpoint format: {payload.get('format')!r}")

    compressed = payload["state_dict"]
    meta = payload["meta"]
    group = payload["group_size"]
    rotated = payload["rotation"]
    hadamard_block = payload["hadamard_block"]
    rotation_seed = payload["rotation_seed"]
    tied = set(payload.get("tied_aliases", ()))
    unrotated = set(payload.get("unrotated", ()))

    # Rebuild the architecture from the local config only -- no Hub access.
    config = AutoConfig.from_pretrained(str(ckpt_dir), trust_remote_code=True)
    model = AutoModelForImageTextToText.from_config(config, trust_remote_code=True)
    model = model.to(torch.bfloat16)
    original = model.state_dict()

    restored: dict[str, torch.Tensor] = {}
    for name, orig in original.items():
        if name in tied:
            continue  # rebuilt by tie_weights() below
        if name in meta:
            shape, _qmax, _packed_shape = meta[name]
            if name + ".__rowmask" in compressed:
                # frequency-aware embedding: two row classes, coded separately
                seen = torch.from_numpy(np.unpackbits(
                    compressed[name + ".__rowmask"].numpy())[:shape[0]].astype(bool))
                n_seen = int(seen.sum())
                packed = torch.empty(shape, dtype=torch.uint8)
                packed[seen] = rangecode.decode(compressed[name + PACKED_SUFFIX], compressed[name + HIST_SUFFIX],
                                                n_seen * shape[1]).reshape(n_seen, shape[1])
                packed[~seen] = rangecode.decode(compressed[name + ".__q2"], compressed[name + ".__hist2"],
                                                 (shape[0] - n_seen) * shape[1]).reshape(-1, shape[1])
            else:
                packed = rangecode.decode(compressed[name + PACKED_SUFFIX],
                                          compressed[name + HIST_SUFFIX], shape[0] * shape[1])
            w = _dequantize_codes(packed, compressed[name + SCALE_SUFFIX], shape, group)
            if rotated and name not in unrotated:
                w = _rotate_inverse(w, name, rotation_seed, hadamard_block)
            restored[name] = w.to(orig.dtype)
        elif name in compressed:
            # keep fp32 passthroughs (A_log, linear_attn norms) at fp32
            t = compressed[name]
            restored[name] = t if t.dtype == torch.float32 else t.to(orig.dtype)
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
        raise RuntimeError(
            f"load_state_dict mismatch: missing={stray} unexpected={list(unexpected)}")
    model.tie_weights()
    params = dict(model.named_parameters())
    for name, t in restored.items():
        if t.dtype == torch.float32 and name in params:
            params[name].data = t.clone()

    # Recovery adapter (int8 rank-r LoRA): W = Q + (alpha / r) * deq(B) @ deq(A).
    lora = payload.get("lora")
    if lora:
        scale = lora["alpha"] / lora["rank"]
        for name in lora["names"]:
            a = compressed[name + ".__lora_A_q"].float() * compressed[name + ".__lora_A_s"].float()
            b = compressed[name + ".__lora_B_q"].float() * compressed[name + ".__lora_B_s"].float()
            w = params[name]
            w.data = (w.data.float() + (b @ a) * scale).to(w.dtype)

    model.save_pretrained(out_dir)
    AutoTokenizer.from_pretrained(str(ckpt_dir), trust_remote_code=True).save_pretrained(out_dir)

    del model, original, restored, compressed
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
