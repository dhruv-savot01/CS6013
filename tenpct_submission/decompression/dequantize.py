"""Reconstruct the dense bf16 checkpoint from the 10%-tier payload.

Offline: the architecture is rebuilt from the config.json shipped in
--checkpoint_path. Each quantized tensor is range-decoded, mapped through its
reconstruction LUT (one per row class), multiplied by its per-row step and
inverse-rotated. An optional recovery adapter (``<name>.__ad_*`` entries: row/column
gains and an int8 LoRA, scripts/tenpct/recover.py) is applied before saving.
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
LUT_SUFFIX = ".__lut"
ROWCLASS_SUFFIX = ".__rowclass"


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


def _rotate_inverse(w: torch.Tensor, name: str, rotation_seed: int, hadamard_block: int,
                    mode: str) -> torch.Tensor:
    if mode == "none":
        return w
    out_dim, in_dim = w.shape
    b_out = _largest_pow2_divisor(out_dim, hadamard_block)
    b_in = _largest_pow2_divisor(in_dim, hadamard_block)
    s_out, s_in = _tensor_seeds(name, rotation_seed)
    d_v = _signs(in_dim, s_in, w.device, w.dtype).unsqueeze(0)
    if mode == "cols":
        return _fwht_lastdim(w, b_in) * d_v
    d_u = _signs(out_dim, s_out, w.device, w.dtype).unsqueeze(1)
    w = _fwht_lastdim(w, b_in)
    w = _fwht_lastdim(w.t().contiguous(), b_out).t().contiguous()
    return w * d_u * d_v


def trellis_values(name: str, info: dict, sd: dict) -> torch.Tensor:
    """Walk the bitshift trellis: s_t = ((s_{t-1} << k) & (S-1)) | b_t;
    value = table[s_t]. Sequences are 64x16 tiles, 16-column blocks."""
    L, k, V, tile = info["trellis"]
    R, C = info["shape"]
    S = 1 << L
    nblk, B, n = C // 16, R // tile, tile * 16 // V
    table = sd[f"__trellis_table_L{L}_V{V}"].to(torch.float32)
    syms = rangecode.decode(sd[name + PACKED_SUFFIX], sd[name + HIST_SUFFIX], nblk * B * (n - 1))
    syms = syms.reshape(nblk * B, n - 1).long()
    s = sd[name + ".__ts0"].reshape(-1).long() & (S - 1)
    states = torch.empty(nblk * B, n, dtype=torch.long)
    states[:, 0] = s
    for t in range(1, n):
        s = ((s << k) & (S - 1)) | syms[:, t - 1]
        states[:, t] = s
    y = table[states].reshape(nblk, B, tile, 16).permute(1, 2, 0, 3).reshape(R, C)
    return y


def dequantize_tensor(name: str, info: dict, sd: dict, code_offset: int, rotation_seed: int,
                      hadamard_block: int) -> torch.Tensor:
    w = _dequantize_stored(name, info, sd, code_offset, rotation_seed, hadamard_block)
    if "prune" not in info:
        return w
    # MLP neuron pruning: the stored matrix holds only kept neurons; pruned ones are zero.
    pi = info["prune"]
    keep = np.unpackbits(sd[pi["key"]].numpy())[:pi["full_shape"][pi["axis"]]].astype(bool)
    idx = torch.from_numpy(np.nonzero(keep)[0])
    full = torch.zeros(pi["full_shape"], dtype=w.dtype)
    if pi["axis"] == 1:
        full[:, idx] = w
    else:
        full[idx] = w
    return full


def _dequantize_stored(name: str, info: dict, sd: dict, code_offset: int, rotation_seed: int,
                       hadamard_block: int) -> torch.Tensor:
    out_dim, in_dim = info["shape"]
    if "trellis" in info:
        w = trellis_values(name, info, sd) * sd[name + SCALE_SUFFIX].to(torch.float32).unsqueeze(1)
        return _rotate_inverse(w, name, rotation_seed, hadamard_block, info["rotate"])
    ncls = info["classes"]
    if ncls > 1:
        bits = np.unpackbits(sd[name + ROWCLASS_SUFFIX].numpy())[:out_dim]
        rowclass = torch.from_numpy(bits.astype(np.int64))
    else:
        rowclass = torch.zeros(out_dim, dtype=torch.long)
    vals = torch.empty(out_dim, in_dim, dtype=torch.float32)
    for c in range(ncls):
        sfx = "" if c == 0 else f"_c{c}"
        rows = (rowclass == c).nonzero().squeeze(1)
        n = rows.numel() * in_dim
        if n == 0:
            continue
        codes = rangecode.decode(sd[name + PACKED_SUFFIX + sfx], sd[name + HIST_SUFFIX + sfx], n)
        lut = sd[name + LUT_SUFFIX + sfx].to(torch.float32)
        vals[rows] = lut[codes.long()].reshape(rows.numel(), in_dim)
    w = vals * sd[name + SCALE_SUFFIX].to(torch.float32).unsqueeze(1)
    return _rotate_inverse(w, name, rotation_seed, hadamard_block, info["rotate"])


def apply_adapter(w: torch.Tensor, entry: dict) -> torch.Tensor:
    """Recovery adapter: W' = diag(g) W diag(c) + scale * (B*sB) @ (A*sA),
    int8 factors with per-row fp16 scales (scripts/tenpct/recover.py)."""
    if "g" in entry:
        w = w * entry["g"].to(torch.float32).unsqueeze(1) * entry["c"].to(torch.float32).unsqueeze(0)
    if "A_q" in entry:
        a = entry["A_q"].to(torch.float32) * entry["A_s"].to(torch.float32).unsqueeze(1)
        b = entry["B_q"].to(torch.float32) * entry["B_s"].to(torch.float32).unsqueeze(1)
        w = w + float(entry["scale"]) * (b @ a)
    return w


def decompress_checkpoint(model_name: str, checkpoint_path: str, output_path: str) -> None:
    _ = model_name

    ckpt_dir = Path(checkpoint_path)
    out_dir = Path(output_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    payload = torch.load(ckpt_dir / "compressed.pt", map_location="cpu", weights_only=False)
    if payload.get("format") != "tenpct_v1":
        raise ValueError(f"Unexpected checkpoint format: {payload.get('format')!r}")

    sd = payload["state_dict"]
    meta = payload["meta"]
    tied = set(payload.get("tied_aliases", ()))
    adapt = {n: {k[len(n) + 6:]: v for k, v in sd.items() if k.startswith(n + ".__ad_")}
             for n in (payload.get("adapt") or [])}

    config = AutoConfig.from_pretrained(str(ckpt_dir), trust_remote_code=True)
    model = AutoModelForImageTextToText.from_config(config, trust_remote_code=True)
    model = model.to(torch.bfloat16)
    original = model.state_dict()

    restored: dict[str, torch.Tensor] = {}
    for name, orig in original.items():
        if name in tied:
            continue
        if name in meta:
            w = dequantize_tensor(name, meta[name], sd, payload["code_offset"],
                                  payload["rotation_seed"], payload["hadamard_block"])
            if name in adapt:
                w = apply_adapter(w, adapt[name])
            restored[name] = w.to(orig.dtype)
        elif name in sd:
            t = sd[name]
            restored[name] = t if t.dtype == torch.float32 else t.to(orig.dtype)
        else:
            raise KeyError(f"Parameter '{name}' missing from compressed checkpoint")
        if restored[name].shape != orig.shape:
            raise ValueError(f"Shape mismatch for '{name}': {tuple(restored[name].shape)} vs {tuple(orig.shape)}")

    missing, unexpected = model.load_state_dict(restored, strict=False)
    stray = [k for k in missing if k not in tied]
    if stray or unexpected:
        raise RuntimeError(f"load_state_dict mismatch: missing={stray} unexpected={list(unexpected)}")
    model.tie_weights()
    params = dict(model.named_parameters())
    for name, t in restored.items():
        if t.dtype == torch.float32 and name in params:
            params[name].data = t.clone()

    model.save_pretrained(out_dir)
    AutoTokenizer.from_pretrained(str(ckpt_dir), trust_remote_code=True).save_pretrained(out_dir)
