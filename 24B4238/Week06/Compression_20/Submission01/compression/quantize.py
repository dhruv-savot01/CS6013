"""Mixed-precision RHT+GPTQ quantization for Qwen3.5-4B (multimodal checkpoint).

Method
------
Every ``nn.Linear`` in the text backbone is (1) rotated by a randomized
Hadamard transform so quantization error is spread evenly across coordinates
(Chee et al., QuIP, arXiv:2307.13304; Tseng et al., QuIP#, arXiv:2402.04396),
then (2) quantized column-by-column with GPTQ's Hessian-weighted error
compensation (Frantar et al., arXiv:2210.17323), calibrated on GSM8K. Bit width
is set per module type. The tied embedding has no natural Hessian (it is a
lookup, not a matmul) so it is quantized RTN-only. Packed codes are then
deflated: after the rotation the codes are near-Gaussian and carry less entropy
than their nominal width, and a generic byte-stream coder recovers most of that
for free (Gish & Pierce, IEEE T-IT 1968).

The vision tower
----------------
Qwen3.5-4B is natively a vision-language model and vLLM exposes only the
multimodal ``Qwen3_5ForConditionalGeneration`` class, so the checkpoint must
supply every ``model.visual.*`` key for the model to load at all. On a
text-only maths benchmark the tower is never exercised, so its fidelity is
irrelevant and only its presence and shape matter -- it is quantized hard
(RTN, no calibration) as the cheapest place to spend the size budget. Left at
fp16 it would be 667 MB, which alone is 38% of the 20% budget.
"""
from __future__ import annotations

import gc
import json
import os
import zlib
from pathlib import Path

import torch
import torch.nn as nn
from safetensors.torch import save_file
from transformers import AutoModelForImageTextToText

from .calibration import load_calibration

# calibration.py loads GSM8K train only; recorded here for the checkpoint metadata
CALIB_SET = "gsm8k"

BITS_ATTN = int(os.environ.get("CS6013_BITS_ATTN", 3))
BITS_MLP = int(os.environ.get("CS6013_BITS_MLP", 3))
BITS_EMB = int(os.environ.get("CS6013_BITS_EMB", 4))
BITS_VISION = int(os.environ.get("CS6013_BITS_VISION", 2))
USE_ENTROPY = os.environ.get("CS6013_ENTROPY", "1") != "0"
ZLIB_LEVEL = 9

HADAMARD_BLOCK = int(os.environ.get("CS6013_HAD_BLOCK", 128))
GROUP_SIZE = int(os.environ.get("CS6013_GROUP", 128))
USE_ROTATION = os.environ.get("CS6013_ROTATE", "1") != "0"
NSAMPLES = int(os.environ.get("CS6013_NSAMPLES", 128))
SEQLEN = int(os.environ.get("CS6013_SEQLEN", 2048))

ROTATION_SEED = 0x5EED
PERCDAMP = 0.01
GPTQ_BLOCKSIZE = 128

PACKED_SUFFIX = ".__q"
SCALE_SUFFIX = ".__scale"
FORMAT_VERSION = "mixed_entropy_mm_v1"


def _qrange(bits: int) -> tuple[int, int, float]:
    qmax = 2 ** (bits - 1) - 1
    return -(2 ** (bits - 1)), qmax, float(qmax)


def _bits_for(name: str) -> int:
    """Attention is ~2x more sensitive per parameter than MLP (measured), so
    the two are allocated separately."""
    if ".visual." in name:
        return BITS_VISION
    return BITS_MLP if ".mlp." in name else BITS_ATTN


# --- randomized Hadamard transform ----------------------------------------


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
    """``H' = (H_in D_v) H (D_v H_in)`` -- the Hessian must move with the basis."""
    in_dim = h.shape[0]
    b_in = _largest_pow2_divisor(in_dim, HADAMARD_BLOCK)
    _, s_in = _tensor_seeds(name)
    d_v = _signs(in_dim, s_in, h.device, h.dtype)
    h = h * d_v.unsqueeze(0) * d_v.unsqueeze(1)
    h = _fwht_lastdim(h, b_in)
    return _fwht_lastdim(h.t().contiguous(), b_in).t().contiguous()


# --- packing + entropy coding ---------------------------------------------


def _pack_codes(q: torch.Tensor, bits: int) -> torch.Tensor:
    qmin, _, _ = _qrange(bits)
    out_dim, in_dim = q.shape
    u = (q.to(torch.int16) - qmin).to(torch.uint8)
    if in_dim % 2 == 1:
        u = torch.cat([u, torch.zeros(out_dim, 1, dtype=torch.uint8, device=u.device)], dim=1)
    return (u[:, 0::2] | (u[:, 1::2] << 4)).contiguous()


def _encode(packed: torch.Tensor) -> torch.Tensor:
    if not USE_ENTROPY:
        return packed.contiguous()
    raw = packed.contiguous().cpu().numpy().tobytes()
    comp = zlib.compress(raw, ZLIB_LEVEL)
    return torch.frombuffer(bytearray(comp), dtype=torch.uint8).clone()


def _quantize_rtn(w: torch.Tensor, name: str, group: int, bits: int):
    qmin, qmax, sdiv = _qrange(bits)
    out_dim, in_dim = w.shape
    x = _rotate(w, name, inverse=False) if USE_ROTATION else w
    g = group if in_dim % group == 0 else in_dim
    blk = x.reshape(out_dim, in_dim // g, g)
    scale = blk.abs().amax(dim=2).clamp(min=1e-8) / sdiv
    q = torch.round(blk / scale.unsqueeze(-1)).clamp(qmin, qmax)
    return q.reshape(out_dim, in_dim).to(torch.int8), scale.to(torch.float16)


# --- GPTQ -----------------------------------------------------------------


def _gptq_quantize(w: torch.Tensor, h: torch.Tensor, group: int, bits: int):
    qmin, qmax, sdiv = _qrange(bits)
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
        w1 = w[:, i1:i2].clone()
        q1 = torch.zeros_like(w1, dtype=torch.int8)
        err1 = torch.zeros_like(w1)
        hinv1 = hinv[i1:i2, i1:i2]

        for j in range(i2 - i1):
            col = i1 + j
            if col % g == 0:
                blk = w[:, col: col + g]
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

    return q_out, scales.to(torch.float16)


def _dequantize_local(q: torch.Tensor, scale: torch.Tensor,
                      shape: tuple[int, int], group: int) -> torch.Tensor:
    out_dim, in_dim = shape
    g = group if in_dim % group == 0 else in_dim
    qq = q.reshape(out_dim, in_dim // g, g).to(torch.float32)
    return (qq * scale.to(torch.float32).unsqueeze(-1)).reshape(out_dim, in_dim)


def _block_linears(block: nn.Module) -> dict[str, nn.Linear]:
    return {n: m for n, m in block.named_modules() if isinstance(m, nn.Linear)}


def _tied_alias_keys(model: nn.Module, state_dict: dict) -> set[str]:
    """Keys that alias another entry (``lm_head.weight`` is tied to the
    embedding). Storing both duplicates 636M params and makes restore
    order-dependent; skip and let ``tie_weights()`` rebuild."""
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


# --- entry point ----------------------------------------------------------


def compress(model_name: str, checkpoint_path: str, output_path: str) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    load_from = checkpoint_path or model_name

    model = AutoModelForImageTextToText.from_pretrained(
        load_from, dtype=torch.float16, device_map="cpu", trust_remote_code=True)
    model.eval()
    model.config.use_cache = False

    calib = load_calibration(load_from, NSAMPLES, SEQLEN)
    lang = model.model.language_model
    layers = lang.layers
    compressed: dict[str, torch.Tensor] = {}
    meta: dict[str, dict] = {}

    lang.embed_tokens = lang.embed_tokens.to(device)
    if hasattr(lang, "rotary_emb"):
        lang.rotary_emb = lang.rotary_emb.to(device)

    hidden_size = model.config.text_config.hidden_size
    hidden = torch.zeros(NSAMPLES, SEQLEN, hidden_size, dtype=torch.float16)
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
                k: v.detach() if torch.is_tensor(v) else v
                for k, v in kw.items()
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
    lang.embed_tokens = lang.embed_tokens.cpu()
    if device == "cuda":
        torch.cuda.empty_cache()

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
        for hd in handles:
            hd.remove()

        for lname, mod in linears.items():
            full = f"model.language_model.layers.{li}.{lname}.weight"
            bits = _bits_for(full)
            w = mod.weight.detach().to(torch.float32)
            h = hessians[lname] / max(counts[lname], 1)
            if USE_ROTATION:
                w = _rotate(w, full, inverse=False)
                h = _rotate_hessian(h, full)
            q, scale = _gptq_quantize(w, h, GROUP_SIZE, bits)
            packed = _pack_codes(q, bits)
            compressed[full + PACKED_SUFFIX] = _encode(packed)
            compressed[full + SCALE_SUFFIX] = scale
            meta[full] = {"shape": list(mod.weight.shape), "bits": bits,
                          "packed_shape": list(packed.shape)}
            deq = _dequantize_local(q, scale, tuple(mod.weight.shape), GROUP_SIZE)
            if USE_ROTATION:
                deq = _rotate(deq.to(device), full, inverse=True)
            mod.weight.data = deq.to(device=device, dtype=torch.float16)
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
        print(f"[compress] language block {li + 1}/{len(layers)} done", flush=True)

    full_sd = model.state_dict()
    tied = _tied_alias_keys(model, full_sd)
    emb_key = "model.language_model.embed_tokens.weight"

    if BITS_EMB and emb_key in full_sd:
        emb = full_sd[emb_key].detach().to(torch.float32)
        q, scale = _quantize_rtn(emb, emb_key, GROUP_SIZE, BITS_EMB)
        packed = _pack_codes(q, BITS_EMB)
        compressed[emb_key + PACKED_SUFFIX] = _encode(packed)
        compressed[emb_key + SCALE_SUFFIX] = scale
        meta[emb_key] = {"shape": list(emb.shape), "bits": BITS_EMB,
                         "packed_shape": list(packed.shape)}
        print(f"[compress] embedding {tuple(emb.shape)} -> {BITS_EMB} bits", flush=True)

    n_vision = 0
    for name, mod in model.model.visual.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        full = f"model.visual.{name}.weight"
        w = mod.weight.detach().to(torch.float32)
        q, scale = _quantize_rtn(w, full, GROUP_SIZE, BITS_VISION)
        packed = _pack_codes(q, BITS_VISION)
        compressed[full + PACKED_SUFFIX] = _encode(packed)
        compressed[full + SCALE_SUFFIX] = scale
        meta[full] = {"shape": list(w.shape), "bits": BITS_VISION,
                      "packed_shape": list(packed.shape)}
        n_vision += 1
    print(f"[compress] vision tower: {n_vision} Linear weights -> {BITS_VISION} bits", flush=True)

    for name, tensor in full_sd.items():
        if name not in meta and name not in tied:
            compressed[name] = tensor.detach().cpu().contiguous().to(torch.float16)

    out_dir = Path(output_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(compressed, str(out_dir / "model.safetensors"))

    (out_dir / "quant_config.json").write_text(json.dumps({
        "format": FORMAT_VERSION,
        "base_model": model_name,
        "rotation": USE_ROTATION,
        "hadamard_block": HADAMARD_BLOCK,
        "group_size": GROUP_SIZE,
        "rotation_seed": ROTATION_SEED,
        "entropy_coded": USE_ENTROPY,
        "bits": {"attn": BITS_ATTN, "mlp": BITS_MLP, "emb": BITS_EMB, "vision": BITS_VISION},
        "calibration": {"dataset": CALIB_SET, "nsamples": NSAMPLES, "seqlen": SEQLEN},
        "meta": meta,
        "tied_aliases": sorted(tied),
    }, indent=2))

    for fname in ("config.json", "generation_config.json", "tokenizer.json",
                  "tokenizer_config.json", "special_tokens_map.json",
                  "vocab.json", "merges.txt", "chat_template.jinja"):
        try:
            src = Path(load_from) / fname
            if Path(load_from).is_dir() and src.exists():
                (out_dir / fname).write_bytes(src.read_bytes())
            else:
                from huggingface_hub import hf_hub_download
                (out_dir / fname).write_bytes(Path(hf_hub_download(load_from, fname)).read_bytes())
        except Exception:
            continue  # optional files may not exist for every checkpoint

    n_q = sum(m["shape"][0] * m["shape"][1] for m in meta.values())
    coded = sum(v.numel() for k, v in compressed.items() if k.endswith(PACKED_SUFFIX))
    on_disk = sum((out_dir / f).stat().st_size for f in os.listdir(out_dir)
                  if (out_dir / f).is_file())
    print(f"[compress] attn={BITS_ATTN}b mlp={BITS_MLP}b emb={BITS_EMB}b vision={BITS_VISION}b "
          f"entropy={'on' if USE_ENTROPY else 'off'} | {len(meta)} tensors "
          f"({n_q:,} params -> {coded * 8 / max(n_q, 1):.3f} coded bits/weight)\n"
          f"[compress] checkpoint directory: {on_disk:,} B = {on_disk/2**20:.1f} MB", flush=True)

    del model, compressed
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# Entry point in compress.py imports this name.
compress_checkpoint = compress
