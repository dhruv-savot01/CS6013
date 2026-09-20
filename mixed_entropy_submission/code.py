"""Mixed-precision RHT+GPTQ with a quantized embedding and entropy-coded codes.

Three measured changes on top of ``rht_gptq_int4_submission``, each of which was
verified with ``scripts/quant_probe.py`` / ``scripts/entropy_gain.py`` before
being built here:

1. **Entropy coding (free).** After the Hadamard rotation the INT4 codes are
   near-Gaussian, so they carry only 3.385 bits of entropy in a 4-bit slot.
   Deflating the packed nibbles recovers 14.0% of the checkpoint at *zero*
   accuracy cost -- the weights are bit-identical, only their storage changes.
   Measured: 4.000 -> 3.439 bits/weight, within 0.054 bits of the 3.385-bit
   entropy bound, so an off-the-shelf coder captures 94% of what a bespoke rANS
   would.

2. **Quantized tied embedding.** Qwen3.5-4B's vocabulary is 248,320, so the
   tied embedding is 636M params = 1271 MB in bf16 -- 41% of the INT4
   checkpoint, and more than an entire 10%-of-bf16 budget on its own. Measured
   cost of taking it to INT4: +0.05 perplexity (KL 0.048 -> 0.063).

3. **Mixed precision by measured sensitivity.** Quantizing only attention costs
   ~20.2 KL per billion parameters; quantizing only MLP costs ~10.8. MLP is
   half as sensitive per parameter, so it gets the cheaper bits. At 2.95
   effective bits this lands at KL 0.188 where uniform allocation would predict
   0.313 -- the allocation is doing real work.

What was tried and rejected, so it is not re-attempted:

* **Pruning**, magnitude or 2:4, with or without a bitmask. Charged fairly (a
  pruned weight is just code 0, which the entropy coder already handles, so no
  mask is needed) it still triples the distance to the rate-distortion bound:
  0.29 bits for plain INT4 versus 0.79 bits when pruned to 45% zeros. INT3
  gives *both* fewer bits and less error. Quantization already prunes -- 16% of
  INT4 codes are zero with no pruning at all.
* **Entropy-constrained / RDO rounding.** Gish & Pierce (1968) proved uniform
  quantization plus entropy coding is already within 0.254 bits of the
  rate-distortion bound among scalar quantizers; we measure 0.293. A sweep over
  the Lagrangian confirmed it: best case recovers 0.009 bits, then degrades.
* **Searching the rotation.** Random rotations are interchangeable -- best of 24
  seeds moves the Hessian-weighted error by 0.1-0.4%, because the rotation makes
  the error isotropic and isotropic error costs the same in every orientation.

References: Frantar et al., GPTQ (arXiv:2210.17323); Chee et al., QuIP
(arXiv:2307.13304); Tseng et al., QuIP# (arXiv:2402.04396); Gish & Pierce,
"Asymptotically efficient quantizing" (IEEE T-IT 1968).

Environment overrides
---------------------
``CS6013_BITS_ATTN=4``   bit width for attention projections.
``CS6013_BITS_MLP=4``    bit width for MLP projections.
``CS6013_BITS_EMB=4``    bit width for the tied embedding (0 keeps it bf16).
``CS6013_ENTROPY=1``     deflate the packed codes (0 stores them raw).
``CS6013_ROTATE=1``      randomized Hadamard incoherence processing.
``CS6013_GROUP=128``     scale-sharing group size.
``CS6013_NSAMPLES=128``  GPTQ calibration sequences.
"""

from __future__ import annotations

import gc
import os
import zlib
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

BITS_ATTN = int(os.environ.get("CS6013_BITS_ATTN", 4))
BITS_MLP = int(os.environ.get("CS6013_BITS_MLP", 4))
BITS_EMB = int(os.environ.get("CS6013_BITS_EMB", 4))
USE_ENTROPY = os.environ.get("CS6013_ENTROPY", "1") != "0"

HADAMARD_BLOCK = int(os.environ.get("CS6013_HAD_BLOCK", 128))
GROUP_SIZE = int(os.environ.get("CS6013_GROUP", 128))
USE_ROTATION = os.environ.get("CS6013_ROTATE", "1") != "0"
NSAMPLES = int(os.environ.get("CS6013_NSAMPLES", 128))
SEQLEN = int(os.environ.get("CS6013_SEQLEN", 2048))
CALIB_SET = os.environ.get("CS6013_CALIB", "gsm8k")

ROTATION_SEED = 0x5EED
PERCDAMP = 0.01
GPTQ_BLOCKSIZE = 128
ZLIB_LEVEL = 9

PACKED_SUFFIX = ".__q"
SCALE_SUFFIX = ".__scale"
EMB_KEY = "model.embed_tokens.weight"


def _qrange(bits: int) -> tuple[int, int, float]:
    """(qmin, qmax, scale_divisor) for a symmetric signed grid of `bits` bits."""
    qmax = 2 ** (bits - 1) - 1
    return -(2 ** (bits - 1)), qmax, float(qmax)


def _bits_for(name: str) -> int:
    """Bit width by measured output sensitivity: MLP is ~half as sensitive."""
    return BITS_MLP if ".mlp." in name else BITS_ATTN


# ---------------------------------------------------------------------------
# Randomized Hadamard transform
# ---------------------------------------------------------------------------


def _largest_pow2_divisor(n: int, cap: int) -> int:
    b = 1
    while b * 2 <= cap and n % (b * 2) == 0:
        b *= 2
    return b


def _fwht_lastdim(x: torch.Tensor, block: int) -> torch.Tensor:
    """Normalized block-diagonal Walsh-Hadamard transform along the last axis."""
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
    """Two-sided randomized Hadamard transform (see rht_int4_submission)."""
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
    """Map ``H`` into the rotated input basis: ``H' = (H_in D_v) H (D_v H_in)``."""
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


def _pack_codes(q: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack signed codes two-per-byte.

    Both 3- and 4-bit codes go into nibbles. That wastes a bit for 3-bit codes
    on paper, but the deflate pass below recovers almost all of it: 3-bit codes
    only occupy 8 of the 16 nibble values, so the byte alphabet is half empty
    and Huffman coding prices it accordingly.
    """
    qmin, _, _ = _qrange(bits)
    out_dim, in_dim = q.shape
    u = (q.to(torch.int16) - qmin).to(torch.uint8)
    if in_dim % 2 == 1:
        u = torch.cat([u, torch.zeros(out_dim, 1, dtype=torch.uint8, device=u.device)], dim=1)
    return (u[:, 0::2] | (u[:, 1::2] << 4)).contiguous()


def _unpack_codes(packed: torch.Tensor, shape: tuple[int, int], bits: int) -> torch.Tensor:
    qmin, _, _ = _qrange(bits)
    out_dim, in_dim = shape
    lo = (packed & 0x0F).to(torch.int16)
    hi = (packed >> 4).to(torch.int16)
    u = torch.stack([lo, hi], dim=2).reshape(out_dim, -1)[:, :in_dim]
    return (u + qmin).to(torch.float32)


def _encode(packed: torch.Tensor) -> torch.Tensor:
    """Deflate a packed-code tensor into a flat uint8 tensor.

    The compressed bytes live in the state_dict as a uint8 tensor, so the
    harness's size accounting measures the *coded* size -- which is the point.
    """
    if not USE_ENTROPY:
        return packed
    raw = packed.contiguous().cpu().numpy().tobytes()
    comp = zlib.compress(raw, ZLIB_LEVEL)
    return torch.frombuffer(bytearray(comp), dtype=torch.uint8).clone()


def _decode(blob: torch.Tensor, shape: tuple[int, int]) -> torch.Tensor:
    """Inverse of :func:`_encode`; ``shape`` is the packed (not logical) shape."""
    if not USE_ENTROPY:
        return blob
    raw = zlib.decompress(bytes(blob.cpu().numpy().tobytes()))
    return torch.frombuffer(bytearray(raw), dtype=torch.uint8).clone().reshape(shape)


def _quantize_rtn(w: torch.Tensor, name: str, group: int, bits: int):
    """Rotate + group-wise RTN. Used for the embedding, which has no Hessian."""
    qmin, qmax, sdiv = _qrange(bits)
    out_dim, in_dim = w.shape
    x = _rotate(w, name, inverse=False) if USE_ROTATION else w
    g = group if in_dim % group == 0 else in_dim
    blk = x.reshape(out_dim, in_dim // g, g)
    scale = blk.abs().amax(dim=2).clamp(min=1e-8) / sdiv
    q = torch.round(blk / scale.unsqueeze(-1)).clamp(qmin, qmax)
    return q.reshape(out_dim, in_dim).to(torch.int8), scale.to(torch.float16)


def _dequantize_codes(
    packed: torch.Tensor, scale: torch.Tensor, shape: tuple[int, int], group: int, bits: int
) -> torch.Tensor:
    out_dim, in_dim = shape
    q = _unpack_codes(packed, shape, bits)
    g = group if in_dim % group == 0 else in_dim
    q = q.reshape(out_dim, in_dim // g, g)
    return (q * scale.to(torch.float32).unsqueeze(-1)).reshape(out_dim, in_dim)


# ---------------------------------------------------------------------------
# GPTQ
# ---------------------------------------------------------------------------


def _gptq_quantize(
    w: torch.Tensor, h: torch.Tensor, group: int, bits: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Hessian-aware INT4 quantization of one layer.

    Parameters
    ----------
    w:  ``[out, in]`` fp32 weights, already rotated.
    h:  ``[in, in]`` fp32 Hessian ``E[x x^T]``, already rotated.
    group: scale-sharing group size along the input axis.

    Returns ``(packed_uint8, scales_fp16)`` in the same layout the RTN path
    produces, so the restore code is shared.
    """
    qmin, qmax, sdiv = _qrange(bits)
    out_dim, in_dim = w.shape
    w = w.clone()
    g = group if in_dim % group == 0 else in_dim

    # Columns never excited by the calibration set carry no signal; zero them
    # and give them a unit Hessian entry so the Cholesky stays well-posed.
    dead = torch.diag(h) == 0
    h[dead, dead] = 1.0
    w[:, dead] = 0.0

    # Cholesky of the inverse Hessian, upper triangular: row j holds the
    # coefficients that spread column j's rounding error over columns j+1:.
    # An under-determined Hessian (fewer calibration tokens than input
    # features, or a near-dead block) can be singular, so escalate the damping
    # until it factorizes rather than dying on one bad layer.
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
                # Recompute the group scale from the error-compensated weights
                # that are actually about to be quantized, not the originals.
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

    return _pack_codes(q_out.cpu(), bits), scales.to(torch.float16).cpu()


def _load_calibration(model_name: str, nsamples: int, seqlen: int) -> torch.Tensor:
    """Tokenize the calibration corpus into ``[nsamples, seqlen]`` input ids."""
    from datasets import load_dataset

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    if CALIB_SET == "gsm8k":
        ds = load_dataset("openai/gsm8k", "main", split="train")
        texts = [f"Question: {q}\nAnswer: {a}" for q, a in zip(ds["question"], ds["answer"])]
    else:
        ds = load_dataset(CALIB_SET, split="train")
        texts = [t for t in ds[ds.column_names[0]] if isinstance(t, str)]

    # Concatenate then chunk: GSM8K items are far shorter than seqlen, and
    # packing keeps every calibration token useful.
    joined = "\n\n".join(texts)
    ids = tokenizer(joined, return_tensors="pt").input_ids[0]

    need = nsamples * seqlen
    if ids.numel() < need:
        reps = need // ids.numel() + 1
        ids = ids.repeat(reps)
    ids = ids[:need].reshape(nsamples, seqlen)
    print(f"[calib] {CALIB_SET}: {nsamples} x {seqlen} tokens")
    return ids


# ---------------------------------------------------------------------------
# Submission interface
# ---------------------------------------------------------------------------


def _block_linears(block: nn.Module) -> dict[str, nn.Linear]:
    return {n: m for n, m in block.named_modules() if isinstance(m, nn.Linear)}


def _tied_alias_keys(model: nn.Module, state_dict: dict) -> set[str]:
    """State-dict keys that alias another entry rather than being distinct.

    Qwen3 ties ``lm_head.weight`` to ``model.embed_tokens.weight`` -- one
    storage under two keys. Storing both duplicates ~389M params in the payload
    and makes ``load_state_dict`` order-dependent, since both keys write to the
    same tensor. Skip the alias; ``tie_weights()`` rebuilds it at restore.
    """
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


def convert_from_hf_checkpoint(
    model_name: str,
    output_path: str,
    sparsity: float = 0.5,
) -> None:
    """Rotate, GPTQ-quantize at per-layer bit width, quantize the embedding,
    then entropy-code every packed code tensor."""
    _ = sparsity  # API compatibility with eval_submission.py

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.bfloat16, device_map="cpu", trust_remote_code=True)
    model.eval()
    model.config.use_cache = False

    calib = _load_calibration(model_name, NSAMPLES, SEQLEN)
    layers = model.model.layers
    compressed: dict[str, torch.Tensor] = {}
    meta: dict[str, tuple] = {}

    # --- seed the activations flowing into block 0 -------------------------
    model.model.embed_tokens = model.model.embed_tokens.to(device)
    if hasattr(model.model, "rotary_emb"):
        model.model.rotary_emb = model.model.rotary_emb.to(device)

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
            model(calib[i:i + 1].to(device))
        except _Done:
            pass
    layers[0] = layers[0].mod
    model.model.embed_tokens = model.model.embed_tokens.cpu()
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
            full = f"model.layers.{li}.{lname}.weight"
            bits = _bits_for(full)
            w = mod.weight.detach().to(torch.float32)
            h = hessians[lname] / max(counts[lname], 1)

            if USE_ROTATION:
                w = _rotate(w, full, inverse=False)
                h = _rotate_hessian(h, full)

            packed, scale = _gptq_quantize(w, h, GROUP_SIZE, bits)
            compressed[full + PACKED_SUFFIX] = _encode(packed)
            compressed[full + SCALE_SUFFIX] = scale
            meta[full] = (tuple(mod.weight.shape), bits, tuple(packed.shape))

            # write the quantized weight back so later blocks calibrate against
            # the activations the compressed model will actually produce
            deq = _dequantize_codes(packed, scale, tuple(mod.weight.shape), GROUP_SIZE, bits)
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
        print(f"[mixed] block {li + 1}/{len(layers)} done", flush=True)

    # --- the tied embedding ------------------------------------------------
    full_sd = model.state_dict()
    tied = _tied_alias_keys(model, full_sd)

    if BITS_EMB and EMB_KEY in full_sd and EMB_KEY not in meta:
        emb = full_sd[EMB_KEY].detach().to(torch.float32)
        q, scale = _quantize_rtn(emb, EMB_KEY, GROUP_SIZE, BITS_EMB)
        packed = _pack_codes(q, BITS_EMB)
        compressed[EMB_KEY + PACKED_SUFFIX] = _encode(packed)
        compressed[EMB_KEY + SCALE_SUFFIX] = scale
        meta[EMB_KEY] = (tuple(emb.shape), BITS_EMB, tuple(packed.shape))
        print(f"[mixed] embedding {tuple(emb.shape)} -> {BITS_EMB} bits", flush=True)

    for name, tensor in full_sd.items():
        if name not in meta and name not in tied:
            compressed[name] = tensor.detach().cpu().contiguous()

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": "mixed_entropy_v1",
            "model_name": model_name,
            "rotation": USE_ROTATION,
            "hadamard_block": HADAMARD_BLOCK,
            "group_size": GROUP_SIZE,
            "rotation_seed": ROTATION_SEED,
            "entropy_coded": USE_ENTROPY,
            "bits": {"attn": BITS_ATTN, "mlp": BITS_MLP, "emb": BITS_EMB},
            "calibration": {"dataset": CALIB_SET, "nsamples": NSAMPLES, "seqlen": SEQLEN},
            "meta": meta,
            "tied_aliases": sorted(tied),
            "state_dict": compressed,
        },
        out_p,
    )

    n_q = sum(s[0][0] * s[0][1] for s in meta.values())
    coded = sum(v.numel() for k, v in compressed.items() if k.endswith(PACKED_SUFFIX))
    print(
        f"[mixed] attn={BITS_ATTN}b mlp={BITS_MLP}b emb={BITS_EMB}b "
        f"entropy={'on' if USE_ENTROPY else 'off'} | quantized {len(meta)} tensors "
        f"({n_q:,} params -> {coded * 8 / max(n_q, 1):.3f} coded bits/weight), "
        f"skipped {len(tied)} tied alias(es)"
    )

    del model, compressed
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def convert_to_hf_checkpoint(
    model_name: str,
    checkpoint_path: str,
    output_path: str,
) -> None:
    """Restore a mixed-precision entropy-coded checkpoint to dense bf16."""
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if payload.get("format") != "mixed_entropy_v1":
        raise ValueError(
            f"Unexpected checkpoint format: {payload.get('format')!r}; "
            "expected 'mixed_entropy_v1'"
        )

    compressed = payload["state_dict"]
    meta = payload["meta"]
    group = payload["group_size"]
    rotated = payload["rotation"]

    global HADAMARD_BLOCK, ROTATION_SEED, USE_ENTROPY
    HADAMARD_BLOCK = payload["hadamard_block"]
    ROTATION_SEED = payload["rotation_seed"]
    USE_ENTROPY = payload.get("entropy_coded", True)

    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.bfloat16, device_map="cpu", trust_remote_code=True)
    original = model.state_dict()
    tied = set(payload.get("tied_aliases", ()))

    restored: dict[str, torch.Tensor] = {}
    for name, orig in original.items():
        if name in tied:
            continue  # rebuilt by tie_weights() below
        if name in meta:
            shape, bits, packed_shape = meta[name]
            packed = _decode(compressed[name + PACKED_SUFFIX], packed_shape)
            w = _dequantize_codes(packed, compressed[name + SCALE_SUFFIX],
                                  shape, group, bits)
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
        raise RuntimeError(
            f"load_state_dict mismatch: missing={stray} unexpected={list(unexpected)}")
    model.tie_weights()

    out = Path(output_path)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)

    del model, original, restored, compressed
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
