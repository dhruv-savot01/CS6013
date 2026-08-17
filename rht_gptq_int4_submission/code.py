"""RHT + GPTQ INT4 submission: randomized Hadamard incoherence processing
followed by Hessian-aware adaptive rounding (LDLQ / GPTQ) at 4 bits.

Stage B of the QTIP build-out. Stage A (``rht_int4_submission``) rotates and
then rounds each weight to the nearest grid point independently. That is
optimal only if every weight error costs the same, which is false: an error on
a weight multiplying a high-variance input direction propagates further than
one on a rarely-excited direction.

GPTQ / LDLQ minimizes the proxy objective

    tr( (W_hat - W) H (W_hat - W)^T ),     H = E[x x^T]

where ``H`` is the second moment of the layer's *input activations*, estimated
from calibration data. It quantizes column by column; after rounding column
``j`` it pushes the resulting error forward into the not-yet-quantized columns
``j+1:`` scaled by the Cholesky factor of ``H^-1``, so later columns actively
compensate for earlier rounding. Chee et al. prove this is optimal within a
natural class of adaptive rounding schemes and show GPTQ is a special case.

Rotating the Hessian
--------------------
The rotation changes the basis the layer operates in, so the Hessian must move
with it. With ``W' = U W R`` (``U`` mixing output rows, ``R = D_v H_in`` mixing
input columns), we have ``W = U^T W' R^T`` and ``y = W x = U^T W' (R^T x)``, so
the rotated layer sees inputs ``x' = R^T x`` and its Hessian is

    H' = R^T H R = (H_in D_v) H (D_v H_in)

which is the same butterfly applied to both axes of ``H``. The output rotation
``U`` does not enter: the GPTQ objective is separable across output rows given
``H``, so all rows share one Hessian regardless of how they are mixed.

Calibration data
----------------
GSM8K **train** split. Math domain, matching the target benchmark, and
disjoint from MMLU-Pro so there is no test contamination. Compute nodes are
offline, so the dataset must be present in the HF cache before the job starts
(``scripts/warm_calib_cache.sh``).

References
----------
Frantar et al., "GPTQ: Accurate Post-Training Quantization for Generative
Pre-trained Transformers" (arXiv:2210.17323) -- the column-wise error
compensation and Cholesky reformulation.
Chee et al., "QuIP" (arXiv:2307.13304), Sec. 2-3 -- LDLQ optimality and
incoherence processing.
Tseng et al., "QuIP#" (arXiv:2402.04396), Sec. 3 -- randomized Hadamard
transform.

Environment overrides
---------------------
``CS6013_ROTATE=0``       disable rotation (ablation control).
``CS6013_HAD_BLOCK=N``    Hadamard block size (default 128).
``CS6013_GROUP=N``        quantization group size (default 128).
``CS6013_NSAMPLES=N``     calibration sequences (default 128).
``CS6013_SEQLEN=N``       calibration sequence length (default 2048).
``CS6013_CALIB=name``     calibration dataset (default ``gsm8k``).
"""

from __future__ import annotations

import gc
import os
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

QMIN, QMAX = -8, 7
SCALE_DIV = 7.0

HADAMARD_BLOCK = int(os.environ.get("CS6013_HAD_BLOCK", 128))
GROUP_SIZE = int(os.environ.get("CS6013_GROUP", 128))
USE_ROTATION = os.environ.get("CS6013_ROTATE", "1") != "0"
NSAMPLES = int(os.environ.get("CS6013_NSAMPLES", 128))
SEQLEN = int(os.environ.get("CS6013_SEQLEN", 2048))
CALIB_SET = os.environ.get("CS6013_CALIB", "gsm8k")

ROTATION_SEED = 0x5EED
PERCDAMP = 0.01
GPTQ_BLOCKSIZE = 128

PACKED_SUFFIX = ".__q4"
SCALE_SUFFIX = ".__scale"


# ---------------------------------------------------------------------------
# Randomized Hadamard transform (identical to rht_int4_submission)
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
# INT4 packing
# ---------------------------------------------------------------------------


def _pack_int4(q: torch.Tensor) -> torch.Tensor:
    """Pack int8 codes in [-8, 7] into two-nibbles-per-byte uint8."""
    out_dim, in_dim = q.shape
    u = (q.to(torch.int16) - QMIN).to(torch.uint8)
    if in_dim % 2 == 1:
        u = torch.cat([u, torch.zeros(out_dim, 1, dtype=torch.uint8, device=u.device)], dim=1)
    return (u[:, 0::2] | (u[:, 1::2] << 4)).contiguous()


def _dequantize_int4(
    packed: torch.Tensor, scale: torch.Tensor, shape: tuple[int, int], group: int
) -> torch.Tensor:
    out_dim, in_dim = shape
    lo = (packed & 0x0F).to(torch.int16)
    hi = (packed >> 4).to(torch.int16)
    u = torch.stack([lo, hi], dim=2).reshape(out_dim, -1)[:, :in_dim]
    q = (u + QMIN).to(torch.float32)
    g = group if in_dim % group == 0 else in_dim
    q = q.reshape(out_dim, in_dim // g, g)
    return (q * scale.to(torch.float32).unsqueeze(-1)).reshape(out_dim, in_dim)


# ---------------------------------------------------------------------------
# GPTQ
# ---------------------------------------------------------------------------


def _gptq_quantize(
    w: torch.Tensor, h: torch.Tensor, group: int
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
                scales[:, col // g] = blk.abs().amax(dim=1).clamp(min=1e-8) / SCALE_DIV

            s = scales[:, col // g]
            d = hinv1[j, j]
            wj = w1[:, j]
            qj = torch.round(wj / s).clamp(QMIN, QMAX)
            q1[:, j] = qj.to(torch.int8)

            err = (wj - qj * s) / d
            w1[:, j:] -= err.unsqueeze(1) * hinv1[j, j:].unsqueeze(0)
            err1[:, j] = err

        q_out[:, i1:i2] = q1
        if i2 < in_dim:
            w[:, i2:] -= err1 @ hinv[i1:i2, i2:]

    return _pack_int4(q_out.cpu()), scales.to(torch.float16).cpu()


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------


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
    """Rotate + GPTQ-quantize every Linear to INT4 and save the payload."""
    _ = sparsity

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.bfloat16,
        device_map="cpu",
        trust_remote_code=True,
    )
    model.eval()
    model.config.use_cache = False

    calib = _load_calibration(model_name, NSAMPLES, SEQLEN)

    layers = model.model.layers
    compressed: dict[str, torch.Tensor] = {}
    meta: dict[str, tuple[int, int]] = {}

    # --- run everything before the first block once, to seed the activations --
    model.model.embed_tokens = model.model.embed_tokens.to(device)
    if hasattr(model.model, "rotary_emb"):
        model.model.rotary_emb = model.model.rotary_emb.to(device)

    hidden = torch.zeros(NSAMPLES, SEQLEN, model.config.hidden_size, dtype=torch.bfloat16)
    cached_kwargs: dict = {}

    class _Catcher(nn.Module):
        def __init__(self, mod):
            super().__init__()
            self.mod = mod
            self.i = 0

        def forward(self, hs, **kw):
            hidden[self.i] = hs.squeeze(0).cpu()
            self.i += 1
            # Cache objects are stateful across calls; everything else
            # (position_embeddings, attention_mask, cache_position) is safe to
            # replay for every calibration sample.
            cached_kwargs.update(
                {
                    k: v
                    for k, v in kw.items()
                    if k not in ("past_key_value", "past_key_values", "use_cache")
                }
            )
            raise _Done

    class _Done(Exception):
        pass

    layers[0] = _Catcher(layers[0])
    for i in range(NSAMPLES):
        try:
            model(calib[i : i + 1].to(device))
        except _Done:
            pass
    layers[0] = layers[0].mod
    model.model.embed_tokens = model.model.embed_tokens.cpu()
    torch.cuda.empty_cache() if device == "cuda" else None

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
                block(hidden[i : i + 1].to(device), **cached_kwargs)
        for h in handles:
            h.remove()

        for lname, mod in linears.items():
            full = f"model.layers.{li}.{lname}.weight"
            w = mod.weight.detach().to(torch.float32)
            h = hessians[lname] / max(counts[lname], 1)

            if USE_ROTATION:
                w = _rotate(w, full, inverse=False)
                h = _rotate_hessian(h, full)

            packed, scale = _gptq_quantize(w, h, GROUP_SIZE)
            compressed[full + PACKED_SUFFIX] = packed
            compressed[full + SCALE_SUFFIX] = scale
            meta[full] = tuple(mod.weight.shape)

            # Write the quantized weight back so the next block sees the
            # activations the compressed model will actually produce.
            deq = _dequantize_int4(packed, scale, meta[full], GROUP_SIZE)
            if USE_ROTATION:
                deq = _rotate(deq.to(device), full, inverse=True)
            mod.weight.data = deq.to(device=device, dtype=torch.bfloat16)

            del hessians[lname]

        # Propagate activations through the now-quantized block.
        with torch.no_grad():
            for i in range(NSAMPLES):
                out = block(hidden[i : i + 1].to(device), **cached_kwargs)
                hidden[i] = (out[0] if isinstance(out, tuple) else out).squeeze(0).cpu()

        layers[li] = block.cpu()
        del block, hessians
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
        print(f"[rht_gptq] block {li + 1}/{len(layers)} done", flush=True)

    # --- everything not covered by a block stays bf16 ----------------------
    # ``lm_head`` is skipped here rather than GPTQ'd: it is tied to
    # ``embed_tokens``, so it is not a distinct tensor. This also keeps the
    # quantized tensor set identical to rht_int4_submission, which is what
    # makes the two stages comparable in the ablation.
    full_sd = model.state_dict()
    tied = _tied_alias_keys(model, full_sd)
    for name, tensor in full_sd.items():
        if name not in meta and name not in tied:
            compressed[name] = tensor.detach().cpu().contiguous()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": "rht_gptq_int4",
            "model_name": model_name,
            "rotation": USE_ROTATION,
            "hadamard_block": HADAMARD_BLOCK,
            "group_size": GROUP_SIZE,
            "rotation_seed": ROTATION_SEED,
            "calibration": {"dataset": CALIB_SET, "nsamples": NSAMPLES, "seqlen": SEQLEN},
            "shapes": meta,
            "tied_aliases": sorted(tied),
            "state_dict": compressed,
        },
        out,
    )

    n_quant = sum(s[0] * s[1] for s in meta.values())
    bits = 4 + 16.0 / GROUP_SIZE
    print(
        f"[rht_gptq] rotation={'on' if USE_ROTATION else 'OFF'} group={GROUP_SIZE} | "
        f"quantized {len(meta)} Linear weights ({n_quant:,} params @ {bits:.3f} bits), "
        f"skipped {len(tied)} tied alias(es): {sorted(tied)}"
    )

    del model, compressed
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def convert_to_hf_checkpoint(
    model_name: str,
    checkpoint_path: str,
    output_path: str,
) -> None:
    """Restore an RHT+GPTQ INT4 checkpoint into a dense bf16 HF model directory."""
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if payload.get("format") != "rht_gptq_int4":
        raise ValueError(
            f"Unexpected checkpoint format: {payload.get('format')!r}; "
            "expected 'rht_gptq_int4'"
        )

    compressed = payload["state_dict"]
    shapes = payload["shapes"]
    group = payload["group_size"]
    rotated = payload["rotation"]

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
