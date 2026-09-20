"""INT8 RTN submission: per-output-channel symmetric weight-only int8 quantization.

Baseline compression method — no calibration data, no reconstruction objective.
Every ``nn.Linear`` weight W (shape ``[out, in]``) is quantized row-wise:

    scale[i] = max_j |W[i, j]| / 127
    q[i, j]  = clamp(round(W[i, j] / scale[i]), -127, 127)   # int8

and restored as ``W_hat = q * scale``. Non-Linear parameters (embeddings,
LayerNorm/RMSNorm gains, biases) stay in bf16: they are a small fraction of the
parameter budget but are disproportionately sensitive to quantization error.

This is the reference point that every later method in the project is measured
against. It is Track 1 (memory-only): the checkpoint is smaller on disk and in
the ``count_total_size`` accounting, but the restored model is dense bf16.

Method is standard round-to-nearest (RTN) weight quantization as described in
e.g. Dettmers et al., "LLM.int8()" (arXiv:2208.07339) §2 and used as the
baseline in Frantar et al., "GPTQ" (arXiv:2210.17323) §4.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM

# int8 symmetric range: [-127, 127]. -128 is left unused so that the grid is
# symmetric about zero and `-q` is always representable.
QMAX = 127

# Scales live in the same flat ``state_dict`` as the weights, under a suffixed
# key. Keeping one flat tensor dict (rather than nesting tuples) is what lets
# ``eval_submission.count_total_size`` measure the checkpoint correctly.
SCALE_SUFFIX = ".__int8_scale"


def _quantize_rowwise(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D weight to int8 with one fp32 scale per output channel.

    Returns ``(q, scale)`` where ``q`` is int8 of the same shape and ``scale``
    is fp32 of shape ``[out_features]``.
    """
    w = weight.detach().to(torch.float32)
    # amax per output row; clamp away zero rows so the division is safe.
    scale = w.abs().amax(dim=1).clamp(min=1e-8) / QMAX
    q = torch.round(w / scale.unsqueeze(1)).clamp(-QMAX, QMAX).to(torch.int8)
    return q.contiguous(), scale.contiguous()


def _dequantize_rowwise(
    q: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype
) -> torch.Tensor:
    """Inverse of :func:`_quantize_rowwise`."""
    return (q.to(torch.float32) * scale.unsqueeze(1)).to(dtype)


def _linear_weight_names(model: nn.Module) -> set[str]:
    """State-dict keys of every ``nn.Linear`` weight in ``model``."""
    names: set[str] = set()
    for module_name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            names.add(f"{module_name}.weight" if module_name else "weight")
    return names


def _tied_alias_keys(model: nn.Module, state_dict: dict) -> set[str]:
    """State-dict keys that are aliases of another entry, not distinct tensors.

    Tied-embedding models (e.g. ``tie_word_embeddings=True``) store
    ``lm_head.weight`` and ``model.embed_tokens.weight`` as the *same*
    storage, yet both keys show up in ``state_dict()``. Treating them
    independently is doubly wrong: (1) ``lm_head.weight`` matches
    ``nn.Linear`` and gets quantized while ``embed_tokens.weight`` is passed
    through in bf16, so the payload carries two divergent copies of one
    tensor; (2) ``load_state_dict`` writes both keys into the same storage,
    so whichever key is applied last silently overwrites the other.

    Skip the alias entirely and let ``tie_weights()`` rebuild it at restore.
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
    """Load an HF model, int8-quantize its Linear weights, and save.

    Parameters
    ----------
    model_name:
        Hugging Face model id or local path (e.g. ``Qwen/Qwen3-4B-Instruct-2507``).
    output_path:
        Where to write the compressed payload (``torch.save`` file).
    sparsity:
        Accepted for API compatibility with ``eval_submission.py --sparsity``.
        Unused: RTN int8 has no sparsity knob.
    """
    _ = sparsity  # API compatibility with eval_submission.py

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
    quantized_keys: list[str] = []

    for name, tensor in state_dict.items():
        if name in tied:
            continue  # rebuilt by tie_weights() at restore
        if name in target_names and tensor.ndim == 2:
            q, scale = _quantize_rowwise(tensor)
            compressed[name] = q
            compressed[name + SCALE_SUFFIX] = scale
            quantized_keys.append(name)
        else:
            compressed[name] = tensor.detach().cpu().contiguous()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": "int8_rtn_rowwise",
            "model_name": model_name,
            "quantized_keys": quantized_keys,
            "tied_keys": sorted(tied),
            "state_dict": compressed,
        },
        out,
    )

    n_q = sum(compressed[k].numel() for k in quantized_keys)
    n_p = sum(
        t.numel()
        for k, t in compressed.items()
        if k not in set(quantized_keys) and not k.endswith(SCALE_SUFFIX)
    )
    print(
        f"[int8_rtn] quantized {len(quantized_keys)} Linear weights "
        f"({n_q:,} params -> int8), kept "
        f"{len(compressed) - 2 * len(quantized_keys)} tensors "
        f"({n_p:,} params) in bf16"
    )

    del model, state_dict, compressed
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def convert_to_hf_checkpoint(
    model_name: str,
    checkpoint_path: str,
    output_path: str,
) -> None:
    """Dequantize an int8 RTN checkpoint back into a full bf16 HF model directory.

    Parameters
    ----------
    model_name:
        Hugging Face model id or local path, used to rebuild the architecture.
    checkpoint_path:
        Path to the payload written by :func:`convert_from_hf_checkpoint`.
    output_path:
        Directory where the restored bf16 HF model is saved.
    """
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if payload.get("format") != "int8_rtn_rowwise":
        raise ValueError(
            f"Unexpected checkpoint format: {payload.get('format')!r}; "
            "expected 'int8_rtn_rowwise'"
        )
    compressed = payload["state_dict"]
    quantized_keys = set(payload["quantized_keys"])
    tied = set(payload.get("tied_keys", ()))

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.bfloat16,
        device_map="cpu",
        trust_remote_code=True,
    )
    original = model.state_dict()

    restored: dict[str, torch.Tensor] = {}
    for name, orig_tensor in original.items():
        if name in tied:
            continue  # rebuilt by tie_weights() below
        if name not in compressed:
            raise KeyError(f"Parameter '{name}' missing from compressed checkpoint")
        if name in quantized_keys:
            restored[name] = _dequantize_rowwise(
                compressed[name], compressed[name + SCALE_SUFFIX], orig_tensor.dtype
            )
        else:
            restored[name] = compressed[name].to(orig_tensor.dtype)

        if restored[name].shape != orig_tensor.shape:
            raise ValueError(
                f"Shape mismatch for '{name}': restored "
                f"{tuple(restored[name].shape)} vs original {tuple(orig_tensor.shape)}"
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
