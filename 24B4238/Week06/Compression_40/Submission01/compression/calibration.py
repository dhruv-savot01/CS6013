"""GSM8K calibration-set loading for GPTQ."""

from __future__ import annotations

import torch
from transformers import AutoTokenizer


def load_calibration(
    checkpoint_path: str,
    nsamples: int,
    seqlen: int,
) -> torch.Tensor:
    """Tokenize GSM8K (math-domain, disjoint from the eval benchmark) into
    ``[nsamples, seqlen]`` input ids. ``checkpoint_path`` is a local base-model
    checkpoint directory; the tokenizer is loaded from it (no network)."""
    from datasets import load_dataset

    tokenizer = AutoTokenizer.from_pretrained(checkpoint_path, trust_remote_code=True)

    ds = load_dataset("openai/gsm8k", "main", split="train")
    texts = [f"Question: {q}\nAnswer: {a}" for q, a in zip(ds["question"], ds["answer"])]

    # Concatenate then chunk: GSM8K items are far shorter than seqlen, and
    # packing keeps every calibration token useful.
    joined = "\n\n".join(texts)
    ids = tokenizer(joined, return_tensors="pt").input_ids[0]

    need = nsamples * seqlen
    if ids.numel() < need:
        reps = need // ids.numel() + 1
        ids = ids.repeat(reps)
    ids = ids[:need].reshape(nsamples, seqlen)
    print(f"[calib] gsm8k: {nsamples} x {seqlen} tokens", flush=True)
    return ids
