"""GSM8K calibration-set loading for GPTQ."""

from __future__ import annotations

import os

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
    trace_file = os.environ.get("CS6013_CALIB_FILE")
    if trace_file:
        # Pre-tokenized bf16 thinking traces on math *training* questions,
        # rendered with the chat template (scripts/gen_calib_traces.py).
        ids = torch.load(trace_file)["ids"].to(torch.long)
        need = nsamples * seqlen
        if ids.numel() < need:
            ids = ids.repeat(need // ids.numel() + 1)
        ids = ids[:need].reshape(nsamples, seqlen)
        print(f"[calib] thinking traces {trace_file}: {nsamples} x {seqlen} tokens", flush=True)
        return ids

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
