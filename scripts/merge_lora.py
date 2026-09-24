#!/usr/bin/env python3
"""Merge a LoRA adapter into its base checkpoint and write a plain HF model dir.

Merging (rather than loading the adapter at eval time) keeps the evaluation
harness unchanged: the merged directory is an ordinary bf16/fp16 checkpoint, so
both arms of the comparison go through exactly the same code path and any
difference is attributable to the weights alone. It is also the form a
submission would take, since the adapter has to be folded in before the
checkpoint is re-quantized.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16"])
    args = ap.parse_args()

    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16}[args.dtype]
    out = Path(args.output)

    print(f"[merge] base={args.base}", flush=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.base, dtype=dtype, device_map="cpu", trust_remote_code=True)

    print(f"[merge] adapter={args.adapter}", flush=True)
    model = PeftModel.from_pretrained(model, args.adapter, torch_dtype=dtype)
    model = model.merge_and_unload()
    model.eval()

    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out), safe_serialization=True)
    AutoTokenizer.from_pretrained(args.base, trust_remote_code=True).save_pretrained(str(out))
    print(f"[merge] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
