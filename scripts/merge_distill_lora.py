#!/usr/bin/env python3
"""Fold a distilled LoRA (distill_lora.py) into a restored student for eval.

The factors are quantized to int8 with one fp16 scale per row before merging,
exactly as a submission would store them, so the evaluated model is what the
checkpoint would decompress to: W = Q_deq + (alpha/r) * deq(B) @ deq(A).
Prints the adapter's storage cost in bits/weight over the text tower.

    python scripts/merge_distill_lora.py --student <restored_hf_dir> \
        --state ~/cs6013_work/distill/run1/state.pt --out <merged_hf_dir>
"""

import argparse

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

TEXT_PARAMS = 4_205_751_296


def q8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    s = x.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / 127.0
    return torch.round(x / s).clamp(-127, 127).to(torch.int8), s.to(torch.float16)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True)
    ap.add_argument("--state", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    st = torch.load(args.state, map_location="cpu")
    scale = st["alpha"] / st["rank"]
    model = AutoModelForImageTextToText.from_pretrained(args.student, dtype=torch.bfloat16)
    params = dict(model.named_parameters())
    bits = 0
    for name, f in st["lora"].items():
        qa, sa = q8(f["A"].float())
        qb, sb = q8(f["B"].float())
        bits += 8 * (qa.numel() + qb.numel()) + 16 * (sa.numel() + sb.numel())
        delta = (qb.float() * sb.float()) @ (qa.float() * sa.float()) * scale
        w = params[name]
        w.data = (w.data.float() + delta).to(w.dtype)
    print(f"[merge] {len(st['lora'])} adapters, rank {st['rank']}, step {st['step']}: "
          f"{bits / 8 / 1e6:.1f} MB = {bits / TEXT_PARAMS:.4f} b/w over the text tower")
    model.save_pretrained(args.out)
    AutoTokenizer.from_pretrained(args.student).save_pretrained(args.out)
    print(f"[merge] saved -> {args.out}")


if __name__ == "__main__":
    main()
