#!/usr/bin/env python3
"""Per-layer and per-component byte budget of a compressed.pt (text tower only, as nl_size.py counts it).

Every stored tensor is attributed to the original weight it encodes (suffixes such as .__q / .__scale /
adapter names are stripped back to the parameter name); parameter counts come from the bf16 Qwen3.5-4B
safetensors headers. Prints bytes, MB and bits per original weight by layer, and by component summed over
layers.

    python scripts/layer_budget.py ~/cs6013_work/nl/t10_T1_R2/compressed.pt [more.pt ...]
"""
import json
import re
import struct
import sys
from collections import defaultdict
from pathlib import Path

import torch

BF16_TEXT_BYTES = 8_411_502_592


def bf16_shapes() -> dict:
    snap = next((Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots").iterdir())
    out = {}
    for f in sorted(snap.glob("*.safetensors")):
        with open(f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(n))
        for k, v in hdr.items():
            if k != "__metadata__" and "visual" not in k and not k.startswith("mtp."):  # MTP head: not stored, not graded
                p = 1
                for s in v["shape"]:
                    p *= s
                out[k] = p
    return out


LAYER = re.compile(r"layers\.(\d+)\.")


def component(name: str) -> str:
    if "embed_tokens" in name or "lm_head" in name:
        return "embedding (tied)"
    for key, label in (("mlp.gate_proj", "mlp.gate"), ("mlp.up_proj", "mlp.up"), ("mlp.down_proj", "mlp.down"),
                       ("linear_attn.in_proj_qkv", "linattn.qkv"), ("linear_attn.in_proj_z", "linattn.z"),
                       ("linear_attn.out_proj", "linattn.out"), ("linear_attn.in_proj_a", "linattn.a/b"),
                       ("linear_attn.in_proj_b", "linattn.a/b"), ("self_attn.q_proj", "attn.q"),
                       ("self_attn.k_proj", "attn.k/v"), ("self_attn.v_proj", "attn.k/v"),
                       ("self_attn.o_proj", "attn.o")):
        if key in name:
            return label
    return "norms/conv/other"


def resolve(key: str, params: dict) -> str:
    """Longest parameter name that the stored key starts with (handles .__q, .__scale, .lora_A, ...)."""
    k = key
    while k:
        for cand in (k, k + ".weight"):
            if cand in params:
                return cand
            alt = cand.replace("model.language_model.", "model.") if cand.startswith("model.language_model.") else \
                "model.language_model." + cand[len("model."):] if cand.startswith("model.") else cand
            if alt in params:
                return alt
        if "." not in k:
            break
        k = k.rsplit(".", 1)[0]
    return ""


def main() -> None:
    params = bf16_shapes()
    for path in sys.argv[1:]:
        sd = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
        by_layer, by_comp, comp_params, unknown = defaultdict(int), defaultdict(int), defaultdict(int), 0
        layer_params = defaultdict(int)
        for name, p in params.items():
            m = LAYER.search(name)
            layer_params[int(m.group(1)) if m else -1] += p
            comp_params[component(name)] += p
        total = 0
        for k, v in sd.items():
            if "visual" in k:
                continue
            b = v.numel() * v.element_size()
            total += b
            name = resolve(k, params)
            if not name:
                unknown += b
                name = k
            m = LAYER.search(name)
            by_layer[int(m.group(1)) if m else -1] += b
            by_comp[component(name)] += b
        print(f"\n=== {path}\ntotal {total:,} B = {100 * total / BF16_TEXT_BYTES:.2f}% of bf16 text tower"
              f"; unattributed {unknown:,} B")
        print(f"{'layer':>6} {'MB':>8} {'b/w':>6}")
        for L in sorted(by_layer):
            lab = "non-layer" if L < 0 else str(L)
            print(f"{lab:>9} {by_layer[L] / 1e6:8.1f} {8 * by_layer[L] / max(1, layer_params[L]):6.2f}")
        print(f"{'component':>18} {'MB':>8} {'share':>6} {'params M':>9} {'b/w':>6}")
        for c in sorted(by_comp, key=lambda c: -by_comp[c]):
            print(f"{c:>18} {by_comp[c] / 1e6:8.1f} {100 * by_comp[c] / total:5.1f}% {comp_params[c] / 1e6:9.1f} "
                  f"{8 * by_comp[c] / max(1, comp_params[c]):6.2f}")


if __name__ == "__main__":
    main()
