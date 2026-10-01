#!/usr/bin/env python3
"""Text-tower size of a compressed.pt against the bf16 text tower.

Vision-tower tensors (``*visual*``) are excluded on both sides: Track 1
accounting scores the language model only. Prints bytes, % of bf16, and
effective bits/weight over the 4,205,751,296 text-tower parameters.
"""
import sys

import torch

BF16_TEXT_BYTES = 8_411_502_592
TEXT_PARAMS = BF16_TEXT_BYTES // 2

payload = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
sd = payload["state_dict"]
text = sum(v.numel() * v.element_size() for k, v in sd.items() if "visual" not in k)
codes = sum(v.numel() * v.element_size() for k, v in sd.items() if k.endswith(".__q"))
scales = sum(v.numel() * v.element_size() for k, v in sd.items() if k.endswith(".__scale"))
print(f"bits={payload.get('bits')} rotation={payload.get('rotation')} group={payload.get('group_size')}")
print(f"codes={codes:,}B scales={scales:,}B other={text - codes - scales:,}B")
print(f"TEXT_BYTES={text:,} PCT_OF_BF16={100 * text / BF16_TEXT_BYTES:.2f}% "
      f"BITS_PER_WEIGHT={8 * text / TEXT_PARAMS:.3f}")
