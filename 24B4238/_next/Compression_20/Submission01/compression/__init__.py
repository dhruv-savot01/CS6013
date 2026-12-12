"""20% tier: ECSQ + GPTQ + RHT (range-coded), then a KL-distilled int8 rank-8 LoRA."""

from __future__ import annotations

import shutil
from pathlib import Path

import torch

from .adapter import pack_adapter
from .distill import distill_lora
from .quantize import quantize_checkpoint

__all__ = ["compress_checkpoint"]


def compress_checkpoint(model_name: str, checkpoint_path: str, output_path: str) -> None:
    """Quantize, restore the quantized student, distil the adapter, and pack it.

    Stage 1 writes ``compressed.pt`` and the config/tokenizer sidecars to ``output_path``.
    Stage 2 trains the rank-8 LoRA in stages (compression/distill.py: KL recovery against the base model,
    then cross-entropy on concise traces; one GPU, about 12 h)
    and adds it to ``compressed.pt``. The temporary dense student is deleted afterwards.
    """
    from decompression import decompress_checkpoint

    out_dir = Path(output_path)
    quantize_checkpoint(model_name, checkpoint_path, output_path)

    student_dir = out_dir / "_student_bf16_tmp"
    decompress_checkpoint(model_name, output_path, str(student_dir))
    adapter = distill_lora(str(student_dir), checkpoint_path)
    shutil.rmtree(student_dir, ignore_errors=True)

    path = out_dir / "compressed.pt"
    payload = torch.load(path, map_location="cpu", weights_only=False)
    nbytes = pack_adapter(payload, adapter)
    torch.save(payload, path)
    print(f"[compress] packed int8 rank-{adapter['rank']} adapter: {nbytes / 1e6:.1f} MB", flush=True)
