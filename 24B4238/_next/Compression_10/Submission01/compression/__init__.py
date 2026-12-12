"""10% tier: trellis + ECSQ/LUT quantization (range-coded), then recovery distillation."""

from __future__ import annotations

import shutil
from pathlib import Path

import torch

from .adapter import pack_adapter
from .quantize import quantize_checkpoint
from .recover import recover

__all__ = ["compress_checkpoint"]


def compress_checkpoint(model_name: str, checkpoint_path: str, output_path: str) -> None:
    """Quantize, restore the quantized student, train recovery params, and pack them.

    Stage 1, about 65 min on an A40: writes ``compressed.pt`` and the sidecars.
    Stage 2, about 400 min (630 steps): trains the LoRA, the gains and the free params against the
    base model, then adds them to ``compressed.pt``. The temporary dense student is deleted.
    """
    from decompression import decompress_checkpoint

    out_dir = Path(output_path)
    quantize_checkpoint(model_name, checkpoint_path, output_path)

    student_dir = out_dir / "_student_bf16_tmp"
    decompress_checkpoint(model_name, output_path, str(student_dir))
    path = out_dir / "compressed.pt"
    payload = torch.load(path, map_location="cpu", weights_only=False)
    state = recover(str(student_dir), checkpoint_path, payload["state_dict"])
    shutil.rmtree(student_dir, ignore_errors=True)

    nbytes = pack_adapter(payload, state)
    torch.save(payload, path)
    print(f"[compress] packed recovery adapter: {nbytes / 1e6:.1f} MB", flush=True)
