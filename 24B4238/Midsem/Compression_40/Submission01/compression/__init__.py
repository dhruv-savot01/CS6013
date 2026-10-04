"""Near-lossless GPTQ (8/7/7-bit steps, range-coded) with entropy coding."""

from .quantize import compress_checkpoint

__all__ = ["compress_checkpoint"]
