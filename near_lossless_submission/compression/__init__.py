"""Near-lossless GPTQ (6/6/8 bit default) with entropy coding."""

from .quantize import compress_checkpoint

__all__ = ["compress_checkpoint"]
