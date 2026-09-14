"""Compression pipeline: RHT + GPTQ INT4 (attn=4b, mlp=4b, emb=4b) with entropy coding."""

from .quantize import compress_checkpoint

__all__ = ["compress_checkpoint"]
