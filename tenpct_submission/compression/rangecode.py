"""Static range coding of byte-valued quantization codes (lossless).

Each tensor's codes are coded against their own 256-bin histogram, which is
stored next to the payload (1 KB). This reaches the order-0 entropy to within
a few hundredths of a bit; deflate (Huffman over LZ77) left 0.05-0.4 b/w on
the table for these near-Gaussian code distributions.

Uses constriction (Bamler, https://github.com/bamler-lab/constriction).
"""

from __future__ import annotations

import numpy as np
import torch

_CHUNK = 1 << 24


def _model(counts: np.ndarray):
    import constriction

    probs = (counts.astype(np.float64) / counts.sum()).astype(np.float32)
    return constriction.stream.model.Categorical(probs, perfect=False)


def encode(codes_u8: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``uint8`` codes -> (compressed int32 words, int32 histogram)."""
    import constriction

    a = codes_u8.contiguous().cpu().numpy().reshape(-1)
    counts = np.bincount(a, minlength=256).astype(np.int64)
    model = _model(counts)
    enc = constriction.stream.queue.RangeEncoder()
    for i in range(0, a.size, _CHUNK):
        enc.encode(a[i:i + _CHUNK].astype(np.int32), model)
    words = enc.get_compressed().view(np.int32)
    return torch.from_numpy(words.copy()), torch.from_numpy(counts.astype(np.int32))


def decode(words: torch.Tensor, counts: torch.Tensor, n: int) -> torch.Tensor:
    """Inverse of :func:`encode`; returns ``n`` ``uint8`` codes."""
    import constriction

    model = _model(counts.cpu().numpy().astype(np.int64))
    dec = constriction.stream.queue.RangeDecoder(words.cpu().numpy().view(np.uint32))
    out = np.empty(n, dtype=np.uint8)
    for i in range(0, n, _CHUNK):
        m = min(_CHUNK, n - i)
        out[i:i + m] = dec.decode(model, m)
    return torch.from_numpy(out)
