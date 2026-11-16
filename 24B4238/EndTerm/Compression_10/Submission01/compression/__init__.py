"""10% tier: MLP pruning + trellis / ECSQ quantization (range-coded), then recovery: four KL-distilled adapters, their
uniform soup, and a rejection-sampling fine-tune of the soup on its own correct answers."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import torch

from .adapter import pack_adapter
from .quantize import quantize_checkpoint
from .recover import recover
from .soup import soup

__all__ = ["compress_checkpoint"]

BF16_27B = ["distill_traces.pt", "teacher27b_stage1.pt", "teacher27b_stage2.pt", "teacher27b_stage3.pt"]
BF16_27B_ALL = ["distill_traces.pt", "teacher27b_all_stage1.pt", "teacher27b_all_stage2.pt", "teacher27b_all_stage3.pt"]

# Settings of the evaluated runs (each one's step count is where its time budget ended).
# (name, rank, alpha, lr, lr_gain, lr_free, max_len, steps, seed, traces, loss, init-from)
MEMBERS = [
    ("R400X", 16, 32.0, 1.5e-4, 5e-4, 5e-5, 4096, 630, 1, BF16_27B, "kl", None),
    ("R24X600", 24, 48.0, 1.5e-4, 5e-4, 5e-5, 4096, 940, 1, BF16_27B, "kl", None),
    ("R24A400", 24, 48.0, 1.5e-4, 5e-4, 5e-5, 4096, 560, 1, BF16_27B_ALL, "kl", None),
    ("R400Xc8k", 16, 32.0, 7.5e-5, 2.5e-4, 2.5e-5, 8192, 258, 2, BF16_27B, "kl", "R400X"),
]
SOUP_RANK = 16
# Final stage: rejection-sampling fine-tune of the soup (Yuan et al. arXiv:2308.01825; STaR arXiv:2203.14465, two
# rounds of data). Cross-entropy on 2,834 correct, finished self-generated answers (grader prompt and sampling, 32k
# tokens) on a problem pool decontaminated against AIME 2024/2025 and HMMT Feb 2025: round 1 (``rft_traces_r1.pt``,
# 1,432 answers of the souped model) and round 2 (``rft_traces_r2.pt``, 1,402 answers of the round-1 fine-tune),
# generated with vLLM by scripts/curriculum/gen_pool.py in the project repo and bundled here as data. The two files
# are one logical trace set (split for GitHub's 100 MB file limit).
FINAL_STAGE = ("rft", 16, 32.0, 2.5e-5, 8e-5, 8e-6, 12288, 60, 0, [["rft_traces_r1.pt", "rft_traces_r2.pt"]], "ce", None)
KEYS = ("name", "rank", "alpha", "lr", "lr_gain", "lr_free", "max_len", "steps", "seed", "traces", "loss", "init")


def compress_checkpoint(model_name: str, checkpoint_path: str, output_path: str) -> None:
    """Quantize, restore the quantized student, train the four recovery adapters, soup them, fine-tune the soup on
    its own correct answers, and pack the result into ``compressed.pt``. The temporary dense student is deleted afterwards."""
    from decompression import decompress_checkpoint

    out_dir = Path(output_path)
    quantize_checkpoint(model_name, checkpoint_path, output_path)

    student_dir = out_dir / "_student_bf16_tmp"
    decompress_checkpoint(model_name, output_path, str(student_dir))
    path = out_dir / "compressed.pt"
    payload = torch.load(path, map_location="cpu", weights_only=False)
    states = {}
    for m in MEMBERS:
        cfg = dict(zip(KEYS, m))
        states[cfg["name"]] = recover(str(student_dir), checkpoint_path, payload["state_dict"], cfg,
                                      init=states.get(cfg["init"]) if cfg["init"] else None)
    souped = soup(str(student_dir), [states[m[0]] for m in MEMBERS], SOUP_RANK)
    del states
    if os.environ.get("CS6013_KEEP_SOUP"):  # testing aid: keep the soup state so other concise settings can be tried
        torch.save(souped, out_dir.parent / f"{out_dir.name}_soup_state.pt")
    state = souped
    if FINAL_STAGE is not None:
        state = recover(str(student_dir), checkpoint_path, payload["state_dict"], dict(zip(KEYS, FINAL_STAGE)), init=souped)
    shutil.rmtree(student_dir, ignore_errors=True)

    nbytes = pack_adapter(payload, state)
    torch.save(payload, path)
    print(f"[compress] packed recovery adapter: {nbytes / 1e6:.1f} MB", flush=True)
