# CS6013 Efficient AI: model compression project (24B4238)

Compression of `Qwen3.5-4B` (`torch.bfloat16`) for the CS6013 Fall 2026 project.

## Final submissions

| Target | Code (this repo) | Compressed checkpoint (Hugging Face) | Size (fraction of bf16) |
|---|---|---|---|
| 20% | [`24B4238/Final/Compression_20/Submission01`](24B4238/Final/Compression_20/Submission01) | [24B4238-Final-Compression20-Submission01](https://huggingface.co/DhruvSavot01/24B4238-Final-Compression20-Submission01) | 0.1943 |
| 10% | [`24B4238/Final/Compression_10/Submission01`](24B4238/Final/Compression_10/Submission01) | [24B4238-Final-Compression10-Submission01](https://huggingface.co/DhruvSavot01/24B4238-Final-Compression10-Submission01) | 0.0968 |

Each submission folder is self-contained (code, bundled data, `pyproject.toml`) and has its own
`README.md` with setup, dtype, and the commands to run.

## Quick start

```bash
cd 24B4238/Final/Compression_10/Submission01   # or Compression_20
uv sync

# Rebuild the bf16 model from the compressed checkpoint (CPU is enough)
hf download DhruvSavot01/24B4238-Final-Compression10-Submission01 --local-dir compressed
uv run python decompress.py --model_name Qwen-3.5-4B \
    --checkpoint_path compressed --output_path decompressed

# Compress from scratch (one CUDA GPU with >= 40 GB)
uv run python compress.py --model_name Qwen-3.5-4B \
    --checkpoint_path <local Qwen3.5-4B checkpoint> --output_path compressed
```

Dependencies target CUDA 12.6 (PyTorch from the cu126 index).

## Repository layout

- `24B4238/Final/`: final checkpoint submissions (above).
- `24B4238/Week06/`, `Week07/`, `Week08/`: earlier submissions, including the mid-term ones.
- `24B4238/EndTerm/`: the same final models under the old folder name (superseded by `Final/`).
- `evaluation/`: evaluation harness from the course template.
- `scripts/`, `docs/`: experiment scripts and the experiment log.
- `*_submission/`: earlier prototypes.
