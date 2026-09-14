# Setup

```bash
uv sync
```

# dtype

Base model: `torch.bfloat16`. Compressed checkpoint: mixed 4-bit / 3-bit / 4-bit
(attention projections, MLP projections, tied embedding respectively; packed
2-per-byte and deflate-coded). Decompression reconstructs to `torch.bfloat16`.

# Compress

```bash
python compress.py \
    --model_name Qwen-3.5-4B \
    --checkpoint_path <path to a local Qwen3.5-4B checkpoint directory> \
    --output_path <path to write the compressed checkpoint>
```

# Decompress

```bash
python decompress.py \
    --model_name Qwen-3.5-4B \
    --checkpoint_path <path to the compressed checkpoint directory> \
    --output_path <path to write the reconstructed bf16 checkpoint>
```

Decompression does not require network access: the model architecture is
rebuilt from `config.json` inside `--checkpoint_path`.
