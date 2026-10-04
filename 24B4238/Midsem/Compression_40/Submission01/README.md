# Setup

```bash
uv sync
```

# dtype

Base model: `torch.bfloat16`. Compressed checkpoint: GPTQ integer codes with
one fp16 step per output row: attention projections on a [-127, 127] grid,
MLP projections and the tied embedding on [-63, 63]. Codes are stored one
per byte and range-coded per tensor (lossless). `linear_attn.A_log` and
`linear_attn.norm.weight` stay float32 as in the base checkpoint; other
non-quantized tensors stay bfloat16. Decompression reconstructs the original
dtypes (bf16, plus those fp32 tensors).

# Compress

```bash
python compress.py \
    --model_name Qwen-3.5-4B \
    --checkpoint_path <path to a local Qwen3.5-4B checkpoint directory> \
    --output_path <path to write the compressed checkpoint>
```

GPTQ calibration uses `compression/calib_tokens.bin` (bundled, no network).

# Decompress

```bash
python decompress.py \
    --model_name Qwen-3.5-4B \
    --checkpoint_path <path to the compressed checkpoint directory> \
    --output_path <path to write the reconstructed checkpoint>
```

Decompression does not require network access: the model architecture is
rebuilt from `config.json` inside `--checkpoint_path`.
