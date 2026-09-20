# Week06 — Compression_20 — Submission01

Base model: `Qwen/Qwen3.5-4B` (multimodal checkpoint).
dtype: `torch.float16` → mixed `int3` / `int4` / `int2`.

| component | precision |
| --- | --- |
| attention projections | int3 |
| MLP projections | int3 |
| tied embedding | int4 |
| vision tower | int2 |
| norms, biases, conv/patch-embed | float16 |

Codes are entropy-coded (deflate), so the stored size is below the nominal
bit width. Decompression restores a dense `float16` checkpoint.

## Setup

```bash
cd 24B4238/Week06/Compression_20/Submission01
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e .
```

Needs network access once to fetch the base model config and the GSM8K
calibration split into the local Hugging Face cache.

## Compress

```bash
python compress.py \
    --model_name Qwen/Qwen3.5-4B \
    --checkpoint_path Qwen/Qwen3.5-4B \
    --output_path ./compressed_checkpoint
```

`--checkpoint_path` accepts a Hugging Face hub id or a local directory
containing a Qwen3.5-4B checkpoint. Writes `model.safetensors`,
`quant_config.json`, and the config/tokenizer files to `--output_path`.

Bit widths are overridable by environment variable (defaults shown):
`CS6013_BITS_ATTN=3`, `CS6013_BITS_MLP=3`, `CS6013_BITS_EMB=4`,
`CS6013_BITS_VISION=2`, `CS6013_ENTROPY=1`, `CS6013_ROTATE=1`,
`CS6013_GROUP=128`, `CS6013_NSAMPLES=128`, `CS6013_SEQLEN=2048`.

## Decompress

```bash
python decompress.py \
    --model_name Qwen/Qwen3.5-4B \
    --checkpoint_path ./compressed_checkpoint \
    --output_path ./decompressed_model
```

`--checkpoint_path` is the **directory** produced by `compress.py` (not a
single file). `--output_path` receives a standard `torch.float16` Hugging Face
checkpoint directory, loadable with `AutoModelForImageTextToText` /
`Qwen3_5ForConditionalGeneration`.
