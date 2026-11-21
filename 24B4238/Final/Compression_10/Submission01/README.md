# Setup

```bash
uv sync
```

Requires Python 3.12 and a CUDA 12.6 compatible driver (PyTorch is installed from the cu126 index in
`pyproject.toml`).

- Compression: one CUDA GPU with at least 40 GB of memory (tested on A40 48 GB and L40). About 29 h on
  an A40, about 19 h on an L40.
- Decompression: runs on CPU; no GPU needed. A few minutes.

Neither pipeline downloads anything: all data used by compression is bundled under `compression/`
(`*.pt`, `*.bin`, `assets/`), and decompression reads only `--checkpoint_path`.

# dtype

- Base model: `torch.bfloat16`.
- Compressed checkpoint (`compressed.pt`): about 1.5 bits/weight on average for the decoder linears,
  stored as trellis-coded and range-coded integer codes with fp16 scales and packed bit masks; int8 for
  a small adapter and for `linear_attn.in_proj_a/b`. `linear_attn.A_log` and `linear_attn.norm.weight`
  stay `torch.float32` and the remaining small tensors stay `torch.bfloat16`, as in the base checkpoint.
- Decompressed model: `torch.bfloat16` (with the same float32 tensors as the base checkpoint).

# Compress

```bash
python compress.py \
    --model_name Qwen-3.5-4B \
    --checkpoint_path <path to a local Qwen3.5-4B checkpoint directory> \
    --output_path <path to write the compressed checkpoint>
```

`--output_path` receives `compressed.pt` plus the config and tokenizer files; this directory is what
is uploaded to Hugging Face.

# Decompress

```bash
python decompress.py \
    --model_name Qwen-3.5-4B \
    --checkpoint_path <path to the downloaded compressed checkpoint directory> \
    --output_path <path to write the bfloat16 checkpoint>
```

`--output_path` receives a standard Hugging Face model directory (`config.json`, safetensors weights,
tokenizer files) that loads with `transformers` or vLLM.
