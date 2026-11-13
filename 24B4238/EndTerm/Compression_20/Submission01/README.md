# Setup

```bash
uv sync
```

Compression needs one CUDA GPU with at least 40 GB of memory. The recovery stage holds the bf16
base model and the student at the same time; it was run on an A40 (48 GB). Decompression runs on
CPU.

# dtype

Base model: `torch.bfloat16`. Compressed checkpoint:
- **Decoder linears:** integer codes on a uniform grid with one fp16 step per output row,
  range-coded per tensor (lossless). Average about 3.2 bits/weight; rate per tensor type.
- **`linear_attn.in_proj_a/b`:** int8 codes.
- **Tied embedding:** integer codes, range-coded in two row classes.
- **Recovery adapter:** rank-8 low-rank correction stored as int8 factors with fp16 per-row
  scales.
- **Unchanged:** `linear_attn.A_log` and `linear_attn.norm.weight` stay float32 as in the base
  checkpoint; all other non-quantized tensors stay bfloat16.

Decompression reconstructs a dense `torch.bfloat16` model, plus those float32 tensors.

# Compress

```bash
python compress.py \
    --model_name Qwen-3.5-4B \
    --checkpoint_path <path to a local Qwen3.5-4B checkpoint directory> \
    --output_path <path to write the compressed checkpoint>
```

It runs two stages, about 12 h in total on one GPU (measured on an A100):
1. Quantization: about 11 min.
2. Training of the int8 rank-8 adapter (`compression/distill.py`):
   - 600 steps of KL distillation against the base model at `--checkpoint_path`;
   - then 60 steps of cross-entropy on concise traces (thinking cut after the first statement of the
     final answer), which teaches the model to stop once it has the answer.

Both stages use bundled data only, with no network:
- `compression/calib_tokens.bin`: calibration tokens.
- `compression/distill_traces.pt`: distillation traces.
- `compression/concise_traces.pt`: concise traces (bf16 model on MATH train levels 4-5).
- `compression/emb_seen_mask.bin`: embedding row classes.

# Decompress

```bash
python decompress.py \
    --model_name Qwen-3.5-4B \
    --checkpoint_path <path to the compressed checkpoint directory> \
    --output_path <path to write the reconstructed checkpoint>
```

Decompression does not require network access: the model architecture is
rebuilt from `config.json` inside `--checkpoint_path`.
