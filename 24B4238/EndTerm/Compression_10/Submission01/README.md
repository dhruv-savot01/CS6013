# Setup

```bash
uv sync
```

Compression needs one CUDA GPU with at least 40 GB of memory. The recovery stage holds the bf16
base model and the student at the same time; it was run on an A40 (48 GB).
`flash-linear-attention` (in `pyproject.toml`) provides the fast Gated DeltaNet kernels used
during training. Decompression runs on CPU.

# dtype

Base model: `torch.bfloat16`. Compressed checkpoint:
- **MLP (layers 2-31):** 25% of the neurons in each layer are pruned (lowest activation-weighted score);
  their `gate_proj`/`up_proj` rows and `down_proj` columns are not stored, and a packed keep-mask is.
  `down_proj` is refit on the kept neurons by least squares. The kept rows are trellis-coded at 2.0
  bits/weight with a per-row fp16 step, the same storage as all neurons at 1.5. Pruned neurons are
  restored as zeros.
- **Linear-attention `in_proj_qkv` (layers 2-31):** trellis-coded indices at 1.5 bits/weight with a
  per-row fp16 step.
- **Other decoder linears:** integer codes with one fp16 step per output row and a per-tensor
  float32 reconstruction table, range-coded per tensor (lossless).
- **`linear_attn.in_proj_a/b`:** int8 codes.
- **Tied embedding:** integer codes, range-coded in two row classes.
- **Recovery adapter:** fp16 row/column gains and a rank-16 low-rank correction stored as int8
  factors with fp16 per-row scales. It is the uniform average (model soup) of four recovery runs on the
  same quantized base, refit to rank 16 by SVD, then fine-tuned on the model's own correct answers.
- **Unchanged:** `linear_attn.A_log` and `linear_attn.norm.weight` stay float32; all other
  non-quantized tensors stay bfloat16.

Decompression reconstructs a dense `torch.bfloat16` model, plus those float32 tensors.

# Compress

```bash
python compress.py \
    --model_name Qwen-3.5-4B \
    --checkpoint_path <path to a local Qwen3.5-4B checkpoint directory> \
    --output_path <path to write the compressed checkpoint>
```

It runs two stages, about 29 h in total on one A40 (about 19 h on an L40):
1. Quantization and pruning: about 65 min.
2. Recovery: four KL-distillation runs against the base model at `--checkpoint_path`
   (`compression/__init__.py`, MEMBERS: rank 16 for 630 steps; rank 24 for 940 steps; rank 24 on all
   27B traces for 560 steps; rank 16 with 8192-token windows for 258 steps, continued from the first),
   then their uniform average refit to rank 16 (`compression/soup.py`), then 60 steps of
   cross-entropy on `compression/rft_traces.pt` (rejection-sampling fine-tune; FINAL_STAGE).

Both stages use bundled data only, with no network:
- `compression/calib_tokens.bin`: calibration tokens.
- `compression/distill_traces.pt`: distillation traces (bf16 model, MetaMathQA train questions).
- `compression/teacher27b_stage{1,2,3}.pt`, `compression/teacher27b_all_stage{1,2,3}.pt`: correct
  Qwen3.5-27B traces on a problem pool decontaminated against AIME 2024/2025 and HMMT Feb 2025
  (up to 12,288 tokens, and all lengths).
- `compression/rft_traces.pt`: 1,432 correct, finished answers of the souped model itself (grader prompt
  and sampling, 32k tokens) on the same decontaminated pool, generated with vLLM before packaging.
- `compression/assets/token_counts.pt`: embedding row classes.

# Decompress

```bash
python decompress.py \
    --model_name Qwen-3.5-4B \
    --checkpoint_path <path to the compressed checkpoint directory> \
    --output_path <path to write the reconstructed checkpoint>
```

Decompression does not require network access: the model architecture is
rebuilt from `config.json` inside `--checkpoint_path`.
