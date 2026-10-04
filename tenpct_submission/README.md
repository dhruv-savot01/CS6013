# 10% tier submission (<= 1.60 b/w all-in): best build `t10_T1_R2`

Result: **838,632,616 B = 9.97% of the bf16 text tower (1.595 b/w)**, counting codes, scales,
LUTs, trellis tables and the recovery adapter (`scripts/nl_size.py`).
MATH-500 graded protocol (80 problems x 4 samples, seed 0, T=1, 32K, thinking on): **0.6312**.
bf16 scores 0.8812, so the delta is -25.0 pts (paired permutation p<0.001), with 99/320 truncated vs 27 for bf16.
This has not yet been confirmed on seed 1.

## What the build does

1. **Rotation:** randomized Hadamard on both dims of every decoder linear (128-blocks, seeded).
2. **GPTQ calibration:** 128 x 2048 tokens of bf16 thinking traces on MetaMathQA *train*
   questions (`CS6013_CALIB_FILE`). No MATH test data.
3. **Trellis quantization** (layers 2-31 `mlp.gate/up/down_proj`, `linear_attn.in_proj_qkv`):
   QTIP-style bitshift trellis, L=12 state bits, k=3 bits per V=2 weights (1.5 b/w), random Gaussian
   codebook, Viterbi on 64x16 tiles. It is combined with BlockLDLQ (16-column blocks) and a per-row
   step with a least-squares refit.
4. **ECSQ on all other linears:** uniform decisions with step alpha*RMS(row). alpha is solved for the
   target entropy, with one GPTQ re-run to correct the rate. Reconstruction comes from a per-tensor LUT
   (bin centroids, refit by least squares in the Hessian metric). Codes are range-coded.
   Rates: z 1.35, out 2.25, FA q 1.6, k/v 3.0, o 2.4. Layers 0-1 get +0.5 and stay ECSQ.
   `in_proj_a/b` use per-row absmax INT8.
5. **Embedding (tied):** frequency-aware. 23,304 math-seen rows at 3.0 b and the rest at 0.6 b
   (`compression/assets/token_counts.pt`). It uses GPTQ against the lm_head Hessian + I, with
   input-dim RHT only.
6. **Recovery** (`scripts/tenpct/recover.py`):
   - Trains an int8 rank-16 LoRA plus fp16 per-row/col gains on every quantized linear, plus all
     raw-stored norms, dt_bias and A_log.
   - Loss is forward KL to the bf16 teacher on 5,395 finished bf16 traces (MetaMathQA train).
   - 176 steps (accum 16, max-len 4096, lr 1.5e-4 cosine, 100 min on one A40).
   - `scripts/tenpct/pack_adapter.py` stores the adapter inside `compressed.pt`.
   - `decompress.py` restores W' = diag(g) W diag(c) + s*B*A as a dense bf16 HF directory.

## Reproduce

Run from the repo root. Compute nodes need `HF_HUB_OFFLINE=1`; the sbatch scripts set it.

```bash
# 1) base (~65 min on A40)
cd tenpct_submission
CS6013_CALIB_FILE=~/cs6013_work/calib/thinking_traces.pt \
CS6013_TRELLIS="mlp.gate_proj=3/2,mlp.up_proj=3/2,mlp.down_proj=3/2,linear_attn.in_proj_qkv=3/2" \
CS6013_RATE_EMB_UNSEEN=0.6 \
python compress.py --model_name Qwen-3.5-4B --checkpoint_path <bf16 snapshot> --output_path ~/cs6013_work/nl/t10_T1_trellis
python decompress.py --model_name Qwen-3.5-4B --checkpoint_path ~/cs6013_work/nl/t10_T1_trellis --output_path ~/cs6013_work/nl/t10_T1_trellis_hf
cd ..
# 2) recovery (fla kernels from a private dir: uv pip install --target ~/cs6013_work/tenpct/pylib --no-deps flash-linear-attention fla-core==0.5.2 einops)
PYTHONPATH=~/cs6013_work/tenpct/pylib python scripts/tenpct/recover.py --student ~/cs6013_work/nl/t10_T1_trellis_hf \
  --compressed ~/cs6013_work/nl/t10_T1_trellis/compressed.pt --traces ~/cs6013_work/distill/traces.pt \
  --out ~/cs6013_work/tenpct/runs/T1_R2 --max-steps 3000 --minutes 100 --rank 16 --alpha 32 --lr 1.5e-4 --seed 1
python scripts/tenpct/pack_adapter.py --src ~/cs6013_work/nl/t10_T1_trellis --state ~/cs6013_work/tenpct/runs/T1_R2/state.pt --out ~/cs6013_work/nl/t10_T1_R2
python scripts/nl_size.py ~/cs6013_work/nl/t10_T1_R2/compressed.pt
# 3) restore + eval
(cd tenpct_submission && python decompress.py --model_name Qwen-3.5-4B --checkpoint_path ~/cs6013_work/nl/t10_T1_R2 --output_path ~/cs6013_work/nl/t10_T1_R2_hf)
TAG=t10_T1_R2 MODEL=~/cs6013_work/nl/t10_T1_R2_hf sbatch scripts/run_math500_vllm.sbatch
```

The cluster wrapper is `scripts/tenpct/run_steps.sbatch` with step file
`~/cs6013_work/tenpct/steps/jobB.sh`. The time-bounded schedule means the step count depends on throughput.

## Sources to cite

- GPTQ, arXiv:2210.17323.
- QuIP# (RHT, BlockLDLQ), arXiv:2402.04396.
- QTIP (bitshift trellis), arXiv:2406.11235; Marcellin & Fischer, TCQ, IEEE T-Comm 1990.
- ECSQ: Chou, Lookabaugh & Gray, IEEE T-IT 1989; Gish & Pierce, IEEE T-IT 1968.
- constriction range coder (github.com/bamler-lab/constriction).
- Math-trace calibration, arXiv:2504.04823.
- LoRA, arXiv:2106.09685; QLoRA, arXiv:2305.14314.
- EfficientQAT (step/E2E-QP training), arXiv:2407.11062; DoRA (magnitude vectors), arXiv:2402.09353.
- Reasoning-QAT (distillation from the bf16 teacher), arXiv:2601.14888.
- Recover-LoRA, arXiv:2606.04238.
- GKD / on-policy distillation, arXiv:2306.13649 (prepared, not run).
- flash-linear-attention kernels (github.com/fla-org/flash-linear-attention).
