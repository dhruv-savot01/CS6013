# CS6013 compression project: complete record of everything tried

> **Read this first.** This is a technical record: data, numbers, recipes, failures and sources.
> It is meant as raw material for *you* to write the report from.
> - The course has a strict no-AI policy for the report (any AI involvement, even grammar fixes,
>   zeroes the project). So none of these notes are written to be pasted in, and none should be.
> - Everything here is traceable to `docs/experiments.md`, the result JSONs in `evaluation/results/`
>   and the git history.

Contents:
1. Setup and accounting
2. Evaluation protocol
3. Submission history
4. Phase 0: Qwen3-4B-Instruct (old model)
5. Phase 1: Qwen3.5-4B, first attempts and lessons
6. Lossless-coding ceiling
7. 40% tier (final, frozen)
8. 20% tier
9. 10% tier
10. Second benchmark: AIME 2024+2025
11. Failure analysis
12. Track 2: hardware speedup analysis
13. Bugs found along the way
14. Dead ends (measured)
15. Process / AI usage
16. Sources to cite
17. Where things are (paths)

---

## 1. Setup and accounting

### Model

- **Model:** `Qwen/Qwen3.5-4B`, which is natively a vision-language model.
  - The text decoder has 32 layers: 24 Gated DeltaNet (linear-attention) layers and 8 full-attention
    layers.
  - Hidden size 2560, MLP width 9216, vocabulary 248,320.
  - The embedding is tied to lm_head.
- **Text tower:** 4,205,751,296 params = **8,411,502,592 B in bf16**.
  - All "% of bf16" figures in this file are against this number. The vision tower is excluded,
    following Track 1 accounting.
- **Parameter split:**

  | group | params |
  | --- | ---: |
  | embedding | 635.7M (15%) |
  | MLP | 2,264.9M |
  | linear-attention | 1,010.6M |
  | full-attention | 293.6M |
  | other | ~1M |
  | MTP head (separate) | 120.6M |

- **Linear-attention layer:** `in_proj_qkv` (8192x2560), `in_proj_z` (4096x2560), `in_proj_a/b`
  (32x2560 gates), `out_proj` (2560x4096), plus conv1d, `A_log`, `dt_bias` and a norm.
- **Full-attention layer:** `q_proj` (8192x2560, which includes the gate), `k/v_proj` (1024x2560) and
  `o_proj` (2560x4096).

### Budgets

| tier | max bytes | bits/weight |
| --- | ---: | ---: |
| 40% | 3,364.6 MB | 6.40 |
| 20% | 1,682.3 MB | 3.20 |
| 10% | 841.2 MB | 1.60 |

### Measuring size

- **Tool:** `scripts/nl_size.py` measures actual bytes: codes + histograms + scales + LUTs + trellis
  tables + adapters + pass-through tensors.
- The tied lm_head is counted once.
- The model was switched from Qwen3-4B-Instruct to Qwen3.5-4B mid-project. Earlier numbers refer to
  the old model.

## 2. Evaluation protocol (what the numbers mean)

### Graded protocol

From `docs/updated_instructions.pdf` section 3.2: **temperature 1, 32K max tokens, thinking on.**

### Our evaluation

- **Engine:** vLLM 0.30 with continuous batching (`evaluation/evaluate_math500_vllm.py`).
  - About 10-90 min per arm on one A40.
  - The HF `generate` path at batch 20 completed zero problems in 45 min.
- **Sample:** 80 MATH-500 problems, stratified by level using largest-remainder quotas
  (L1 7, L2 14, L3 17, L4 21, L5 21), with 4 samples per problem, giving 320 answers per arm.
- **Statistics:**
  - Paired per-problem permutation test vs a bf16 control from the same script
    (`scripts/compare_vllm_arms.py`).
  - Noise is about ±2-3 points.
  - Winners are re-checked on a fresh sample (seed 1; 68 of its 80 problems are new).
- **Diagnostics:**
  - per-level accuracy;
  - truncation count (hit 32K);
  - "no boxed answer";
  - "wrong but boxed".

  These separate "lost precision" from "generation broke".
- **Second benchmark:** AIME 2024+2025, all 60 problems x 4 samples (section 10).

### Earlier protocols, now superseded (kept as lessons)

| protocol | problem |
| --- | --- |
| MMLU-Pro math (multiple choice) on the old model | too easy: INT4 looked lossless there but lost on MATH-500 |
| MATH-500 greedy, 2,048 tokens | 27-34% of answers cut off mid-thinking; bf16 scored only 0.448 |
| MATH-500 greedy, 16K, HF batched | 25 h/arm; truncated 11/80 bf16 traces; greedy chaos made identical methods differ by 4.8 pts |

### bf16 reference

| benchmark | accuracy | truncated |
| --- | ---: | ---: |
| MATH-500 seed 0 | **0.8812** | 27/320 |
| MATH-500 seed 1 | **0.8750** | 26/320 |
| AIME 2024+2025 | **0.4333** | 137/240 |

## 3. Submission history (graded leaderboard entries)

| week | tier | build | size | known accuracy |
| --- | --- | --- | ---: | --- |
| Week05 | 40% | attn4/mlp4/emb4, RHT+GPTQ, packed + deflate (= arm C) | 22.3% | MATH-500 full greedy 16K: 0.722 (bf16 0.840) |
| Week05 | 20% | attn4/mlp3/emb4, RHT+GPTQ, deflate (= arm D) | 19.1% | 0.390 (collapse) |
| Week06 | 40% / 20% | same two builds re-packaged (uv/packaging fixes) | 22.3% / 19.1% | as above |
| **Week07** | **40%** | **nlE2: 8/7/7-bit GPTQ, range-coded, trace-calibrated** | **39.48%** | **0.8906 / 0.8750 = bf16** |
| (not submitted) | 20% | ecsq rev-3 + r8 distillation | 19.99% | 0.8594 |
| (not submitted) | 10% | t10_T1_R2 | 9.97% | 0.6312 |

Week05/06 used the 4-bit build for the 40% slot. That build was far below 40%, so it wasted budget,
and the Week07 change spends that budget back on precision.

---

## 4. Phase 0: old model (Qwen3-4B-Instruct-2507), MMLU-Pro math proxy

Reference: 4,022,468,096 params = 8,044,936,192 B.

| method | ratio | MMLU-Pro math (n) | verdict |
| --- | ---: | --- | --- |
| bf16 | 1x | 0.8756 (1351) / 0.865 (200) | |
| INT8 RTN per-channel | 1.67x | 0.8756 (1351) | indistinguishable; 66 flips cancel |
| INT4 g128 RTN | 3.03x | 0.820 (200) | the only arm distinguishable from bf16 (p 0.049) |
| INT4 + RHT | 3.03x | 0.845 | rotation alone: n.s. (p 0.42) |
| INT4 + GPTQ | 3.03x | 0.850 | |
| INT4 + GPTQ + RHT | 3.03x | **0.890** | rotation pays only with Hessian-aware rounding (p 0.039) |

### Mechanism

- **Weights were already incoherent.** max/RMS was about 2.9 before rotation, and 2.83 is the random
  floor.
- RHT on outlier-planted synthetic weights improved INT4 error 2.7x. On the real weights the gain was
  only 1.01-1.05x.
- So the rotation acts through the Hessian, i.e. the activation outliers (LLM.int8 observation).

### MATH-500 reality check

- INT4+GPTQ+RHT scored 0.798 vs 0.826 on the full 500 (McNemar p 0.038).
- The loss was concentrated at levels 4-5, which have long reasoning chains.

**Lesson:** an easy proxy can hide reasoning damage.

## 5. Phase 1: Qwen3.5-4B, first attempts and lessons

### Truncation lesson

- At 2,048 tokens bf16 scored 0.448, because 27-34% of answers were cut off mid-`<think>`.
- At 16K (greedy, full 500):

  | arm | accuracy |
  | --- | ---: |
  | bf16 | 0.840 |
  | INT8 RTN | 0.800 |
  | INT4 RHT+GPTQ | 0.676 |

- The gap widened from level 1 to level 5.

### Rotation audit

- Was INT4 bad because of a bug? No.
  - The round trip is exact (1e-6).
  - The Hessian transform identity holds (1e-7).
  - Every module lands on the same 11.7% relative error. That is the theoretical scalar 4-bit floor
    for Gaussian weights (predicted 11.2%).

### KL probe (`scripts/quant_probe.py`, 20 s per policy)

| bits (scalar RTN, rotated, g128) | ppl | KL/token |
| ---: | ---: | ---: |
| bf16 | 2.665 | - |
| 8 | 2.666 | 0.00065 |
| 4 | 2.778 | 0.048 |
| 3 | 4.088 | 0.433 |
| 2 | 489,950 | 12.2 |

- Attention-side projections are about 2x more sensitive per parameter than the MLP
  (20.2 vs 10.8 KL per B params at INT4).
- KL predicted the INT3-MLP collapse quantitatively: KL 0.188 led to a predicted 0.40-0.55, and the
  actual result was 0.39.

### Other experiments

| experiment | result |
| --- | --- |
| 50% unstructured magnitude pruning | KL 0.45 at about 9 b/w stored, vs INT4's 0.048 at 4.1 b/w; dominated |
| 2:4 semi-structured pruning | KL 1.50, ppl 11.9; dominated |
| quantize tied embedding INT4 | +0.05 ppl; on MATH-500 arm C 0.722 vs arm B 0.724, i.e. **free** (33.8% -> 22.3%) |
| MLP INT3 (arm D, 19.1%) | **0.390**, parse rate 0.726. Levels 1-2 also collapse (-28/-40 pts), so generation broke |
| rotation-seed search (24 seeds) | 0.1-0.4% better proxy. RHT makes the error isotropic, so all rotations are equivalent |
| E8 lattice, exact 2^16 codebook, 2.0 b/w | ppl 20.3 vs scalar 490k (24,000x better) but unusable; QuIP# needs LDLQ + fine-tuning on top |
| STE quantization-aware layer reconstruction | -42% layer-output MSE vs RTN; never compared against GPTQ |
| entropy-constrained (RDO) rounding | at most 0.009 bits. Uniform + entropy coding is already within 0.25-0.29 b of rate-distortion (Gish-Pierce) |
| GRPO on a 16.9% build (LoRA r32, GSM8K) | reward +4.1 sigma, clipped completions 84% -> 66%. RL repairs *stopping*, not math |

## 6. Lossless-coding ceiling (why "lossless 40%" means "no accuracy loss")

- Per-channel INT8 codes from this model have an order-0 entropy of **6.95 b/w**, i.e. **43.5% of
  bf16**. That is short of 40% with any lossless coder.
- **Measured on real weights:**

  | idea | gain |
  | --- | ---: |
  | order-1 context | 0.019 b/w |
  | cross-layer delta | -0.5 b/w (worse) |
  | row dedup | 0 |
  | permutation canonicalisation | 0.0046 b/w (exact ceiling) |
  | sparsity / RLE | 0 (P(0) = 1.3%) |
  | exact low-rank | none (full rank) |
  | zlib | 1.173x |
  | lzma | 1.178x |

- **Float-lossless methods** (DFloat11, ZipNN, Huff-LLM) only compress the bf16 exponent field, about
  1.45x at best, and INT8 codes have no exponent field.
- **Per-tensor INT8** compresses better (Mao et al., arXiv:2403.01384), but only because it already
  gave up accuracy.
- **Conclusion:** 40% needs a lossy step. The goal became bf16-level accuracy at 40%, with the only
  bit-exact lossless stage being the entropy coder.

## 7. 40% tier: final frozen build (Week07/Compression_40/Submission01)

Step-by-step: `docs/compression40_implementation.md`.

### Recipe

1. **Load and keep fp32 tensors.** Load bf16 on CPU, and pass the 48 fp32 tensors (`A_log`,
   `linear_attn.norm`) through from safetensors.
2. **Calibration:** 128 x 2048 tokens of **bf16 thinking traces** on 480 MetaMathQA *train* questions,
   rendered in the chat template.
3. **GPTQ/LDLQ, layer by layer**, with sequential error compensation (each layer is calibrated on the
   already-quantized model's activations).
   - One fp16 step per output row.
   - **No rotation.**
   - qmax: attention 127 (8-bit), MLP 63 (7-bit).
4. **Embedding:** RTN on the 7-bit grid (qmax 63), per row.
5. **Static per-tensor range coding** (constriction): within 0.001 b/w of order-0 entropy, the only
   lossless stage.
6. **Decompress:** range-decode, dequantize, `tie_weights`, then save a dense bf16 HF directory.

### Result

**3,321,067,504 B = 39.48% (6.317 b/w).**

### Arms

| arm | % bf16 | MATH-500 seed 0 | delta | p | note |
| --- | ---: | ---: | ---: | ---: | --- |
| nlC 7/7/7 per-row (greedy 16K) | 38.28% | 0.800 | | 0.11 | old protocol; gap = runaway generations |
| nlA 6/6/8 g128 (greedy 16K) | 38.05% | 0.8125 | | 0.23 | group scales flatten the histogram (+0.8 b/w) |
| INT8 everywhere + fp32 fix | 44.24% | 0.8812 | +0.0 | 1.00 | the pipeline itself costs nothing |
| 8/8/6 | 42.64% | 0.9000 | +1.9 | 0.18 | |
| 8/7/8 | 41.01% | 0.8781 | -0.3 | 1.00 | |
| 8/7/6, zlib | 39.41% | 0.8531 | -2.8 | 0.16 | |
| nlE1 8/7/7, range coder, GSM8K calibration | 39.48% | 0.8750 | -0.6 | 0.86 | |
| **nlE2 8/7/7, range coder, trace calibration** | **39.48%** | **0.8906** | **+0.9** | 0.64 | **frozen** |
| nlE2, seed 1 (fresh problems) | 39.48% | 0.8750 | 0.0 | 1.00 | bf16 seed 1 = 0.8750 |
| frozen package rebuilt from its own folder | 39.48% | 0.8906 | +0.9 | 0.71 | byte-identical |

- **Pooled over both samples:** bf16 0.8781 vs nlE2 0.8828.
- **By level, seed 0:**

  | | L1 | L2 | L3 | L4 | L5 |
  | --- | ---: | ---: | ---: | ---: | ---: |
  | nlE2 | .964 | 1.00 | .941 | .869 | .774 |
  | bf16 | .893 | 1.00 | .926 | .857 | .786 |

### Decisions that mattered

1. Graded protocol (greedy and 16K overstated the damage).
2. fp32 fix (norm weights were off by up to 2.4e-3).
3. Range coder vs zlib (zlib wasted 0.07-0.40 b/w, about 0.9% of bf16).
4. Thinking-trace calibration (0.8906 vs 0.8750 with GSM8K).
5. Per-row instead of group-128 steps.
6. No RHT: at a high rate, rotation Gaussianizes the weights and *raises* code entropy.

## 8. 20% tier

### 8.1 Research (two research agents plus a deep round)

Output-weighted error hw = tr(E H E^T)/tr(W H W^T) at about 3 b/w, relative to ECSQ+GPTQ:

| method | relative hw |
| --- | ---: |
| INT3 g128 RTN | 3.89 |
| INT3 g128 GPTQ | 1.68 |
| INT3 g128 GPTQ+RHT | 1.31 |
| E8 two-stage (QuIP#-like) | 1.21 |
| ECSQ+GPTQ | 1.00 |
| 4-D VQ + RHT (GPTVQ-like) | 0.97 |
| **ECSQ+GPTQ+RHT** | **0.87** |
| trellis, 12-bit state + RHT (QTIP-like) | 0.72 |

- **ECSQ** (entropy-constrained scalar quantization): uniform step = alpha x RMS(row), with alpha
  bisected so the code entropy hits the target rate, followed by entropy coding.
- **Bug found:** the old INT3 path scaled by amax/3, so it never used level -4. It carried only
  2.21 bits of entropy while paying for about 2.5.
- **Sensitivity ranking** (KL per 100M params at about 2.5 b/w):

  | group | KL per 100M params |
  | --- | ---: |
  | lin-attn a/b gates | 0.043 |
  | full-attn k/v | 0.039 |
  | full-attn o | 0.016 |
  | layers 0-1 | 0.0138 |
  | lin-attn out | 0.0134 |
  | layer-31 full-attn | 0.0104 |
  | q | 0.0054 |
  | qkv | 0.0052 |
  | down | 0.0051 |
  | gate/up | 0.0045 |
  | z | 0.0040 |
  | embedding as lm_head | 0.0034 |
  | embedding as input | 0.0010 |

- **Embedding:** only about 20-30k of the 248k tokens ever occur in math text. Frequency-aware rates
  (seen rows about 3.1 b, rest about 1.7) cost about 1.8 b/w. Do NOT hard-prune the vocabulary: bf16
  picks an "unseen" token as top-1 at 23 of 4,096 positions.
- **User-proposed: low-rank. Measured, loses.**
  - There is no low-rank structure: 90% of the energy needs 1,550-1,700 of 2,560 ranks.
  - Pure (whitened) low-rank at 3.2 b/w is 10-60x worse than ECSQ+GPTQ (gate 0.042 vs 0.0043;
    q 0.015 vs 0.0015; down 0.119 vs 0.017).
  - LQER/CALDERA-style hybrids lose to spending the same bits on the quantizer.
  - An embedding low-rank is catastrophic (KL 4-5).
  - Low-rank is only useful as a small *trained* correction, i.e. the LoRA below.
- **User-proposed: math-subspace rotation (ResQ-style). Measured, loses.**
  - The math subspace is real: the top 32 Hessian eigenvectors hold 57-65% of the trace, and the
    coding gain is 1.9-2.1 bits.
  - But storing W·U_k at 8 bits plus the residual is 19-23% *worse* than uniform ECSQ+GPTQ+RHT at
    equal bits (gate 0.00499 vs 0.00420; k 0.00382 vs 0.00311).
  - Water-filling is worse still. GPTQ already harvests that gain in the original basis.
  - Math vs generic-text subspace overlap is only 0.28-0.39, which is why *math calibration* is the
    right way to use it.

### 8.2 Builds and results (MATH-500 seed 0; bf16 0.8812)

| build | % bf16 | acc | delta | p | trunc | no-box | L1/L2/L3/L4/L5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| arm D attn4/mlp3 (Week05/06, greedy, full 500) | 19.1% | 0.390 | | | | | .67/.57/.44/.35/.18 |
| stage 1: ECSQ+GPTQ+RHT, sensitivity rates | 19.75% | 0.2437 | -63.8 | <.001 | 69 | 195 | .607/.482/.250/.155/.048 |
| + r8 int8 LoRA KL distillation, step 60 | 19.97% | 0.8406 | -4.1 | 0.063 | 32 | 28 | .857/1.00/.926/.869/.631 |
| same, step 160 | 19.97% | 0.8375 | -4.4 | 0.044 | 38 | 28 | .786/1.00/.926/.845/.667 |
| **rev-3 + r8 distillation (100 steps)** | **19.99%** | **0.8594** | **-2.2** | **0.31** | 33 | | .857/1.00/.897/.857/.738 |

- **Stage-1 failure mode:** repetition loops, e.g. "Wait, the label ($x$ is at (4.5,3)." repeated
  N times.
  - 195/320 answers have no boxed answer; only 69 of those hit 32K.
  - 141 stopped without an answer.
  - The reasoning is coherent before it locks up. This matches arXiv:2606.02011.
- **Distillation (`scripts/distill_lora.py`):**
  - Teacher data: 5,395 finished bf16 thinking traces on MetaMathQA train questions (12.4M tokens).
  - Student: frozen quantized model + rank-8 LoRA on all 248 decoder linears.
  - Loss: forward KL(teacher || student) on response tokens, 6K windows (half end at the true end of
    the trace, to teach termination).
  - Optimizer: lr 2e-4 cosine, accum 16; 356 tok/s on an A40.
  - Logits are never materialized over 248k x sequence; KL is computed in checkpointed chunks.
  - **Adapter stored int8 with per-row fp16 scales: 18.5 MB = 0.0352 b/w** (rank 16 would not fit).
  - KL/token: 0.129 at step 1, then 0.041 at 40, then 0.021 at 160 (saturated). Rev-3 reached 0.0116.
  - Recovery is fast: about 60 steps, about 1,000 traces.
- **Rev-3 changes:**
  1. Fixed a bug where the 8-bit a/b gates were *clipped* (relative error 0.94 in rev-1/2, found by
     the 10% agent).
  2. Frequency-aware embedding: 29,936 math-seen rows at 3.1 b, the rest at 1.7 b.
  3. The bits this freed raised MLP (gate/up 3.25, down 3.35) and lin-attn (qkv 3.3, z 3.2).

  Base is 19.77% (3.163 b/w); with the adapter, 19.99%.
- **Rev-3 rates:**

  | tensor | b/w |
  | --- | ---: |
  | gate/up | 3.25 |
  | down | 3.35 |
  | lin-attn qkv | 3.3 |
  | lin-attn z | 3.2 |
  | lin-attn a/b | 8 (per-row INT8) |
  | lin-attn out | 3.75 |
  | full-attn q | 3.25 |
  | full-attn k/v | 4.5 |
  | full-attn o | 4.0 |
  | layers 0-1 | +0.5 |
  | embedding | 3.1 / 1.7 |

  RHT is on (block 128, two-sided).
- **Rev-2** was built but cancelled once the clipping bug was found.
- **Not done:** seed-1 confirmation, and packaging as a submission folder.

## 9. 10% tier (a separate agent; `tenpct_submission/`)

### Recipe (start from the 20% recipe)

1. **Rotation:** two-sided RHT.
2. **QTIP-style bitshift trellis** on MLP and lin-attn qkv, layers 2-31.
   - L=12 state bits, k=3 bits per V=2 weights = **1.5 b/w fixed rate**, random Gaussian codebook.
   - Viterbi on 64x16 tiles, with BlockLDLQ (16-column blocks).
   - Weighted error relative to ECSQ: gate 0.72, up 0.73, down 0.83, qkv 0.85.
   - Build time about 65 min vs 14.
3. **ECSQ elsewhere with a per-tensor reconstruction LUT** (bin centroids, then a least-squares refit
   in the Hessian metric): -17% error at no size cost. Plus a GPTQ rate correction.
4. **Rates:**

   | tensor | b/w |
   | --- | ---: |
   | z | 1.35 |
   | out | 2.25 |
   | full-attn q | 1.6 |
   | full-attn k/v | 3.0 |
   | full-attn o | 2.4 |
   | a/b | INT8 per-row |
   | layers 0-1 | +0.5 |

5. **Frequency-aware embedding:** 23,304 seen rows at 3.0 b, the rest at 0.6 b, GPTQ against the
   lm_head Hessian + I.
6. **Recovery (`scripts/tenpct/recover.py`):**
   - Trained: int8 LoRA (rank 12 or 16) + fp16 per-row/col gains on every linear, plus all raw-stored
     norms, `dt_bias` and `A_log`. Those last three are stored anyway, so they cost no bits.
   - Same KL objective and teacher traces as the 20% tier.
   - fla kernels at about 920 tok/s.

### Results

| arm | % bf16 | b/w | KL proxy | MATH-500 s0 | delta | trunc | verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| T0 ECSQ+LUT base | 9.61% | 1.537 | 0.303 | 0.0813 | -80.0 | 305 | collapses (non-termination) |
| T1 = T0 + trellis | 9.51% | 1.521 | 0.215 | not run | | | kept: -29% KL with fewer bits |
| T0_R1 = T0 + r12 recovery (267 steps) | 9.97% | 1.595 | 0.158 | 0.5344 | -34.7 | 114 | |
| **T1_R2 = T1 + r16 recovery (176 steps)** | **9.97%** | **1.595** | **0.127** | **0.6312** | **-25.0** | **99** | **best** |
| R3 on-policy distillation round | | | | not run | | | prepared, cancelled |

- **KL proxy for reference:** 40% frozen 0.0012; 20% stage 1 (before distillation) 0.141.
- **Did not help:**
  - Lloyd-trained trellis codebooks: +1.3%, overfit.
  - Least-squares LUT and row-scale refits: under 1%.
- **Size:** 838,632,616 B.
- **Not done:** seed-1 confirmation.

## 10. Second benchmark: AIME 2024 + 2025 (all 60 problems x 4 samples, same protocol)

`evaluate_math500_vllm.py --dataset aime`; data from `HuggingFaceH4/aime_2024` and
`MathArena/aime_2025`.

| arm | % bf16 | AIME acc (of 240) | delta | p | trunc | 2024 / 2025 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| bf16 | 100% | 0.4333 | | | 137 | .442 / .425 |
| 40% frozen | 39.48% | 0.4208 | -1.2 | 0.66 | 141 | .467 / .375 |
| 20% rev-3 | 19.99% | 0.3875 | -4.6 | 0.13 | 152 | .400 / .375 |
| 20% rev-1 step 60 | 19.97% | 0.3375 | -9.6 | 0.001 | 149 | .333 / .342 |
| 10% T1_R2 | 9.97% | 0.0625 | -37.1 | <.001 | 220 | .058 / .067 |

- **The budget dominates.** bf16 itself hits 32K on 57% of AIME samples, and every bf16 answer that
  finished was correct (103/103). Absolute AIME accuracy therefore mostly measures finishing within
  budget. Compare the gaps between arms.
- **The 40% build matches bf16 on AIME as well** (0.4208 vs 0.4333, p 0.66). This independently
  confirms the MATH-500 result on harder, unseen problems.
- **Rev-3 beats rev-1 on both benchmarks**, so the clipping fix and frequency-aware embedding are a
  real improvement.
- **The 10% build degrades much more on AIME** (-37 vs -25 pts) because AIME is all long-horizon.

## 11. Failure analysis (best 10% build vs bf16)

**How answers end:**

| outcome | MATH-500 bf16 | MATH-500 10% | AIME bf16 | AIME 10% |
| --- | ---: | ---: | ---: | ---: |
| correct | 282 | 202 | 104 | 15 |
| hit 32K while still reasoning | 24 | 93 | 136 | 219 |
| finished, wrong answer | 14 | 25 | 0 | 4 |
| repetition loop | 0 | 0 | 0 | 1 |

**Takeaways:**
- About 80% of the lost points are budget exhaustion. The model is not looping; it is *inefficient*:
  the median answer is 37K characters vs 21K for bf16.
- **By level:**

  | level | 10% | bf16 | of the 10% failures: truncated / wrong |
  | --- | ---: | ---: | --- |
  | L1 | .786 | .893 | |
  | L2 | .964 | 1.00 | |
  | L3 | .574 | .926 | 19 / 10 |
  | L4 | .690 | .857 | 17 / 9 |
  | L5 | **.345** | .786 | 52 / 3 |

- **By subject** (correct answers, 10% / bf16):

  | subject | 10% | bf16 |
  | --- | ---: | ---: |
  | Intermediate Algebra | **23** | 57 |
  | Geometry | **21** | 41 |
  | Precalculus | 13 | 20 |
  | Counting & Probability | 29 | 34 |
  | Number Theory | 24 | 31 |
  | Prealgebra | 28 | 31 |
  | Algebra | 64 | 68 |

  Long-derivation subjects collapse. Short ones survive.
- **Genuine wrong answers** cluster in geometry and angles (240 for 180°; 360° for 72°), plus:
  - a dropped base subscript (40 for 40₉);
  - a combinatorics count off by 2x;
  - one literal `\boxed{ANSWER}` copied from the prompt template.
- **AIME:** it solves only the easiest problems (5 of the 33 that bf16 solves).

**Comparison with the 20% tier:**
- Before distillation, the 20% tier failed by *repetition loops* (141 stopped without an answer).
  Distillation removed them.
- The 10% tier after recovery fails by *slow reasoning*: no loops, but it overruns the budget.
- The targeted fix is on-policy distillation (GKD-style) teaching the model to finish within budget.

## 12. Track 2: does each compression give a hardware speedup?

Scripts are in `scripts/track2/`. Raw outputs are `evaluation/results/track2_bench.json` (per-kernel)
and `evaluation/results/track2_graph.json` (whole model). Hardware: one NVIDIA A40 (48 GB GDDR6,
about 696 GB/s peak); kernels from vLLM 0.30 (Marlin) plus our own Triton.

### 12.1 What the Track 1 submissions do at runtime

- **All three tiers decompress to a dense bf16 HF model,** so as submitted they run at exactly bf16
  speed (x1.00).
- The saving is in checkpoint size, i.e. disk, download and host memory, not GPU time.
- **The range coder is a load-time cost only.** It decodes about 20M codes/s per CPU core (measured:
  23.6M codes in 1.20 s).
  - The tensors are independent, so 4.2B codes take about 210 s on one core, or about 7 s across
    32 cores.
  - GPU entropy decoders (nvCOMP ANS; DFloat11's GPU Huffman decoder) would make this negligible.
- **Track 2 question:** could each tier's *format* run faster on CUDA if it stayed compressed in GPU
  memory? The answer below is measured for the linear layers.

### 12.2 Why compressed weights speed up decoding

- Autoregressive decoding at small batch is **memory-bandwidth bound**. Each generated token streams
  every weight from DRAM once.
- **Measured:** bf16 cuBLAS reaches about 510 GB/s, i.e. 8.4 GB in 16.5 ms per token for the
  249 linears.
- A **weight-only quantized GEMM** (W8A16 / W4A16) reads fewer bytes and dequantizes in registers,
  so time scales with bits/weight until compute or launch overhead takes over at larger batch.

### 12.3 Kernel format each tier would need (measured from the actual code histograms; `scripts/track2/code_support.py`)

- **Entropy-coded codes are variable-length**, so a GEMM kernel cannot index them directly.
- **For a kernel, each tensor needs a fixed-width container.** The question per tier is what width
  covers the codes:

| tier | on-disk H (b/w) | fixed-width container a kernel would use | fraction of codes that fit | VRAM-resident size |
| --- | ---: | --- | --- | ---: |
| 40% | 6.31 | INT8 everywhere (attention codes are 8-bit; MLP and embedding are 7-bit codes in an 8-bit byte) | 100% | ~50% of bf16 |
| 20% rev-3 | 3.15 | INT4 for MLP, lin-attn, q and the embedding; INT8 for k/v/a/b | 99.7-99.9% fit 4 bits; k/v only 86%, so 8 bits | ~25-26% of bf16 (+ outlier list) |
| 10% T1_R2 | 1.50 | trellis tensors fixed 1.5 b/w by construction (QTIP); the rest 2-4 bit LUT codes | trellis 100%; embedding 97% in 2 b, 99.6% in 3 b | ~11.5% of bf16 (estimate) |

Notes:
- **The 20% outliers** (0.1-0.3% of codes outside the 4-bit window) would go in a sparse side channel,
  as SpQR does (arXiv:2306.03078), or be clipped at the cost of a little error.
- **The entropy-coding gain is a disk-and-transfer gain.** In VRAM you pay the container width,
  unless a decoder is fused into the kernel, as DFloat11 and EntQuant do at some throughput cost.
- **The 10% trellis is a fixed-rate format by design.** QTIP's bitshift trellis was built so the
  decoder is a few shift/mask/LUT operations per weight inside the GEMM. That makes it the most
  "speedup-aligned" component we have.

### 12.4 Measured: whole model, linear layers only, one CUDA graph per format (`bench_graph.py`)

Setup:
- All 248 decoder linears + lm_head, each with its own random weights in the deployed format, so
  nothing is reused from L2.
- Everything captured in one CUDA graph per format (as vLLM does for decode), so launch overhead
  is excluded.
- Times are for one decode step (per-token).

| format (tier) | M=1 | speedup | M=8 | speedup | M=32 | speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bf16 cuBLAS (all tiers as submitted) | 16.46 ms | 1.00x | 16.33 ms | 1.00x | 16.71 ms | 1.00x |
| **40%**: Marlin W8A16 | 8.23 ms | **2.00x** | 8.08 ms | **2.02x** | 8.63 ms | **1.94x** |
| **20%**: Marlin W4A16 (+W8 k/v) + Hadamard in/out, adapter folded away | 5.68 ms | **2.90x** | 5.70 ms | 2.86x | 6.65 ms | 2.51x |
| **20%**: same + unmerged rank-8 LoRA | 6.95 ms | 2.37x | 10.66 ms | 1.53x | 9.40 ms | 1.78x |
| **10%**: 2-bit LUT GEMV (trellis tensors) + W4A16 rest + Hadamard | 6.46 ms | **2.55x** | - | | - | |
| **10%**: same + unmerged rank-16 LoRA | 7.91 ms | 2.08x | - | | - | |

### 12.5 Measured: per-kernel times (`bench_kernels.py`, separate launches, M=1)

| layer (N x K) | bf16 | W8A16 | W4A16 | LUT-2b (ours) | Hadamard-128 | LoRA r8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| mlp.gate 9216x2560 | 91.5 us | 45.5 | 25.4 | 59.5 | 12.9 | 24.5 |
| mlp.down 2560x9216 | 93.0 | 44.5 | 25.9 | 68.5 | 14.1 | 23.8 |
| lin-attn qkv 8192x2560 | 78.6 | 41.0 | 23.0 | 60.0 | 12.7 | 23.6 |
| lin-attn out 2560x4096 | 44.5 | 22.9 | 19.0 | 31.9 | 12.7 | 24.1 |
| full-attn k 1024x2560 | 12.7 | 19.4 | 19.0 | 18.0 | 12.7 | 22.7 |
| lm_head 248320x2560 | 2236 | 1072 | 548 | 1440 | 12.6 | 23.2 |

**Sum over the model with separate launches:**

| format | per token | speedup |
| --- | ---: | ---: |
| bf16 | 16.2 ms | |
| W8A16 | 8.3 ms | 1.94x |
| W4A16 | 5.1 ms | 3.18x |
| 20% with unfused Hadamard + LoRA | 15.1 ms | 1.08x |
| 10% proxy with unfused Hadamard + LoRA | 21.5 ms | 0.75x |

Separately launched Hadamard and LoRA kernels cost 12-25 us each, which is launch overhead. They
must be graph-captured or fused (12.4).

### 12.6 Reading the results (per tier)

- **40% tier: yes, about 2x.**
  - The codes are per-row symmetric integers with one fp16 scale per row. That is exactly the GPTQ
    "channelwise, symmetric" format existing W8A16 kernels consume, so no new kernel is needed.
  - Measured 2.0x on the linear stack at batch 1-32. Decode is bandwidth-bound, and int8 halves the
    bytes.
  - No rotation means no extra ops.
  - The entropy coder sits outside the runtime path (decode once at load).
  - The gain shrinks at large batch, where GEMMs become compute-bound: at M=128 separate kernels
    gave 1.12x.
- **20% tier: yes, about 2.4-2.9x, with two engineering conditions.**
  - The ECSQ codes fit a 4-bit container for 99.7%+ of weights.
  - The Hadamard rotation must be applied online. The block-128 FWHT on a 2560-9216-wide activation
    is negligible arithmetic, and QuIP#/QuaRot fuse it into the GEMM prologue/epilogue.
  - The LoRA adapter cannot be merged into fixed-width codes, so it runs as a side GEMM.
    - Rank 8 is small (0.035 b/w) but it is two extra skinny GEMMs per linear: 2.37x at batch 1,
      dropping to 1.5-1.8x at batch 8-32 unfused.
    - Fused LoRA kernels (e.g. Punica/S-LoRA BGMV) or a QAT step that bakes the correction into the
      codes would recover the 2.9x.
- **10% tier: yes in principle, about 2-2.6x measured with a non-optimal kernel.**
  - Our Triton 2-bit LUT GEMV is a stand-in. The real format is 1.5 b/w trellis, so it reads more
    bytes than the true format.
  - It is also not bandwidth-optimal. In the first, untuned version, the gate projection (5.9 MB at
    2 b) took 59.5 us, about 100 GB/s, vs Marlin W4A16's about 460 GB/s on the same layer.
  - That is why the 10% build measures *slower* than the 20% build here, even though it stores
    fewer bits.
  - A bandwidth-efficient trellis/LUT decoder (QTIP's kernels are designed for this) would be needed
    to turn the lower bit count into a speedup over the 20% tier. Not measured here.
- **What all tiers share:**
  - Weight-only formats speed up the *memory-bound* part, i.e. decode at small batch.
  - They do not speed up prefill or large-batch serving, where compute dominates.
  - These numbers cover the linear layers only. Attention, the DeltaNet recurrence, conv1d, norms
    and sampling are unchanged.

### 12.7 Caveats

- One GPU type (A40) and random weights; the timing does not depend on values.
- Linear layers only.
- The 10% kernel is a proxy.
- The 20% numbers ignore the outlier side channel.
- The LoRA was timed in fp16; storing it in int8 would not change the time much.
- None of this was integrated into an end-to-end vLLM server. Track 2 asks for an explanation;
  Track 2+ would need real kernels and an end-to-end measurement.

## 13. Bugs found along the way (worth mentioning: they changed results)

1. **Tied `lm_head` stored twice** (old model). Both keys appear in `state_dict()`, inflating ratios by
   about 9.7%. Fixed with `tie_weights()`.
2. **fp32 tensors downcast.** 48 `A_log` / `linear_attn.norm` tensors were loaded in bf16, so the
   norms were off by up to 2.4e-3. Fixed by passing them through from safetensors.
3. **INT3 grid never used level -4** (amax/3 scaling), leaving about 0.3 b/w of budget unspent.
4. **20% a/b gate clipping.** The step solver could not reach 8 bits under the ±127 clamp, so alpha
   collapsed to 1e-3 and the most sensitive tensors had relative error 0.94. Found by the 10% agent;
   fixed in rev-3, which gave +1.9 pts on MATH-500 and +5.0 on AIME vs rev-1.
5. **Stale LoRA resume.** Reusing a run name resumed an adapter trained on another base. A guard
   (student path check) was added.
6. **Evaluation pitfalls:**
   - 2K/16K token caps truncated reasoning.
   - Greedy decoding chaos.
   - Contiguous `--limit` slices skewed the difficulty mix, hence stratified sampling.
7. **First E8 attempt** clamped to a cube, not a ball, so its rate was not what it claimed. Fixed
   with an exact enumerated codebook verified against the E8 theta series.
8. **First STE attempt diverged (-178%).** The scale was recomputed from the drifting master weights.
   Fixed by freezing the grid and using a relative learning rate.

## 14. Dead ends (measured, with numbers): useful for "what failed"

| idea | measured result | why it fails |
| --- | --- | --- |
| lossless coding alone to 40% | ceiling 43.5% | Shannon: INT8 codes carry 6.95 b of entropy |
| cross-layer delta / dedup / permutation / sparsity | <= 0.02 b/w (delta: -0.5) | adjacent layers are statistically independent |
| group-128 scales at 6-8 bits | +0.8 b/w | each group re-fills the grid, flattening the histogram |
| RHT at 7-8 bits | raises entropy | Gaussianizes codes |
| rotation-seed search | 0.1-0.4% | RHT error is isotropic |
| RDO rounding | 0.009 b | uniform + entropy coding is already near-optimal in 1-D |
| pruning (50%, 2:4) | 10-30x INT4's damage at 2x the bits | |
| INT3 MLP without recovery | 0.39 | generation breaks |
| low-rank compression (user idea) | 10-60x worse at equal bits | full-rank weights |
| math-subspace rotation (user idea) | +19-23% error | GPTQ already exploits it; the 8-bit basis starves the residual |
| E8 / VQ alone at 2 b | ppl 20 | needs adaptive rounding + fine-tuning |
| Lloyd trellis codebooks | +1.3%, overfit | |
| rank-16 LoRA at 20% | over budget | rank 8 saturates by about 60 steps anyway |

## 15. Process / AI usage (Any-AI policy for code)

- **Main session:** one Claude Code session ran the whole pipeline on Slurm A40s.
  - Builds, vLLM evals, statistics, bookkeeping.
  - The QOS limit was 3 running / 6 submitted jobs; compute nodes are offline, so caches were
    prewarmed.
- **Two research-only agents** (40% and 20%) did literature plus measurements on real weights.
  - A further deep-research agent ran the 20% round, including the user's low-rank and math-subspace
    ideas, measured rather than argued.
- **One 10% build agent** forked the 20% recipe.
  - It added the trellis, LUTs and recovery.
  - It found the a/b clipping bug in the 20% recipe.
- **Every agent claim was re-checked by re-running the comparisons** (e.g. 10% 0.6312, p<0.001).
- **Workflow pattern that worked:**
  1. cheap proxy (KL / output-weighted error), then
  2. build, then
  3. 80x4 eval with a paired test, then
  4. fresh-sample confirmation.

## 16. Sources to cite

**Quantization, rounding and rotation:**
- GPTQ, arXiv:2210.17323.
- QuIP, arXiv:2307.13304.
- QuIP#, arXiv:2402.04396.
- QTIP, arXiv:2406.11235.
- Marcellin & Fischer, TCQ, IEEE T-Comm 1990.
- LLM.int8(), arXiv:2208.07339.
- QuaRot, arXiv:2404.00456.
- SpinQuant, arXiv:2405.16406.
- AWQ, arXiv:2306.00978.
- GPTVQ, arXiv:2402.15319.
- AQLM, arXiv:2401.06118.

**Rate-distortion and coding:**
- Gish & Pierce, "Asymptotically efficient quantizing", IEEE T-IT 1968.
- Chou, Lookabaugh & Gray, ECSQ, IEEE T-IT 1989.
- constriction (github.com/bamler-lab/constriction).
- Mao et al., arXiv:2403.01384.
- DFloat11, arXiv:2504.11651.
- EntQuant, arXiv:2601.22787.

**Recovery:**
- LoRA, arXiv:2106.09685.
- QLoRA, arXiv:2305.14314.
- GKD, arXiv:2306.13649.
- Reasoning-QAT, arXiv:2601.14888.
- Recover-LoRA, arXiv:2606.04238.
- EfficientQAT, arXiv:2407.11062.
- DoRA, arXiv:2402.09353.
- GRPO, arXiv:2402.03300.

**Low-rank and subspace:**
- LQER/QERA, arXiv:2410.06040.
- LQ-LoRA, arXiv:2311.12023.
- LoftQ, arXiv:2310.08659.
- ResQ, arXiv:2412.14363.

**Data and evaluation:**
- Liu et al., "Quantization Hurts Reasoning?", arXiv:2504.04823.
- MetaMathQA, arXiv:2309.12284.
- Low-bit reasoning failure, arXiv:2606.02011.

**Kernels (Track 2):**
- Marlin (Frantar et al., arXiv:2408.11743), as shipped in vLLM.
- SpQR, arXiv:2306.03078 (sparse outlier side channel).
- Punica, arXiv:2310.18547 (fused multi-LoRA kernels).
- nvCOMP (GPU ANS decode).
- flash-linear-attention (github.com/fla-org/flash-linear-attention).
- Triton.

## 17. Where things are

| what | path |
| --- | --- |
| frozen 40% submission | `24B4238/Week07/Compression_40/Submission01/` |
| 40% step-by-step | `docs/compression40_implementation.md` |
| 20% code | `ecsq_submission/` (rev-3 = commit 3bd36fe), `scripts/distill_lora.py`, `scripts/merge_distill_lora.py` |
| 10% code | `tenpct_submission/` (+ README), `scripts/tenpct/` |
| Track 2 scripts | `scripts/track2/` |
| full experiment log | `docs/experiments.md` |
| research notes | `docs/research_40_20_tiers.md` |
| eval results | `evaluation/results/vllm/*.json` |
| artifacts | `~/cs6013_work/nl/{w07_c40_sub01, e20_r3_r8rev3_hf, t10_T1_R2}` |
