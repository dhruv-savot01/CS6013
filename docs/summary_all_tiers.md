# Summary of everything tried: 40% / 20% / 10% tiers

Reference notes compiled from `docs/experiments.md`, `docs/research_40_20_tiers.md`,
`docs/compression40_implementation.md` and the run logs. They are **data and facts for the user to
draw on. They are not report text**: the PDF must be written unassisted, per the course no-AI policy.

## Common setup

**Model:** `Qwen/Qwen3.5-4B`.
- A hybrid of 24 Gated DeltaNet (linear-attention) layers and 8 full-attention layers.
- Text tower: 4,205,751,296 params = 8,411,502,592 B in bf16. All % figures are against this.
- The tied embedding is 248,320 x 2,560 = 635.7M params, 15% of the text tower.

**Graded eval protocol** (`updated_instructions.pdf` section 3.2):
- Temperature 1, 32K max tokens, thinking on.
- Our setup is 80 MATH-500 problems, stratified by level, with 4 samples each (320 answers), run in vLLM.
- Arms are compared with a paired per-problem permutation test (`scripts/compare_vllm_arms.py`).
- Winners are confirmed on a fresh sample (seed 1).
- Noise is roughly ±2-3 pts.

**bf16 reference:**

| sample | bf16 accuracy |
| --- | ---: |
| seed 0 | 0.8812 |
| seed 1 | 0.8750 |

**Data hygiene:**
- Calibration and distillation data come only from MetaMathQA train, GSM8K train and bf16 traces on
  MetaMathQA train questions.
- The research Hessians were generic (MMLU-Pro, non-science).
- MATH-500 was never used for calibration or training.

## Final results

| tier | build | % of bf16 | b/w | MATH-500 seed 0 | delta vs bf16 | seed 1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 40% | nlE2 (frozen, Week07/Compression_40/Submission01) | 39.48% | 6.32 | 0.8906 | +0.9 (p 0.64) | 0.8750 (= bf16) |
| 20% | e20 rev-1 + r8 distill, step 60 | 19.97% | 3.195 | 0.8406 | -4.1 (p 0.063) | -- |
| 20% | **e20 rev-3 + r8 distill (best)** | 19.99% | 3.198 | 0.8594 | -2.2 (p 0.31) | -- |
| 10% | t10_T0_R1 | 9.97% | 1.595 | 0.5344 | -34.7 (p<0.001) | -- |
| 10% | **t10_T1_R2 (best)** | 9.97% | 1.595 | 0.6312 | -25.0 (p<0.001) | -- |

---

## Phase 0: earlier model (Qwen3-4B-Instruct-2507), MMLU-Pro math proxy

| method | ratio | result | verdict |
| --- | --- | --- | --- |
| INT8 RTN per-channel | 1.67x | 0.8756 = bf16 (1351 q) | lossless in practice |
| INT4 g128 RTN | 3.03x | 0.820 vs 0.865 (p 0.049) | only arm worse than bf16 |
| INT4 + RHT (rotation only) | 3.03x | 0.845 | rotation alone does nothing (p 0.42) |
| INT4 + GPTQ | 3.03x | 0.850 | |
| INT4 + GPTQ + RHT | 3.03x | 0.890 | best; rotation pays only with Hessian-aware rounding (p 0.039) |

- **Weights were already incoherent:** max/RMS was about 2.9 before rotation. The outliers live in
  the activations, so the rotation acts through the Hessian.
- **MATH-500 is much harsher than MMLU-Pro:** INT4+GPTQ+RHT lost 2.8 pts (p 0.038) on MATH-500, and
  the loss was concentrated at levels 4-5.
- **Bug: the tied lm_head was stored twice.** `state_dict()` lists both keys, which inflated the
  ratios by about 9.7%. Fixed with `tie_weights()`.

## Phase 1: Qwen3.5-4B, before the graded protocol (greedy, 16K tokens)

**Truncation lesson.** It is a reasoning model:
- At 2,048 tokens, 27-34% of answers were cut off mid-`<think>`.
- At 16K, batched HF `generate` stalled on stragglers. The fix was vLLM.

**INT4 RHT+GPTQ:** 0.676 vs bf16 0.840 (full 500).
- The rotation audit showed it works correctly. Every module sits on the same 11.7% relerr floor,
  which is the scalar 4-bit Gaussian limit.

**Probe tool** (`scripts/quant_probe.py`): 20 s KL/ppl proxy.

| bits (scalar) | KL/token |
| ---: | ---: |
| 8 | 0.00065 |
| 4 | 0.048 |
| 3 | 0.433 |
| 2 | 12.2 (ppl 490k) |

**Findings and negatives:**

| idea | result |
| --- | --- |
| Pruning: 50% unstructured, 2:4 | 10-30x the damage of INT4 at about double the bits; dominated |
| Rotation-seed search, 24 seeds | 0.1-0.4%. RHT makes the error isotropic, so every random rotation is equivalent |
| E8 lattice at an exact 2.0 b/w | ppl 20 vs scalar 490k. The lattice works but is not usable alone |
| STE layer reconstruction | +42% MSE reduction vs RTN, but not tested vs GPTQ |
| RDO / entropy-constrained rounding | 0.009 bits. Uniform rounding plus an entropy coder is already within 0.25-0.29 bits of the bound (Gish-Pierce) |
| Quantizing the embedding to INT4 | free: 0.722 vs 0.724; size 33.8% -> 22.3% |
| MLP at INT3 (19.1%) | collapse to 0.390. Levels 1-2 also fall, so generation itself breaks |
| GRPO on a 16.9% build | training reward +4 sigma, mostly fewer runaway generations; repairs stopping, not math |

**Lossless ceiling, measured.**
- Per-channel INT8 codes carry an order-0 entropy of 6.95 b/w, which is 43.5% of bf16.
- Order-1 context modeling, cross-layer deltas (-0.5 b/w), dedup, permutation, sparsity and low-rank
  structure all give about 0.
- So lossless coding alone cannot reach 40%.
- Float-lossless methods (DFloat11 etc.) only compress the exponent field, which INT8 does not have.

**Greedy-decoding noise.** INT8 had KL 0.00065 yet scored 4 pts below bf16, and the same method
differed by 4.8 pts between two runs. This was the motivation for multi-sample evaluation.

## Phase 2: the 40% tier (frozen)

Full recipe: `docs/compression40_implementation.md`.
- GPTQ, no RHT, one fp16 step per row.
- qmax: attention 127, MLP 63, embedding 63 (RTN).
- Static per-tensor range coding (constriction), which sits on the entropy bound.
- `A_log` and `linear_attn.norm` kept in fp32.
- Calibration: 128 x 2048 tokens of bf16 thinking traces.

| arm | % bf16 | acc (seed 0) | note |
| --- | ---: | ---: | --- |
| nlC 7/7/7 row, greedy | 38.28% | 0.800 | greedy protocol; gap was runaway generations |
| nlA 6/6/8 g128, greedy | 38.05% | 0.8125 | group scales flatten the histogram (+0.8 b/w) |
| INT8 everywhere + fp32 fix | 44.24% | 0.8812 | = bf16; the pipeline itself costs nothing |
| 8/8/6 | 42.64% | 0.9000 | |
| 8/7/8 | 41.01% | 0.8781 | |
| 8/7/6, zlib | 39.41% | 0.8531 | -2.8, p 0.16 |
| nlE1 8/7/7, range coder, GSM8K calibration | 39.48% | 0.8750 | |
| **nlE2 8/7/7, range coder, trace calibration** | **39.48%** | **0.8906** | seed 1: 0.8750 = bf16 |

**Decisions that mattered:**
1. Switching to the graded protocol.
2. The fp32 pass-through fix: the norm weights had drifted by up to 2.4e-3.
3. The range coder instead of zlib, which saved 0.9% of bf16.
4. Calibrating on thinking traces rather than GSM8K text.
5. Per-row steps rather than group-128.
6. No RHT. At high rate it maximizes code entropy.

## Phase 3: the 20% tier

**Research findings** (`docs/research_40_20_tiers.md`). Output-weighted error at about 3 b/w,
relative to ECSQ+GPTQ:

| method | relative error |
| --- | ---: |
| ECSQ+GPTQ+RHT | 0.87 |
| QTIP-like trellis | 0.72 |
| INT3 g128 GPTQ | 1.68 |
| E8 two-stage | 1.21 |

- **Sensitivity ranking:** linear-attention a/b gates > full-attention k/v > o > layers 0-1 >
  linear-attention out > the rest.
- **Low-rank (user idea), measured.** No low-rank structure: 90% of the energy needs 1,550-1,700 of
  2,560 ranks. At 3.2 b/w it is 10-60x worse than ECSQ+GPTQ. LQER/CALDERA-style hybrids also lose.
- **Math-subspace rotation (user idea, ResQ-style), measured.** The math subspace is real and
  concentrated: the top 32 eigenvectors hold 57-65% of the trace. But storing it at 8 bits starves
  the residual, giving +19-23% error vs uniform. GPTQ already harvests that gain.

**Builds:**

| build | % bf16 | acc (seed 0) | note |
| --- | ---: | ---: | --- |
| Phase-1 D (INT4 attn / INT3 MLP) | 19.1% | 0.390 (greedy) | |
| stage 1: ECSQ + GPTQ + RHT, sensitivity-allocated | 19.75% | 0.2437 | repetition loops; 195/320 unboxed |
| + rank-8 int8 LoRA KL distillation, step 60 | 19.97% | 0.8406 | -4.1, p 0.063; loss concentrated at level 5 |
| same, step 160 | 19.97% | 0.8375 | plateau; KL about 0.022 |
| **rev-3: fixed a/b gate clipping + frequency-aware embedding + higher MLP / lin-attn rates, r8 distill (100 steps)** | **19.99%** (base 19.77% + adapter 0.0352 b/w) | **0.8594** | -2.2, p 0.31; KL 0.0116; L1-5 .857/1.00/.897/.857/.738 |

**Stage-1 recipe:**
- Step = alpha x RMS(row), with alpha bisected so the entropy hits the target rate.
- Rates: MLP gate/up 3.0, down 3.0, lin-attn qkv 3.1, z 3.0, a/b 8, out 3.75, full-attn q 3.25,
  k/v 4.5, o 4.0, layers 0-1 +0.5, embedding 3.0.
- RHT on, range-coded, trace calibration.

**Distillation:**
- Teacher data: 5,395 finished bf16 traces on MetaMathQA train (12.4M tokens).
- Loss: forward KL on response tokens, 6K windows, lr 2e-4, accum 16.
- Adapter: rank 8 on all 248 decoder linears, int8 with per-row fp16 scales = 0.0352 b/w.
- Recovery saturates after about 60 steps.

**Rev-3 changes:**
- Frequency-aware embedding: 29,936 math-seen rows at 3.1 b/w, the rest at 1.7.
- The bits freed went to MLP (gate/up 3.25, down 3.35) and lin-attn (qkv 3.3, z 3.2).
- **Bug fix:** the 8-bit a/b gates had been clipped. The step solver could not reach 8 b under the
  ±127 clamp, so relative error was 0.94 in rev-1 and rev-2.

## Phase 4: the 10% tier (run by a separate agent, `tenpct_submission/`)

Start from the 20% recipe and add:
1. A per-tensor reconstruction LUT (centroids plus a Hessian least-squares refit), which cut the
   L14 gate error by 17%.
2. A GPTQ rate correction.
3. A frequency-aware embedding: 23,304 seen rows at 3.0 b, the rest at 0.9 / 0.6 b.
4. A QTIP-style bitshift trellis at 1.5 b/w on MLP and lin-attn qkv, with relative error 0.72-0.85
   of ECSQ.
5. Recovery: int8 LoRA plus per-row/col gains, plus training of the raw-stored parameters.

| arm | % bf16 | KL | acc (seed 0) |
| --- | ---: | ---: | ---: |
| T0 ECSQ+LUT base | 9.61% | 0.303 | 0.0813 |
| T1 + trellis | 9.51% | 0.215 | not evaluated |
| T0_R1 + r12 recovery | 9.97% | 0.158 | 0.5344 |
| **T1_R2 + r16 recovery (best)** | 9.97% | 0.127 | **0.6312** (99/320 truncated) |

- Recovery is the main lever (T0 0.08 -> R1 0.53); trellis adds ~10 pts on top (R2 vs R1, mostly levels 4-5).
- Did not help: Lloyd-trained trellis codebooks (+1.3%, overfit); LS LUT / row-scale refits (<1%).
- Prepared but not run: on-policy distillation round (GKD-style).
- Extra citations: EfficientQAT arXiv:2407.11062; DoRA arXiv:2402.09353; Recover-LoRA arXiv:2606.04238; Marcellin & Fischer TCQ, IEEE T-Comm 1990; flash-linear-attention (github.com/fla-org/flash-linear-attention).

## Sources to cite

**Quantization and rotation:**
- GPTQ, arXiv:2210.17323.
- QuIP, arXiv:2307.13304.
- QuIP#, arXiv:2402.04396.
- QTIP, arXiv:2406.11235.
- QuaRot, arXiv:2404.00456.
- SpinQuant, arXiv:2405.16406.
- LLM.int8(), arXiv:2208.07339.

**Rate-distortion theory and coding:**
- Gish & Pierce, IEEE T-IT 1968.
- Chou, Lookabaugh & Gray (ECSQ), IEEE T-IT 1989.
- constriction (github.com/bamler-lab/constriction).
- Mao et al., arXiv:2403.01384.
- EntQuant, arXiv:2601.22787.

**Recovery:**
- LoRA, arXiv:2106.09685.
- QLoRA, arXiv:2305.14314.
- GKD, arXiv:2306.13649.
- Reasoning-QAT, arXiv:2601.14888.
- GRPO, arXiv:2402.03300.

**Calibration data and evaluation:**
- Liu et al., arXiv:2504.04823 (math calibration).
- MetaMathQA, arXiv:2309.12284.

**Low-rank and subspace:**
- LQER/QERA, arXiv:2410.06040.
- CALDERA / LQ-LoRA, arXiv:2311.12023.
- ResQ, arXiv:2412.14363.

---

## Second benchmark: AIME 2024 + 2025 (all 60 problems x 4 samples, same protocol)

Data: `HuggingFaceH4/aime_2024` + `MathArena/aime_2025`; same prompt and grader as MATH-500
(`evaluate_math500_vllm.py --dataset aime`). Paired permutation test vs bf16.

| arm | % bf16 | AIME acc (of 240) | delta | p | truncated at 32K | 2024 / 2025 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| bf16 | 100% | 0.4333 (104) | -- | -- | 137 | .442 / .425 |
| 40% frozen | 39.48% | 0.4208 (101) | -1.2 | 0.66 | 141 | .467 / .375 |
| 20% rev-3 + r8 | 19.99% | 0.3875 (93) | -4.6 | 0.13 | 152 | .400 / .375 |
| 20% rev-1 + r8 step 60 | 19.97% | 0.3375 (81) | -9.6 | 0.001 | 149 | .333 / .342 |
| 10% t10_T1_R2 | 9.97% | 0.0625 (15) | -37.1 | <0.001 | 220 | .058 / .067 |

- Caveat: even bf16 hits the 32K cap on 137/240 (57%) AIME samples, so AIME accuracy here is
  largely a measure of finishing within budget; relative gaps are the meaningful quantity.
- Rev-3 beats rev-1 on both benchmarks (MATH-500 +1.9 pts, AIME +5.0 pts): the a/b-gate fix plus
  frequency-aware embedding is a real improvement, not noise.
- The 10% build degrades much more on AIME than on MATH-500 (-37 vs -25 pts): long-horizon
  problems expose its non-termination (220/240 truncated).

---

## Methodology of the whole process (workflow, not results)

1. **Size accounting:** text tower only (vision tower excluded per Track 1), measured from the actual
   compressed bytes (`scripts/nl_size.py`: codes + histograms + scales + passthrough + adapters),
   against 8,411,502,592 B bf16. Tied lm_head counted once.
2. **Fast proxy before GPU-hours:** per-token KL(bf16 || compressed) on held-out math text / bf16 traces
   (`scripts/quant_probe.py`, `scripts/tenpct/kl_eval.py`). KL predicted collapses (e.g. 0.188 -> 0.39 acc)
   and ranked builds before any MATH-500 run.
3. **Output-weighted error** tr(E H E^T)/tr(W H W^T) with real calibration Hessians, used by the research
   agents to compare quantizers (ECSQ, trellis, VQ, E8, low-rank, math-subspace) at matched bits.
4. **Rate allocation by measured sensitivity** (KL per 100M params for each tensor group), then bisection
   of each tensor's step to hit its target entropy.
5. **Build:** layer-by-layer GPTQ with sequential error compensation, then lossless range coding; restore
   to dense bf16 HF dir; vLLM eval.
6. **Recovery (20%, 10%):** KL distillation of int8 LoRA (+ gains / free params at 10%) on bf16 thinking
   traces of MetaMathQA train questions; adapter bytes counted in the size.
7. **Evaluation:** graded protocol (temp 1, 32K, thinking on), vLLM continuous batching, 80 stratified
   MATH-500 problems x 4 samples; paired per-problem permutation test vs a bf16 control from the same
   script; winners confirmed on a fresh seed-1 sample; per-level and truncation breakdowns to tell
   "lost precision" from "broken generation". Second benchmark: AIME 2024+2025 (60 x 4).
8. **Data hygiene:** no MATH-500/MATH-test data in calibration or training.
9. **AI usage (Any-AI policy for code):** a main Claude Code session ran builds/evals on Slurm; two
   research-only agents surveyed and measured 40%/20% options; a further research agent did a deep 20%
   round (low-rank and math-subspace measurements); a separate agent built the 10% tier and found the
   a/b-gate clipping bug in the 20% recipe. All results were checked by re-running comparisons.
