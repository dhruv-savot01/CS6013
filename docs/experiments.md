# Experiment log

Running record of compression methods tried, and whether they worked. Source
material for the checkpoint reports (which must be written without AI
assistance — this file is notes/data only).

Base model: `Qwen/Qwen3-4B-Instruct-2507`.

**Reference size (measured 2026-08-18):** 4,022,468,096 distinct params ×2 bytes
= **8,044,936,192 B = 7.4924 GiB**, which matches the on-disk safetensors
(8,044,982,000 B) to within header overhead. Every compression ratio in this
file is against that number.

> Do **not** use the 8.22 GiB figure a naive walk of `state_dict()` produces.
> It counts the tied `lm_head.weight` twice (see the bug note below) and
> inflates every ratio by ~9.7%. Ratios recorded before 2026-08-18 used it and
> have been corrected here.

## Environment

`bash scripts/setup_env.sh` (login node only). Two cluster gotchas baked into it:

- torch must be the **cu128** build — GPU nodes run driver 570.86 (CUDA 12.8),
  and the default wheel targets CUDA 13.0, which needs driver ≥ 580.
- Compute nodes have no outbound network, so the HF model + dataset cache has
  to be warmed from the login node; jobs run with `HF_HUB_OFFLINE=1`.

## Evaluation setup

Proxy benchmark for the hidden math-domain test set: **MMLU-Pro, `math`
category** (1351 questions in the `test` split). Same MCQ + `\boxed{X}` format
and the same harness the course eval uses, so numbers transfer directly.

```bash
sbatch scripts/run_int8_vs_bf16.sbatch [LIMIT] [BATCH_SIZE]   # default 200 8
```

Cluster note: every `sbatch` needs an explicit `--qos` matching the partition
(the default `normal` QOS permits zero jobs).

Cost: a full 1351-question arm takes **6–7.5h** on one A40 at batch 8, so a
two-arm A/B needs a ~16h wall clock. For iterating on methods, use
`--limit 200` (≈1h/arm) and only spend a full run on a method that already
looks good.

---

## Methods

### 1. INT8 RTN, per-output-channel, weight-only — `int8_rtn_submission/`

**Method.** Round-to-nearest symmetric int8 on every `nn.Linear` weight, one
fp32 scale per output row: `scale[i] = max_j|W[i,j]| / 127`. No calibration
data, no reconstruction objective. Embeddings, norms, and biases stay bf16.

Standard RTN baseline as described in Dettmers et al., *LLM.int8()*
(arXiv:2208.07339) §2, and used as the comparison baseline in Frantar et al.,
*GPTQ* (arXiv:2210.17323) §4.

**Coverage.** 253 Linear weights = 4.02B params (91.2%) quantized. The
remaining 8.8% is almost entirely `embed_tokens` (389M params, tied to
`lm_head`), left in bf16.

**Checkpoint size.** 7.4924 GiB → 4.4756 GiB (**1.67×**). *(Previously
recorded as 1.84× against the inflated 8.22 GiB reference.)* Harness accounting:
`params=4,412,682,112` over 652 tensors, 4,805,607,936 bytes (4.4756 GiB);
on-disk `compressed.pt` 4,805,829,533 bytes. Quantizing the tied embedding as
well would approach 1.97×; untried so far.

**Accuracy.** Job 283646, full `math` split (1351 q), batch 8, 1×A40.

| Model | MMLU-Pro math acc | correct | parse rate |
| --- | ---: | ---: | ---: |
| BF16 baseline | 0.8756 | 1183/1351 | 0.9630 |
| INT8 RTN | 0.8756 | 1183/1351 | 0.9578 |

Δacc = **+0.0000**. Per-example agreement: 1150 both correct, 33 lost by INT8,
33 gained by INT8, 135 both wrong. The equal totals are a coincidence — the two
models disagree on 66/1351 (4.9%) questions and the flips happen to cancel.
Parse rate drops slightly (0.9630 → 0.9578, i.e. 7 more unparseable
generations), so the quantization noise shows up mostly as occasional
degeneration of the output format rather than as wrong answers.

Wall-clock: BF16 arm ~6h, INT8 arm 7h19m (19.5 s/example). Both arms are dense
bf16 at inference time, so the runtime difference is scheduling noise on a
shared node, not a property of the method.

**Verdict.** Free 1.84× at zero measured accuracy cost — this is the floor, not
a result. 66 flipped answers on 1351 questions means the ±0.00 is well inside
noise (binomial s.e. on 1351 at p≈0.88 is ~0.009), so INT8 RTN should be read
as "indistinguishable from BF16", and any future method must beat 1.84× to be
interesting at all. Use this as the reference row for everything below.

---

### Bug found 2026-08-18: tied `lm_head` stored twice

Qwen3-4B sets `tie_word_embeddings=True`. `lm_head.weight` and
`model.embed_tokens.weight` are **the same tensor object**
(`_tied_weights_keys = {'lm_head.weight': 'model.embed_tokens.weight'}`), yet
*both keys appear in `state_dict()`*. Any submission that walks the state_dict
and treats `nn.Linear` weights as quantizable therefore:

1. **Duplicates 389M params in the payload** — `lm_head.weight` is quantized
   *and* `embed_tokens.weight` is passed through in bf16, two copies of one
   tensor.
2. **Makes restore order-dependent** — `load_state_dict` writes both keys into
   the same storage, so whichever is applied last silently wins.

This confirms the INT8 baseline's odd accounting: it reported
`params=4,412,682,112` for a model with only ~4.022B distinct params, and the
389M excess is exactly the duplicated embedding.

**Consequences for method 1 (INT8 RTN):**

- As shipped its compression is **1.67×** against the true 7.4924 GiB
  reference (not the 1.84× first recorded, which used the inflated denominator).
  Dropping the redundant int8 copy of `lm_head` would save ~371 MiB
  (4.4756 → ~4.11 GiB), giving **1.82×**.
- State_dict order puts `model.embed_tokens.weight` before `lm_head.weight`, so
  the int8-dequantized values landed last and **the embedding was actually
  quantized** in the evaluated model, contrary to that method's log message.
  The 0.8756 result therefore already includes an int8 embedding — useful
  evidence that quantizing the embedding is free at 8 bits.

`int8_rtn_submission/code.py` is left unmodified (frozen per the submission
rules); the fix is in both INT4 submissions, which skip tied aliases at
compress time and call `tie_weights()` after `load_state_dict`.

### 2. Randomized Hadamard incoherence processing — `rht_int4_submission/`

**Method.** QuIP#-style two-sided randomized Hadamard transform before
quantization: `W' = H_out (D_u W D_v) H_in`, with `D` random ±1 diagonals and
`H` normalized Sylvester Hadamard matrices applied by the fast Walsh–Hadamard
butterfly. Quantize `W'` group-wise to INT4 (g=128, symmetric, packed two
nibbles per byte), then undo the rotation at restore.

Storage cost of the rotation is **4 bytes** — the PRNG seed. `H` is never
materialized and `D` is regenerated from the seed. Since Track 1 restores to
dense bf16, the rotation is applied and undone entirely at compression time
and never touches inference, unlike the QuIP/QuaRot inference path.

Qwen3-4B's dimensions (2560, 4096, 9728, 1024) are not powers of two, so the
rotation is block-diagonal with 128-wide blocks; 128 divides all of them.

Source: Tseng et al., *QuIP#* (arXiv:2402.04396) §3; Chee et al., *QuIP*
(arXiv:2307.13304) §3.

**Verification.** FWHT is orthogonal and involutory to 6e-7; the two-sided
rotate/un-rotate roundtrip is exact to 8e-7; nibble packing gives a true 4
bits/weight and is idempotent.

**Result on synthetic weights — works.** With 40× outlier channels planted
into a Gaussian matrix, max/RMS per 128-group drops 9.55 → 1.88 and INT4
relative reconstruction error drops 0.184 → 0.069 (**2.7×** better).

**Result on real Qwen3-4B weights — essentially no effect.**

| tensor | max/RMS before → after | relerr no-rot | relerr rot | gain |
| --- | --- | ---: | ---: | ---: |
| `layers.10.self_attn.q_proj` | 2.91 → 2.83 | 0.12130 | 0.11725 | 1.03× |
| `layers.10.mlp.down_proj` | 2.99 → 2.83 | 0.12360 | 0.11720 | 1.05× |
| `layers.10.mlp.gate_proj` | 2.86 → 2.83 | 0.11871 | 0.11723 | 1.01× |
| `layers.35.self_attn.o_proj` | 2.87 → 2.83 | 0.11912 | 0.11720 | 1.02× |

**Why.** Qwen3-4B's weight matrices are *already* near-incoherent — max/RMS is
~2.9 before rotation, and 2.83 is roughly the `sqrt(2 log 128) ≈ 3.1` floor a
random rotation can deliver. There is nothing for the rotation to fix. This is
consistent with the literature rather than contrary to it: LLM outliers live in
**activations**, not weights (Dettmers et al., *LLM.int8()*). QuIP's rotation
earns its keep by making the Hessian `E[xxᵀ]` incoherent, which only matters
once rounding is Hessian-aware. Group size 128 also already absorbs local
outliers, whereas QuIP# operates at 2 bits with far coarser scale sharing.

**Verdict.** Rotation alone is not the win for this model at 4 bits. Kept as an
ablation arm and as the prerequisite for method 3, where it should actually
matter.

### 3. RHT + GPTQ/LDLQ adaptive rounding — `rht_gptq_int4_submission/`

**Method.** Hessian-aware rounding minimizing `tr((Ŵ-W) H (Ŵ-W)ᵀ)` with
`H = E[xxᵀ]` from calibration activations. Quantizes column by column and
pushes each rounding error forward into the not-yet-quantized columns via the
Cholesky factor of `H⁻¹`, so later columns compensate for earlier ones.
Processed block by block, writing quantized weights back so each block sees the
activations the compressed model will actually produce.

The rotation moves the Hessian with it: `W' = U W R` implies the rotated layer
sees `x' = Rᵀx`, so `H' = Rᵀ H R` — the same butterfly on both axes of `H`. The
output rotation `U` does not enter, since the objective is separable across
output rows given `H`.

Source: Frantar et al., *GPTQ* (arXiv:2210.17323); Chee et al., *QuIP*
(arXiv:2307.13304) §2 for LDLQ optimality.

**Calibration.** GSM8K **train** (7473 examples, cached), 128 × 2048 tokens.
Math-domain to match the target benchmark, and disjoint from MMLU-Pro so there
is no test-set contamination.

**Result.** Best arm of the ablation below: 0.8900 at limit 200, statistically
indistinguishable from bf16 (paired p=0.18) at 3.03x compression.

### Ablation: 2×2 over rotation × rounding

`sbatch scripts/run_int4_ablation.sbatch [LIMIT] [BATCH_SIZE]` (default 200 / 8)

|  | no rotation | + RHT |
| --- | --- | --- |
| **RTN** | `int4_rtn_norot` | `int4_rtn_rht` |
| **GPTQ** | `int4_gptq_norot` | `int4_gptq_rht` |

Reading the square: the RTN row isolates rotation, the GPTQ column isolates
adaptive rounding, the diagonal says whether they compose or overlap. Given the
weight-incoherence result above, the prediction is that the RTN row shows ~no
difference and the rotation only pays inside the GPTQ column, via the Hessian.
Arms are ordered so the control and full-stage-B arms finish first, and the job
is resumable (skips any arm whose result JSON already exists).

**Result.** Job 285774, `math` limit=200, batch 8, 1xA40, ~6.7h wall clock.

| Arm | MMLU-Pro math acc | parse | size |
| --- | ---: | ---: | ---: |
| bf16 | 0.8650 (173/200) | 0.9600 | 7.4924 GiB |
| int4_rtn_norot | 0.8200 (164/200) | 0.9200 | 2.4696 GiB (3.03x) |
| int4_rtn_rht | 0.8450 (169/200) | 0.9600 | 2.4696 GiB (3.03x) |
| int4_gptq_norot | 0.8500 (170/200) | 0.9400 | 2.4696 GiB (3.03x) |
| int4_gptq_rht | **0.8900 (178/200)** | 0.9550 | 2.4696 GiB (3.03x) |

All four arms are **byte-identical in size** (2,651,732,992 B): the rotation
costs 4 bytes (a PRNG seed) and GPTQ changes weight *values*, not the storage
format. So the square is a pure accuracy comparison at fixed compression.

**Paired analysis.** The arms agree on most questions, so accuracy totals waste
information; exact McNemar on the 200 shared examples:

| comparison | lost | gained | net | McNemar p |
| --- | ---: | ---: | ---: | ---: |
| bf16 -> int4_rtn_norot | 13 | 4 | -9 | 0.049 |
| bf16 -> int4_rtn_rht | 12 | 8 | -4 | 0.503 |
| bf16 -> int4_gptq_norot | 7 | 4 | -3 | 0.549 |
| bf16 -> int4_gptq_rht | 2 | 7 | +5 | 0.180 |
| rotation within RTN row | 10 | 15 | +5 | 0.424 |
| rotation within GPTQ column | 2 | 10 | +8 | 0.039 |
| int4_rtn_norot -> int4_gptq_rht | 1 | 15 | +14 | 0.001 |

**Verdict.** The prediction holds: rotation alone does nothing (p=0.42) and pays
only once rounding is Hessian-aware (p=0.039). That is consistent with the
offline weight-incoherence measurement -- Qwen3-4B's weight matrices are already
near-incoherent, so the rotation cannot be helping by fixing *weight* outliers;
it must be acting through the Hessian E[xx^T], where activation outliers live.
Naive INT4 RTN is the only arm distinguishable from bf16 (p=0.049); the full
stack is not (p=0.18).

**Caveats.** (1) Nine tests at n=200 -- Bonferroni wants p<0.0056, so only the
full-stack comparison survives correction. The mechanism result is *consistent
with* the hypothesis, not established by it. (2) int4_gptq_rht scored +0.025
*above* bf16, which cannot be a real effect and calibrates the noise band at
roughly +/-2.5 points at this sample size. A full 1351-question run of the
winning arm is needed for a number worth reporting (bf16 full-split is already
known: 0.8756, job 283646).

---

## MATH-500 as a harder held-out check

The 2x2 ablation above used MMLU-Pro math (limit=200), which is mostly
short single/few-step problems. To check whether `int4_gptq_rht`'s
apparent parity with bf16 survives on problems requiring longer chains of
reasoning, ran both bf16 and `int4_gptq_rht` on the full **MATH-500**
free-form benchmark (job 294381, 1xA40, ~3.4h total: 1h47m bf16 + 1h48m
int4). Grading uses `evaluation/evaluate_math500.py`'s 4-stage answer
equivalence (string match -> numeric -> tuple/set -> sympy symbolic).

**Result.**

| model | acc | correct | parse |
| --- | ---: | ---: | ---: |
| bf16 | 0.8260 | 413/500 | 0.888 |
| int4_gptq_rht | 0.7980 | 399/500 | 0.862 |
| delta | -0.0280 | | |

Per-level breakdown:

| level | n | bf16 | int4_gptq_rht | delta |
| --- | ---: | ---: | ---: | ---: |
| 1 | 43 | 0.9535 | 0.9302 | -0.023 |
| 2 | 90 | 0.9889 | 0.9889 | 0.000 |
| 3 | 105 | 0.9048 | 0.8952 | -0.010 |
| 4 | 128 | 0.8203 | 0.7734 | -0.047 |
| 5 | 134 | 0.6194 | 0.5746 | -0.045 |

Paired McNemar on the 500 shared examples: bf16->int4_gptq_rht lost 27,
gained 13 (net -14), exact two-sided p = 0.038. Per-arm binomial SE at
n=500 is ~0.017-0.018, so unlike the MMLU-Pro-math run (where
int4_gptq_rht's +0.025 over bf16 was inside the noise band), this -0.028
gap is a real, statistically distinguishable degradation.

**Interpretation.** Degradation is concentrated at levels 4-5 (43/128 and
57/134 points lost relative to their level sizes are the two biggest
deltas; level 2 shows zero loss). MMLU-Pro-math is dominated by short
single-step problems where INT4+GPTQ+RHT rounding error doesn't have room
to compound; MATH-500's harder problems need long multi-step derivations
where per-step error accumulates over more generated tokens. This is the
mechanism I'd predicted going in: aggregate parity on an easy benchmark
can mask real degradation that only shows up under longer reasoning
chains, and MMLU-Pro-math alone would have given a false sense that this
compressed checkpoint is lossless.

Raw results: `evaluation/results/math500/{bf16,int4_gptq_rht}.json`.
Logged records: `evaluation/results/runs.jsonl` (tags `math500_bf16`,
`math500_int4_gptq_rht`).

---

## Ideas not yet tried

- **Quantize the tied `embed_tokens`/`lm_head`.** This got more urgent at 4
  bits. The 389M-param embedding stays bf16 = 0.73 GiB, while the 4.02B
  quantized params take 1.93 GiB at 4.125 bits — so the embedding is now **27%
  of the compressed checkpoint** (it was 16% at INT8). Quantizing it too takes
  the ratio from ~3.1× to ~3.9× for a few lines of code. Risk: it is tied to
  `lm_head`, so its error hits the output logits directly.
- Group-wise scales (g=128) instead of per-row — the usual next step down in
  bit-width before accuracy falls off.
- INT4 RTN, then GPTQ/AWQ at INT4 (`gptq_submission/` already has the int8 GPTQ
  flow to build on).
- Track 2 angle: which of these map onto a plausible CUDA-speedup story
  (per-channel int8 dequant fuses into the GEMM epilogue; group-wise less so).
