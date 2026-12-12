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
sbatch scripts/experiments/run_int8_vs_bf16.sbatch [LIMIT] [BATCH_SIZE]   # default 200 8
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

`sbatch scripts/experiments/run_int4_ablation.sbatch [LIMIT] [BATCH_SIZE]` (default 200 / 8)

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

## Model switch: Qwen3-4B-Instruct-2507 -> Qwen/Qwen3.5-4B

Everything above this section targets the old model. The project's target
model changed to `Qwen/Qwen3.5-4B`. This is a materially different
architecture, not a version bump: it is natively a vision-language model
(`Qwen3_5ForConditionalGeneration`, config `model_type: qwen3_5`) with a
**hybrid linear-attention / full-attention decoder** -- of 32 layers, 28 use
gated linear attention (short causal conv + gated delta net, `linear_attn.*`
Linear submodules) and only 4 use standard full attention
(`layer_types` in the HF config). `AutoModelForCausalLM.from_pretrained`
resolves the text-only `Qwen3_5ForCausalLM` class, which happens to expose
`model.model.{layers,embed_tokens,rotary_emb}` in the same shape the existing
RHT/GPTQ code already assumed, and every `nn.Linear` submodule (including the
linear-attention block's `in_proj_qkv`/`in_proj_z`/`in_proj_b`/`in_proj_a`/
`out_proj`) has shapes compatible with the existing block-Hadamard rotation
and GPTQ code -- confirmed on a meta-device skeleton before spending any GPU
time, and no submission code needed to change. Text-only params: 4,205,751,296
(8,411,502,592 B bf16) -- this is the new `BF16_BYTES` reference in
`scripts/record_run.py`, and it excludes the vision tower (checkpoint on disk
is 9,319,828,096 B) since that's never loaded via `AutoModelForCausalLM`.
`int8_rtn_submission/code.py`'s tied-embedding bug (same issue documented
above for the RHT submissions -- `lm_head.weight` and `embed_tokens.weight`
alias one storage but both keys appear in `state_dict()`) was fixed at this
point, since nothing had been submitted for grading yet.

### MATH-500 on Qwen3.5-4B: a token-budget lesson, then real numbers

First pass (`math500_{bf16,int8,int4,int4_quip}`, `max_new_tokens=2048`,
job 294381-equivalent run) gave surprisingly bad numbers -- bf16 only 0.448.
Cause: Qwen3.5-4B is a reasoning model (`<think>...</think>` chain-of-thought,
confirmed by inspecting raw generations), and 27-34% of generations were
truncated mid-`<think>` before ever reaching `\boxed{}`. These numbers are
kept only as a truncation-artifact data point, not a real result:

| arm | acc (2048 tok) | parse |
| --- | ---: | ---: |
| bf16 | 0.4480 | 0.728 |
| int8 (rtn) | 0.4540 | 0.734 |
| int4_quip (rht+gptq) | 0.4120 | 0.714 |
| int4 (rtn, no rotation) | 0.2700 | 0.660 |

Raising `max_new_tokens` to 16384 (batch_size=8) hit a second, unrelated
problem: batched generation waits for the slowest sequence in the batch, so
one long-reasoning straggler per batch inflated batches from ~90s to ~25min,
and both attempts (`_v2`, then `_v3`) were killed by `run_one.sbatch`'s
original `--time=12:00:00` limit at 40-48% complete, writing zero results.
Fixed by (1) raising the time limit to 36h (`scripts/run_one.sbatch`) and
(2) adding per-example checkpointing to `evaluate_math500.py` --
`run_math_eval` now flushes one CSV row per graded example to
`<output>.checkpoint.csv` as it goes, and resumes from that file on a rerun
(skips already-graded `example_id`s) -- so a future time-limit or node failure
loses at most the last unflushed batch, not the whole run. Plain `int4` (no
rotation, no GPTQ) was dropped from the corrected pass: the 2048-token data
already showed it clearly worst, not worth re-confirming at 3x the compute.

**Result** (`math500_{bf16,int8,int4_quip}_v4`, `max_new_tokens=16384`,
~25.5h wall clock per arm on 1xA40, run in parallel across 3 GPUs):

| arm | acc | correct | parse | level 1 | level 2 | level 3 | level 4 | level 5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bf16 | **0.8400** | 420/500 | 0.912 | 0.9535 | 0.9667 | 0.8667 | 0.8516 | 0.6866 |
| int8 (rtn) | 0.8000 | 400/500 | 0.920 | 0.9070 | 0.9222 | 0.8381 | 0.8203 | 0.6343 |
| int4_quip (rht+gptq) | 0.6760 | 338/500 | 0.860 | 0.9070 | 0.8556 | 0.7333 | 0.6562 | 0.4552 |

**This is the opposite of the old model's MMLU-Pro-math result.** On
Qwen3-4B-Instruct-2507, RHT+GPTQ INT4 was statistically indistinguishable
from bf16 (docs above, McNemar p=0.18). On Qwen3.5-4B's MATH-500, it costs a
real, monotonically-widening 16.4 points overall and 23.1 points at level 5 --
degradation grows with problem difficulty at every step (bf16 > int8 >
int4_quip, gap widening from level 1 to level 5 in lockstep). Two candidate
explanations, not yet disentangled: (a) MATH-500 is simply harder than
MMLU-Pro-math and gives rounding error more room to compound over longer
reasoning chains (the mechanism already argued for the old model); (b) the
GPTQ/RHT code was designed and only ever validated against a plain
multi-head-attention transformer, and may be doing a systematically worse job
on the 28/32 hybrid linear-attention layers it hasn't been tuned for (e.g. the
tiny `in_proj_b`/`in_proj_a` gating projections, or the interaction between
per-row rotation and the linear-attention recurrence). Worth checking before
using this compression scheme's numbers in the report as-is.

Raw checkpoint CSVs: `evaluation/results/queue/math500_*_v4.checkpoint.csv`.
Logged records: `evaluation/results/runs.jsonl` (tags `math500_bf16_v4`,
`math500_int8_v4`, `math500_int4_quip_v4`).

---

## Rotation audit + fast probe: why INT4 costs 16 points, and what 10% needs

After the v4 result, the first question was whether the QuIP rotation is
simply implemented wrong on this architecture. **It is not.** Four checks:

1. **Round-trip exact.** `inverse(forward(W)) == W` to ~1e-6 for every shape
   in this model, including the odd `(32, 2560)` gate projections (block size
   correctly degrades to 32 there via `_largest_pow2_divisor`).
2. **Hessian transform correct.** `tr(E H E^T) == tr(E' H' E'^T)` to 1e-7
   with `E' = U E R`, confirming `H' = R^T H R` is both the right identity and
   correctly implemented, and that the output rotation `U` drops out.
3. **Incoherence works.** max/RMS on outlier-laden weights: 80 -> 5.4.
4. **The smoking gun** (`scripts/tmp/audit_layer_error.py`): after rotation,
   *every* module type converges to the same relative INT4 error --

   | module | shape | relerr no-rot | relerr rot |
   | --- | --- | ---: | ---: |
   | linear_attn.in_proj_a | (32, 2560) | 13.13% | 11.695% |
   | linear_attn.in_proj_b | (32, 2560) | 13.01% | 11.695% |
   | linear_attn.in_proj_qkv | (8192, 2560) | 12.07% | 11.721% |
   | linear_attn.out_proj | (2560, 4096) | 12.36% | 11.717% |
   | mlp.gate_proj | (9216, 2560) | 12.00% | 11.724% |
   | self_attn.o_proj | (2560, 4096) | 12.68% | 11.712% |
   | self_attn.v_proj | (1024, 2560) | 12.63% | 11.713% |

   That flat 11.71-11.72% column is exactly what working incoherence
   processing looks like: the rotation Gaussianizes every matrix, so they all
   land on the same floor. And that floor is the *theoretical* one -- a
   uniform 4-bit quantizer on Gaussian weights with group-128 amax scaling has
   step ~0.387 sigma, predicting sqrt(step^2/12) ~ 11.2% vs 11.7% measured.

**Conclusion: the INT4 arm is sitting on the information-theoretic floor for
scalar quantization.** There is no bug to fix and no headroom left in scalar
4-bit. Going below it requires vector/lattice quantization (QuIP#'s E8
codebook, AQLM's learned codebooks) -- the shaping gain those papers exist to
capture -- not a better scalar rounder.

Two other candidate bugs were checked and eliminated: the hybrid architecture
passes **identical** forward kwargs to linear- and full-attention layers (so
GPTQ's replay of layer-0 kwargs is safe here), and excluding the
linear-attention gates from quantization changes KL by only 1.4% (the gate
hypothesis -- that quantizing the per-head decay/write gates destabilizes the
recurrence -- is wrong).

### scripts/quant_probe.py -- a fast proxy for iteration

A MATH-500 arm costs ~25 GPU-hours, which makes hypothesis testing impossible
against a deadline. `scripts/quant_probe.py` measures perplexity and mean
per-token `KL(bf16 || quantized)` on held-out GSM8K text in **~20 seconds per
policy**, and supports arbitrary module-selection policies, bit widths,
embedding quantization, and pruning. Everything below came from it.

**Bit-width curve** (all Linears, rotated RTN, group 128):

| bits | ppl | d_ppl | KL/token |
| ---: | ---: | ---: | ---: |
| bf16 | 2.6649 | - | - |
| 8 | 2.6655 | +0.0006 | 0.00065 |
| 4 | 2.7784 | +0.1135 | 0.048 |
| 3 | 4.0884 | +1.4236 | 0.433 |
| 2 | 489949.9 | - | 12.20 |

Scalar quantization falls off a cliff below 4 bits and is *destroyed* at 2.

**Sensitivity by module group** (INT4): attention-side projections take
~20.2 KL per billion params quantized vs ~10.8 for MLP -- **2x more sensitive
per parameter**, which is the argument for spending bits unevenly.

**Pruning** (no retraining) is strictly dominated:

| method | stored bits/weight | ppl | KL/token |
| --- | ---: | ---: | ---: |
| INT4 quant | 4.125 | 2.778 | 0.048 |
| 50% unstructured magnitude | ~9 (mask + fp16) | 4.130 | 0.450 |
| 2:4 semi-structured | ~9-10 | 11.914 | 1.495 |

50% unstructured pruning buys exactly 3-bit-quantization quality at 9 bits of
storage; 2:4 (a constrained 50% prune, so necessarily worse) is far worse
still. Both cost roughly double INT4's bits while doing 10-30x the damage.
Pruning is not competitive for a pure memory target without recovery
fine-tuning.

### The embedding is the binding constraint

Qwen3.5-4B's vocab is 248,320, so the tied embedding is 635.7M params =
**1271 MB in bf16 -- 41% of the current INT4 checkpoint**, and more than the
entire ~841 MB that a 10%-of-bf16 target allows. Quantizing it is not
optional. Measured cost of doing so:

| config | linears | embedding | total | ratio | ppl |
| --- | ---: | ---: | ---: | ---: | ---: |
| v4 (today) | INT4 1840 MB | bf16 1271 MB | 3113 MB | 2.70x | 2.778 |
| + INT4 embedding | INT4 1840 MB | INT4 328 MB | 2170 MB | **3.89x** | 2.829 |

**953 MB saved for +0.05 ppl** -- the single biggest win currently available,
and it has never been in any submitted arm.

### What 10% actually requires

Target 841 MB against 8,411,502,592 B bf16. Even with the embedding at 2 bits
(159 MB), the 3.569B Linear params must fit in ~680 MB = **~1.5 bits/weight**.
Scalar RTN at 2 bits already gives ppl 490,000, so this is out of reach for
scalar methods by a wide margin and needs, roughly in order of value:

1. **Vector / lattice quantization** (E8 as in QuIP#, or AQLM codebooks) --
   the only family that functions at ~2 bits and below.
2. **Quantized embedding** -- mandatory, and cheap (above).
3. **Recovery fine-tuning / distillation** -- every sub-3-bit result in the
   literature depends on it.
4. **Mixed precision** -- attention 2x more sensitive per param than MLP.

### A caveat on the v4 numbers themselves

INT8 measures KL 0.00065/token -- distributionally almost identical to bf16 --
yet scored 0.800 vs bf16's 0.840 on MATH-500. A model that close should not
lose 4 points. The likely explanation is greedy-decoding chaos: one flipped
token early in a 16k-token chain diverges the whole derivation. That implies
single greedy MATH-500 runs carry substantially wider effective error bars
than the binomial s.e. suggests, and 2-4 point gaps between arms should not be
over-interpreted.

---

## Orientation search on the loss-preserving manifold -- negative result

**Idea.** Certain transformations leave a transformer's function exactly
unchanged: orthogonal rotations folded through the residual stream (QuaRot,
arXiv:2404.00456), per-channel scale migration between consecutive linears
(SmoothQuant/AWQ), and permutations. They form a manifold of functionally
identical models, so moving along it costs *nothing* in loss while changing
quantization error -- "stay at the local minimum, change the orientation".
SpinQuant (arXiv:2405.16406) *learns* a rotation on that manifold.

Our setup has *more* freedom than QuaRot: because Track 1 restores to dense
bf16, the rotation is undone at restore time, so it need not be absorbable into
the architecture -- any orthogonal matrix is legal. And only a 4-byte PRNG seed
is stored, so trying N rotations and keeping the best costs zero bytes. We had
never asked whether seed `0x5EED` is any good.

**Measured** (`scripts/rotation_search.py`, 24 seeds x 4 real layers, INT4,
group 128; loss proxy is `tr(E H E^T)` with a power-law-spectrum Hessian):

| layer | weight relerr spread | Hessian-wtd best/mean |
| --- | ---: | ---: |
| linear_attn.in_proj_qkv (8192, 2560) | 0.039 pp | 1.004x |
| linear_attn.in_proj_z (4096, 2560) | 0.034 pp | 1.003x |
| mlp.gate_proj (9216, 2560) | 0.014 pp | 1.001x |

**Verdict: no exploitable headroom.** Best-of-24 improves the loss proxy by
0.1-0.4%. The prediction going in was that weight error would be flat (it is --
all seeds sit on the 11.71% Gaussian floor) but that the *Hessian-weighted*
error would vary usefully. It does not.

**Why, and this is the useful part.** The random Hadamard makes the
quantization error **isotropic**. For isotropic `E`,
`tr(E H E^T) ~ (||E||_F^2 / d) tr(H)` -- it depends only on the error
*magnitude*, not its orientation, so every random rotation is interchangeable.
That is concentration of measure: in high dimension all random rotations
Gaussianize and isotropize identically.

The consequence is a genuine trade-off worth stating: **isotropy is exactly what
incoherence processing buys, and it is exactly what removes any ability to steer
error into loss-insensitive directions.** You cannot have both. Sampling
orientations therefore cannot help; only *optimizing* to a structured,
deliberately non-isotropic rotation can (which is why SpinQuant's gradient
descent works where seed search does not).

## E8 lattice quantization at a *verified* rate

First attempt (`e8_quant` in `scripts/quant_probe.py`) scaled the lattice to a
target point count but then clamped lattice *coordinates* to [-1, 1] -- a cube,
not the ball the count assumed, which holds ~63x more points. Its rate therefore
drifted above the label: the "2-bit" setting measured 2.28 bits/weight actual,
and the "4-bit" setting's entropy estimate saturated (1,310,300 distinct
codewords for exactly 1,310,300 blocks -- every block got a unique codeword, so
the plug-in estimator just returns log2(N)). **Numbers from that version are not
rate-certified and are discarded.**

`scripts/e8_codebook.py` fixes this by enumerating an explicit codebook of
exactly `2^k` lowest-norm E8 points, making the rate `k/8` bits/weight by
construction. The enumeration is verified against E8's theta series: shell
counts at norm^2 = 0, 2, 4, 6, 8, 10 come out 1, 240, 2160, 6720, 17520, 30240,
matching the known values exactly. The 2-bit codebook is 2^16 points spanning
norm^2 in [0, 12].

**Result at a genuine 2.000 bits/weight:**

| quantizer | rate | ppl | d_ppl | KL/token |
| --- | ---: | ---: | ---: | ---: |
| bf16 | 16 | 2.6649 | - | - |
| scalar RTN | 2.0 | 489949.9 | - | 12.205 |
| **E8, exact 2^16 codebook** | **2.0** | **20.339** | +17.674 | 2.056 |
| E8, MLP layers only | 2.0 | 4.232 | +1.567 | 0.427 |
| scalar RTN (for scale) | 3.0 | 4.088 | +1.424 | 0.433 |

The lattice works, and dramatically: at matched rate it turns a destroyed model
(ppl 490k) into a merely damaged one (ppl 20.3), a ~24,000x difference in
perplexity. But 20.3 against bf16's 2.67 is **not a usable model**, so *2 bits
is not reachable by lattice quantization alone*.

That agrees with the literature rather than contradicting it. QuIP# reaches
usable 2-bit only by stacking three things absent from this measurement: a
structured E8P codebook, **adaptive rounding (LDLQ/GPTQ) in place of the plain
nearest-codeword RTN measured here**, and **fine-tuning**. What is measured
above is the weakest form of the method, which makes the remaining two
ingredients the priority rather than a nice-to-have.

Note also that exact-rate E8 at 4 bits would need a 2^32-codeword table, which
cannot be enumerated; higher rates require residual / multi-stage quantization
(e.g. 2 bits + 2 bits on the residual).

**Cost caveat for planning.** The cheap-iteration property of
`scripts/quant_probe.py` (~20 s/policy) holds for scalar, pruning and embedding
sweeps but **not** for exact-rate lattice: brute-force nearest-codeword search
over 65,536 codewords for ~446M 8-dim blocks is ~2e14 FLOPs, and measured
814 s (MLP only) to 1284 s (all layers) per policy. A structured decoder would
be needed before lattice experiments can iterate quickly.

---

## Quantization-aware reconstruction (STE) -- works, +42% MSE

`scripts/qat_layer_recon.py`. A Track-1 artifact restores from the compressed
checkpoint, so anything learned must be representable on the quantization grid.
That rules out ordinary fine-tuning and rules out merging a LoRA (merged weights
leave the grid), leaving quantization-aware training: train the quantized
forward through a straight-through estimator and store `quant(W_master)`.

Per-Linear rather than per-block, because the block version died with "backward
through the graph a second time" -- Qwen3.5's gated-linear-attention layers cache
a computed tensor internally, so the second backward re-enters the first
iteration's freed graph, and detaching the cached forward kwargs did not reach
it. Per-Linear sidesteps the recurrent internals and targets the objective that
matters anyway: `min || quant(W) X^T - W_bf16 X^T ||^2`, i.e. exactly what GPTQ
solves greedily in closed form.

**First attempt diverged: -178% (3x worse than round-to-nearest).** Cause, worth
recording because it is a trap: the quantization scale was recomputed from the
optimizer's drifting master copy each step, so drift inflated amax -> inflated
the step -> coarsened the grid -> raised the MSE, self-reinforcing and
compounding with depth (-217% at block 0 to -585% at block 2). Adam moves each
parameter by ~lr per step regardless of gradient scale, and lr=2e-4 against a
weight std of ~0.015 is enormous.

Fixed by (1) freezing the grid at `W0`, (2) making lr relative to each weight's
std, (3) keeping the best iterate so it cannot regress below the RTN baseline.

**Result (MetaMathQA calib, 3 blocks, INT4, 300 steps):** mean layer-output MSE
reduction vs round-to-nearest **+42.30%**.

| layer (block 2) | MSE reduction |
| --- | ---: |
| linear_attn.in_proj_b | +59.2% |
| linear_attn.in_proj_a | +51.9% |
| mlp.down_proj | +53.0% |
| linear_attn.in_proj_qkv | +18.8% |
| linear_attn.in_proj_z | +18.1% |
| mlp.gate_proj / up_proj | +9.4% / +9.6% |

Caveats: measured against **RTN, not GPTQ** (the shipped submission already uses
GPTQ, which approximates this objective, so the fair comparison is STE vs GPTQ
and has not been run), and it is layer-output MSE, not end-to-end KL.

## Entropy-constrained / RDO rounding -- negative, and provably so

`scripts/ecq_rdo.py`. Round-to-nearest minimizes distortion at a fixed *level
count*, but memory is paid in *entropy*, so quantize against
`min (w/s - c)^2 + lambda * (-log2 p(c))` instead -- entropy-constrained scalar
quantization (Chou, Lookabaugh & Gray, IEEE T-IT 1989), the same rate-distortion
optimized quantization video codecs use.

First sweep used lambda in [0.0002, 0.02] and moved nothing (0.0028 bits). That
range was 1-3 orders of magnitude too small: a rounding decision changes
distortion by at most ~`1 - 2|delta|` ~ 1 while adjacent codes differ by ~0.2-1
bit of rate, so the rate term only competes at lambda ~ 1/Delta_bits ~ 0.3-1.

**Corrected sweep (6 real Linears, INT4, group 128):**

| lambda | entropy | relerr | gap to Shannon (bits) |
| ---: | ---: | ---: | ---: |
| 0.00 (RTN) | 3.3853 | 11.722% | **0.293** |
| 0.05 | 3.3782 | 11.734% | 0.287 |
| 0.10 | 3.3709 | 11.771% | **0.284** (best) |
| 0.20 | 3.3556 | 11.924% | 0.288 |
| 0.35 | 3.3306 | 12.371% | 0.316 |
| 0.50 | 3.2987 | 13.153% | 0.372 |
| 1.00 | 3.1884 | 16.941% | 0.627 |
| 2.00 | 2.8478 | 31.236% | 1.169 |

**Verdict: not worth it.** The column to read is the *gap*, not the bits: RDO
improves rate-distortion efficiency by 0.009 bits and then actively degrades it.
The apparent bit savings at higher lambda are not savings -- more error is given
up than the bits are worth.

**Why, and this is the useful theory.** Gish & Pierce (1968) showed uniform
quantization *with entropy coding* is already asymptotically optimal among scalar
quantizers, within 0.254 bits of the rate-distortion bound; we measure 0.293. So
round-to-nearest plus entropy coding already sits at the scalar optimum and no
assignment rule can improve on it. This separates two things that look alike:

| | size | recoverable |
| --- | ---: | --- |
| **Redundancy** -- non-uniform codes, 4.125 bits carrying 3.385 | 0.615 bits | **yes**, entropy coding, free |
| **Space-filling loss** -- 1-D packing inefficiency | 0.254-0.29 bits | **no in 1-D**; needs dimension > 1 |

RDO attacks the second with a one-dimensional tool, hence ~nothing. That bit is
only available in higher dimensions, which is precisely the E8 result (at matched
1.49-bit entropy: 42.83% error vs scalar's 46.17%).

**Consequence for planning: ~5x is the scalar ceiling** (INT4 + quantized
embedding + entropy coding, with STE recovering some accuracy). 8-10x requires
vector quantization, where the 0.25 bits becomes available.

---

## mixed_entropy_submission: 19.1% reached, and it breaks the model

`mixed_entropy_submission/code.py` stacks three measured changes on
`rht_gptq_int4_submission`: entropy-coded codes (lossless), an INT4 tied
embedding, and mixed precision (attention INT4 / MLP INT3, allocated by the
measured 2x output-sensitivity gap between attention and MLP).

**Build confirms the size projection exactly.** 2.931 coded bits/weight over
4,204,789,760 params; checkpoint 1,608,173,554 B = 1.4977 GiB = **5.23x**
against the 8,411,502,592 B bf16 reference -- **19.12% of original**, under the
20% target. The codec was verified bit-exact before any GPU time was spent:
restored weights are identical with and without entropy coding, at both widths
(deflate 0.860x of packed at 4 bits, 0.623x at 3 bits -- the wasted bit from
packing 3-bit codes into nibbles is recovered, so no bespoke 3-bit packing is
needed). zlib lands at 3.438 bits/weight against the 3.385-bit entropy bound,
capturing 94% of what a bespoke rANS would.

**And the accuracy is a collapse.** MATH-500, 500 examples, max_new_tokens
16384, evaluated as three disjoint stride-shards merged (job 309010-309013,
~8.6h wall clock instead of ~25h):

| level | bf16 | mixed 19.1% | drop |
| --- | ---: | ---: | ---: |
| 1 | 0.9535 | 0.6744 | -27.9 pp |
| 2 | 0.9667 | 0.5667 | -40.0 pp |
| 3 | 0.8667 | 0.4381 | -42.9 pp |
| 4 | 0.8516 | 0.3516 | -50.0 pp |
| 5 | 0.6866 | 0.1791 | -50.8 pp |
| **all** | **0.8400** | **0.3900** | **-45.0 pp** |

parse_rate 0.912 -> 0.726.

The level-1/2 collapse is the diagnostic: a model that had merely run out of
precision for *hard* problems would hold near bf16 on the easy ones. Losing 28
and 40 points at levels 1-2, with parse rate falling to 0.73, means generation
itself is impaired. **INT3 on the MLP is too aggressive** -- the 2x
sensitivity advantage that justified spending the cheap bits there does not
survive an actual bit being removed.

This was the predicted risk, and the prediction was quantitatively close: the
RTN probe measured KL 0.188 for this config versus 0.048 for plain INT4, and the
estimate from that (0.40-0.55) bracketed the outcome at 0.390. **KL on held-out
text is a usable early-warning signal for generation collapse** -- worth 20
seconds before committing 25 GPU-hours.

Sharding note: shards stride the dataset (`i::N`) rather than slicing it.
MATH-500 is ordered by subject and level, so contiguous blocks would give each
shard a skewed difficulty mix; striding keeps each shard distributionally
identical to the whole and makes the merge exactly equal to an unsharded run.

---

## MATH-500 ablation of mixed_entropy_submission -- the embedding is free

Three arms, each 1 compress + 3 disjoint stride-shards of MATH-500 (500
examples, max_new_tokens 16384), differing by exactly one change so the deltas
attribute cleanly. Entropy coding gets no arm because it is bit-exact lossless
(verified directly): identical weights, smaller file.

| arm | attn | mlp | emb | ratio | % of bf16 | MATH-500 | parse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bf16 | - | - | - | 1.00x | 100% | 0.8400 | 0.912 |
| B | 4 | 4 | bf16 | 2.96x | 33.8% | **0.7240** | 0.870 |
| C | 4 | 4 | 4 | **4.49x** | **22.3%** | **0.7220** | 0.858 |
| D | 4 | 3 | 4 | 5.23x | 19.1% | 0.3900 | 0.726 |
| *shipped* int4_quip | 4 | 4 | bf16 | 2.70x | 37.0% | 0.6760 | 0.860 |

**C - B = quantizing the tied embedding is free.** 361 vs 362 correct out of
500 -- a 0.2 pp difference against a ~2 pp binomial s.e. This buys
2.96x -> 4.49x at no measurable accuracy cost, and confirms the probe's
prediction (+0.05 ppl, KL 0.048 -> 0.063) on the real benchmark. Given the
embedding is 41% of an INT4 checkpoint at this vocabulary (248,320), it is the
single highest-value change available and it had never been in a submitted arm.

**D - C = INT3 on the MLP is catastrophic**, -33.2 pp. See the section above;
the level-1/2 collapse shows the model is broken rather than precision-limited.

Per-level, C degrades in the shape a *working* compressed model should --
easy problems intact, loss concentrated where chains are long:

| level | bf16 | C (22.3%) | D (19.1%) |
| --- | ---: | ---: | ---: |
| 1 | 0.9535 | 0.9302 | 0.6744 |
| 2 | 0.9667 | 0.8889 | 0.5667 |
| 3 | 0.8667 | 0.7905 | 0.4381 |
| 4 | 0.8516 | 0.6797 | 0.3516 |
| 5 | 0.6866 | 0.5299 | 0.1791 |

### Run-to-run variance: differences under ~5 points are not real

Arm B is the *same method* as the shipped `int4_quip` (INT4 GPTQ + RHT, bf16
embedding) yet scored 0.7240 against its 0.6760 -- 4.8 pp apart from
algorithmically equivalent pipelines. This corroborates the earlier INT8
anomaly (KL 0.00065, distributionally almost identical to bf16, yet 4 points
down on MATH-500).

The mechanism is greedy decoding over long chains: one flipped token early in a
16k-token derivation diverges everything after it, so per-question outcomes are
close to a coin flip on borderline problems regardless of how small the weight
perturbation is. **Consequence for the report: single-run MATH-500 gaps below
~5 points should not be interpreted**, which also means C's apparent +4.6 pp
over the shipped model is parity, not an improvement. The compression ratio is
the real gain there.

**Verdict: arm C is the submission candidate.** 4.49x / 22.3% at 0.7220,
dominating the shipped 2.70x / 0.6760 on both axes. 20% was not reached: D
proves the last ~0.02 effective bits is where this model fails, and the scalar
levers for recovering it are exhausted (RDO -> 0.009 bits, pruning strictly
dominated, rotation search -> 0.3%). Going below ~22% needs vector quantization
plus recovery fine-tuning, both measured as real but neither a two-day build.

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

---

## GRPO recovery on the 16.9% build -- RL repairs generation, not arithmetic

The 16.9% artifact (`attn3/mlp3/emb4/vision2`, RHT+GPTQ, entropy-coded; the
only build so far that quantizes the vision tower, and so the only one under
20% against the *full* 9.32 GB checkpoint rather than only the text tower)
scores **0.2320 (116/500)** on MATH-500 with **parse_rate 0.600** (job 312491,
26 h, fp16, 16384 max_new_tokens).

The parse rate is the tell. Across builds it tracks accuracy almost perfectly:
0.912 at bf16, 0.726 at attn4/mlp3, 0.600 here. The compressed model is not
mainly getting the mathematics wrong -- it is failing to terminate and emit
`\boxed{}` at all.

GRPO was run against that artifact to test whether the damage is recoverable
(job 312497, 3 h 45 m on one A40; TRL GRPO + LoRA r=32/alpha=64 on all
attention and MLP projections, GSM8K-train, 2000 prompts, 300 steps, 4
generations/prompt, lr 1e-5, beta 0.04, temperature 1.0, 640-token completion
cap). Two earlier attempts died first: 312495 on a `GRPOConfig` signature
change (`max_prompt_length` removed), 312496 in the backward pass.

| steps | reward | correct | format | KL | entropy | mean len | clipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0-50 | 0.260 | 0.190 | 0.070 | 0.009 | 0.815 | 593.5 | 0.84 |
| 50-100 | 0.312 | 0.250 | 0.062 | 0.014 | 0.741 | 595.0 | 0.82 |
| 100-150 | 0.410 | 0.335 | 0.075 | 0.015 | 0.694 | 570.5 | 0.75 |
| 150-200 | 0.486 | 0.390 | 0.096 | 0.022 | 0.672 | 513.8 | 0.57 |
| 200-250 | 0.637 | 0.520 | 0.117 | 0.021 | 0.648 | 530.6 | 0.61 |
| 250-300 | 0.525 | 0.405 | 0.120 | 0.029 | 0.687 | 539.0 | 0.67 |

First 50 vs last 50 steps: reward +0.265 +/- 0.065 (**+4.1 sigma**), correctness
reward +0.215 +/- 0.059 (**+3.6 sigma**), clipped_ratio -0.180 +/- 0.051
(**-3.5 sigma**).

**The clipped-ratio line is the mechanism.** At the start 84.5% of completions
hit the 640-token cap without terminating; by the end 66.5% did. RL is not
teaching the compressed model mathematics it has lost -- it is restoring
control over *stopping*, which is exactly the capability the parse-rate
collapse says quantization destroyed. That reframes recovery training for the
low-bit tiers: the cheap win is not accuracy, it is format compliance.

Caveat on these numbers: they are a training curve at temperature 1 over a
moving policy, on GSM8K, which was also the training distribution and is much
easier than MATH-500. They are not a held-out measurement.

### Held-out check (running)

MATH-500, **250 examples stratified by level** (proportional quotas by largest
remainder, deterministic under `--sample-seed 0`), split into 3 stride-shards
so each shard carries a balanced slice of every level:

| level | full | share | sample | share | shard 0/1/2 |
| --- | ---: | ---: | ---: | ---: | :--- |
| 1 | 43 | 0.086 | 21 | 0.084 | 7/7/7 |
| 2 | 90 | 0.180 | 45 | 0.180 | 15/15/15 |
| 3 | 105 | 0.210 | 53 | 0.212 | 18/18/17 |
| 4 | 128 | 0.256 | 64 | 0.256 | 21/21/22 |
| 5 | 134 | 0.268 | 67 | 0.268 | 23/22/22 |

Stratification matters here because per-level accuracy is the diagnostic that
separates "out of precision on hard problems" from "generation is broken", so
the level breakdown must not carry sampling noise of its own. `--limit 200`
would have been contiguous, and MATH-500 is ordered by subject and level: it
over-weights level 1 by 22% relative to the full set.

The adapter was merged into the base weights (job 317661, 12 min) rather than
loaded at eval time, so both arms traverse an identical code path and any
difference is attributable to weights alone -- and merging is the form a
submission would need anyway, since the adapter has to be folded in before
re-quantization.

**The control costs no GPU time:** the earlier full-500 run of the same
artifact has a prediction for every example, so it subsets by `example_id` to
exactly these 250 -- a paired comparison, same problems, same grader, same
decode settings. Control on this subset: **0.2080 (52/250), parse 0.5960**.

Jobs 317676-317678. Comparison via `scripts/compare_grpo_arms.py` (McNemar on
discordant pairs -- a paired test is what this design earns, and it is far more
sensitive than comparing two independent accuracies given the ~5-point
run-to-run variance recorded above).

### Size accounting if it works

The LoRA is 243,848,336 B = 2.6% of the full checkpoint, which would take the
16.9% build to ~19.1% -- inside 20%, but tight. Two ways out: merge and
re-quantize (free, but re-quantization eats some of the gain), or drop to
rank 8 and store the adapter at 8-bit (~30 MB = 0.3%, no re-quantization
loss). The second is also what the sub-2-bit literature says is mandatory at
the 10% tier, so it is worth building properly.

---

## Lossless compression from INT8 -- measured ceiling is 1.15x, so 20%/10% are impossible

Question asked: since INT8 per-output-channel RTN is indistinguishable from
bf16 here (0.8756 vs 0.8756 on MMLU-Pro math), can *lossless* coding on top of
INT8 reach the 20% or 10% targets? That needs 2.5x and 5.0x respectively on
the INT8 code stream.

**Measured on this model's own weights** (symmetric per-output-channel absmax
RTN, `round(W/s)` clamped to +/-127, s = max|W_row|/127 -- the exact scheme in
`int8_rtn_submission/`), independently twice:

| measurement | weights sampled | H0 bits/weight |
| --- | ---: | ---: |
| run A (embed, layers 0/15/31, MTP, all tensor types) | 1,071,022,080 | 6.9555 |
| run B (embed, layers 1/10-13 mlp gate/down) | 848,035,840 | 6.9542 |

Per-tensor H0 spans 6.21-7.14; the MLP tensors that dominate the parameter
count sit at 6.88-7.13.

```
order-0 entropy bound        : 6.954 b/w  -> 1.150x  -> 43.46% of bf16
order-1 (cond. on left nbr)  : 6.720 b/w  -> 1.191x   (gain 0.019 b/w)
zlib -9                      : 1.173x
lzma -6                      : 1.178x
```

**So the lossless ceiling from INT8 is ~1.15-1.19x, landing at ~42-43% of
bf16 -- short of even the 40% tier, 2.1x short of 20%, and 4.2x short of 10%.**
This is Shannon's source coding theorem, not an engineering gap: modern coders
already reach within 0.02-0.05 bits of the bound.

Sanity check from first principles: a per-channel scale gives every row the
full +/-127 range, so codes are approximately a discretized Gaussian with
sigma ~= 32, whose entropy is log2(32*sqrt(2*pi*e)) ~= 7.05 bits -- within 0.1
bits of measurement.

### Why the published "INT8 compresses 1.6-2.0x" numbers do not apply

Mao et al. (arXiv:2403.01384) state the mechanism outright: *"Channel-wise
quantized matrices have more information but are less compressible... resulting
in a compression rate of only 1.1 to 1.2 times"*, and *"as accuracy improves,
compressibility diminishes."* Their Table III, extra lossless ratio on INT8
OPT weights (1.3b/6.7b/13b/30b):

| coder | per-*tensor* (SmoothQuant) | per-*channel* (LLM.int8) |
| --- | --- | --- |
| Zstd | 2.22 / 1.78 / 1.66 / 1.69 | 1.30 / 1.20 / 1.18 / 1.11 |
| FSE (rANS) | 2.11 / 1.77 / 1.66 / 1.68 | 1.31 / 1.20 / 1.18 / 1.11 |
| Huffman | 2.15 / 1.76 / 1.66 / 1.69 | 1.30 / 1.20 / 1.18 / 1.11 |

A per-tensor scale is set by the single largest outlier in the whole matrix, so
a typical channel uses a sliver of the range and the histogram collapses toward
zero -- compressible, but that is exactly the accuracy already refused. **The
compressibility you would gain is the accuracy you gave up.** Our 1.15x sits
inside their per-channel band, which also *shrinks* with model size.

Caveats for citation: Mao et al.'s Table I row labels appear swapped relative
to their own prose (cite Tables II/III). The ISCA'26 "int8 -> 4-5 bits" figure
is verbatim but the paper never specifies its INT8 granularity; their sq8
figure (1.1-1.3x) is the one that transfers. Same warning applies to their
"int4 retains 0.6-1.0 bits" -- do **not** budget 4-6x entropy gains on the
`rht_gptq_int4` codes; those measured H = 3.385 b/w here.

### Why the lossless literature does not transfer at all

DFloat11, ZipNN, Huff-LLM, Brevis and Unweight all compress the **bf16 exponent
field and nothing else** (sign ~1.0 bit of 1, exponent ~2.6 of 8, mantissa ~7
of 7 i.e. incompressible). That single field is the entire ~1.45x industry
ceiling on float checkpoints. **An INT8 checkpoint has no exponent field** --
that redundancy was already spent by quantizing. This is structural, not a gap
in effort.

### Structural redundancy beyond i.i.d. coding -- six routes, all dead

Measured on layers 14/15/16 `mlp.{gate,down}_proj`, per-channel INT8:

| route | measurement | gain |
| --- | --- | --- |
| order-1 context modeling | H 6.739 -> 6.720 given left neighbour | 0.019 b/w |
| **cross-layer delta coding** | H(g15-g14)=7.573 vs H(g15)=7.077 | **negative, -0.5 b/w** |
| row/tensor dedup | 4096/4096 rows unique | zero |
| permutation canonicalization | log2(9216!) over 23.6M weights | 0.0046 b/w (exact ceiling) |
| sparsity + RLE | P(code==0) = 1.29% | zero |
| exact low-rank | full rank 2560/2560, sigma_min 584 of 12630 | none exists |

The delta result is decisive: adjacent layers' quantized weights are
statistically **independent**, so predicting one from the next enlarges the
alphabet without reducing uncertainty. XOR/delta coding works between a
fine-tune and its base model, not within one model.

### Consequences for this project

1. **Every remaining gain must be lossy.** Entropy coding is a ~15% multiplier
   on whatever the quantizer produces, and it is already captured.
2. **RHT is in direct tension with the entropy coder.** Randomized Hadamard
   makes each block as close to i.i.d. Gaussian as possible -- precisely the
   operation that *maximizes* code entropy for a fixed alphabet. This is the
   same "Great Inversion" (arXiv:2608.25188) proved for grouped shared-scale
   quantization vs allocation-flexible coding: they are opposed under
   within-group majorization. Still unmeasured in this pipeline.
3. **The honest version of "lossless + lossy" is joint RDO**, i.e. shape the
   code histogram to be cheap *while* quantizing -- Float8@2bits / EntQuant
   (ICML 2026, arXiv:2601.22787), which reaches 2.1 and 1.7 b/w data-free. Our
   own RDO attempt (above) returned 0.009 bits -- but it ran **with rotation
   on**, i.e. in exactly the flattened regime where RDO has nothing to work
   with. That negative may be a property of RHT, not of RDO.
4. **Direct evidence on this model family, and it is brutal.** Recover-LoRA
   (arXiv:2606.04238) reports Qwen3-4B at INT2 g32 on gate/up projections only:
   MMLU 68.3 -> 24.5, TinyGSM8k 56.3 -> **1.5**; LoRA + synthetic-data
   distillation recovers GSM8K to 27.8. That is the closest published analogue
   to the 10% tier at this model size, and it independently supports the GRPO
   recovery arm: at aggressive rates, recovery training is the difference
   between 1.5 and 27.8.

## 2026-10-01 -- Near-lossless 40% tier: entropy-coded 6-8 bit GPTQ, no RHT

`near_lossless_submission/` (fork of Week06 Compression_40; codes >4 bits
stored one per byte then deflated; RHT off; bit widths via env vars).
Calibration GSM8K 128x2048. Sizes from `scripts/nl_size.py` (text tower only,
vs 8,411,502,592 B bf16):

| arm | attn/mlp/emb bits | scales | text bytes | % bf16 | b/w |
| --- | --- | --- | ---: | ---: | ---: |
| nlB | 8/7/7 | per-row | 3,374,775,641 | 40.12% (over) | 6.419 |
| nlC | 7/7/7 | per-row | 3,219,507,752 | 38.28% | 6.124 |
| nlA | 6/6/8 | g128 fp16 | 3,200,342,674 | 38.05% | 6.088 |

nlA came in ~4 points above the research estimate: per-group absmax
re-normalizes every 128 weights to fill the grid, which flattens the code
histogram (6-bit g128 codes ~5.8 b/w coded vs ~5.0 for per-row). Group
scales cost entropy as well as their own 0.125 b/w. MATH-500 80-sample
(stratified, seed 0) evals pending.

### MATH-500 80-sample (stratified, seed 0), vLLM 0.30 greedy, 16384 max tokens

| arm | % bf16 | acc | parse | lost vs bf16 | gained | McNemar p | >35k-char runs | wrong-but-answered |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bf16 | 100% | 0.8750 (70/80) | 0.925 | -- | -- | -- | 8 | 4 |
| nlC a7m7e7 row | 38.28% | 0.8000 (64/80) | 0.913 | 8 | 2 | 0.109 | 17 | 4 |
| nlA a6m6e8 g128 | 38.05% | 0.8125 (65/80) | 0.888 | 8 | 3 | 0.227 | 17 | 4 |

Wrong-but-answered is identical (4) in all three arms: the quantized models
do the maths no worse. The whole gap is runaway generations (8 -> 17 over 35k
chars), some ending in the template's literal `\boxed{ANSWER}`. Both arms
are inside 80-sample noise (p > 0.1) but point the same way.

vLLM throughput: ~10 min per arm on one A40 (930 tok/s, 46x concurrency at an
18k context) vs ~45 min for zero completed problems on the HF batch-20 path.

**Pipeline bug found:** the base checkpoint stores 48 text tensors in fp32
(`linear_attn.A_log`, `linear_attn.norm.weight`, 24 layers). Loading in bf16
downcast them. A_log happens to be bf16-exact; the norm weights were off by up
to 2.4e-3. Fixed in near_lossless_submission: fp32 tensors pass through from
safetensors and are restored at fp32. Queued: a bf16 repeat (noise floor),
nlB2 a8m7e6 row + fp32 fix (~39.2%), INT8-everywhere + fp32 fix (43.5%,
over budget, as a reference).

### Graded-protocol evals (temperature 1, 32K tokens, thinking on; 80 problems x 4 samples)

Per `updated_instructions.pdf` section 3.2. The greedy/16K runs above truncated 11/80
bf16 thinking traces, so they overstated the quantization damage. Paired
per-problem permutation test vs bf16 (`scripts/compare_vllm_arms.py`).

| arm | % bf16 | acc (of 320) | delta vs bf16 | p | truncated |
| --- | ---: | ---: | ---: | ---: | ---: |
| bf16 | 100% | 0.8812 (282) | -- | -- | 27 |
| INT8 everywhere, fp32 fix | 44.24% | 0.8812 (282) | +0.0 pts | 1.00 | 24 |
| nlD a8m8e6 (emb cut only) | 42.64% | 0.9000 (288) | +1.9 pts | 0.18 | 23 |
| nlD a8m7e8 (MLP cut only) | 41.01% | 0.8781 (281) | -0.3 pts | 1.00 | 31 |
| nlB2 a8m7e6 (zlib) | 39.41% | 0.8531 (273) | -2.8 pts | 0.16 | 33 |

INT8 is exactly bf16-level. Neither the MLP 8->7 cut nor the embedding 8->6
cut measurably hurts on its own, which puts the B2 shortfall inside the
roughly +-2-3 point sampling noise of this protocol.

v2 (range-coded) builds at 8/7/7 per-row steps: E1 (GSM8K calibration) and E2
(bf16 thinking-trace calibration, 480 MetaMathQA train traces, 1.30M tokens)
are both 3,321,06x,xxx B = **39.48%** (6.317 b/w). Evals pending.

**v2 results (graded protocol, seed-0 sample):**

| arm | % bf16 | calibration | acc (of 320) | delta | p | truncated | L1 / L2 / L3 / L4 / L5 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| bf16 | 100% | -- | 0.8812 (282) | -- | -- | 27 | .893 / 1.00 / .926 / .857 / .786 |
| nlE1 v2 8/7/7 | 39.48% | GSM8K | 0.8750 (280) | -0.6 pts | 0.86 | 28 | .857 / 1.00 / .926 / .857 / .774 |
| **nlE2 v2 8/7/7** | **39.48%** | **bf16 thinking traces** | **0.8906 (285)** | **+0.9 pts** | 0.64 | 27 | .964 / 1.00 / .941 / .869 / .774 |

**nlE2 reaches bf16 accuracy at 39.48% of the bf16 text tower.** Recipe:
- GPTQ, no rotation, one fp16 step per output row;
- codes in [-qmax, qmax] with attention 127, MLP 63, embedding 63 (RTN);
- static per-tensor range coding;
- `A_log` and `linear_attn.norm` kept in fp32;
- GPTQ calibrated on 128x2048 tokens of bf16 thinking traces for MetaMathQA train questions.

E2 was picked from several arms, so there is selection bias. Confirmation runs on a fresh stratified sample (seed 1) are queued for bf16 and E2.

**Confirmation on a fresh sample (seed 1; 68 of 80 problems not in seed 0):**

| arm | acc (of 320) | delta | p | truncated | L1 / L2 / L3 / L4 / L5 |
| --- | ---: | ---: | ---: | ---: | --- |
| bf16 | 0.8750 (280) | -- | -- | 26 | 1.00 / .804 / .926 / .929 / .786 |
| nlE2 (39.48%) | 0.8750 (280) | +0.0 pts | 1.00 | 30 | 1.00 / .839 / .912 / .905 / .798 |

Pooled over both samples (640 sampled answers each): bf16 0.8781, nlE2 0.8828.
The 40% tier is at bf16 accuracy and was not selected on these problems.
Packaged as `24B4238/Week07/Compression_40/Submission01`.

**Frozen package check (Week07 Compression_40 Submission01, rebuilt from its own
folder):** 3,321,067,504 B (39.48%), byte-identical to nlE2. Graded protocol,
seed 0: **0.8906** (285/320) vs bf16 0.8812, delta +0.9 pts, p=0.71, truncated
22 vs 27. By level: L1 .893, L2 1.000, L3 .912, L4 .869, L5 .821.

## 2026-10-02 -- 20% tier stage 1: ECSQ + GPTQ + RHT (ecsq_submission)

`~/cs6013_work/nl/e20_s1_ecsq_rht`: **19.75% of bf16 (3.160 b/w)**. Recipe:
- sensitivity-allocated rates (MLP 3.0/3.0/3.1, lin-attn qkv 3.1, z 3.0, a/b 8, out 3.75, full-attn q 3.25, k/v 4.5, o 4.0, layers 0-1 +0.5, embedding 3.0 RTN-ECSQ);
- thinking-trace calibration.

| arm | % bf16 | acc (of 320) | delta | parse | truncated | L1 / L2 / L3 / L4 / L5 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| bf16 | 100% | 0.8812 | -- | 0.928 | 27 | .893 / 1.00 / .926 / .857 / .786 |
| e20 stage 1 | 19.75% | **0.2437** | -63.8 pts (p<0.001) | 0.391 | 69 | .607 / .482 / .250 / .155 / .048 |

**Failure mode: repetition loops, not truncation alone.**
- 195/320 answers have no `\boxed{}`. Only 69 of those hit 32K; 141 stopped without an answer, median 29k chars, and only 24 of them closed `</think>`.
- The traces reason coherently, then lock into a repeated line ("Wait, the label ($x$ is at (4.5,3)." x N).
- 47 answers were wrong-but-boxed (bf16: ~11).

This is the low-bit reasoning failure in arXiv:2606.02011, and the case recovery training targets. Next: KL distillation of an int8 r16 LoRA on bf16 thinking traces (scripts/distill_lora.py; traces generating).

### 20% tier stage 3: KL distillation of an int8 rank-8 LoRA (scripts/distill_lora.py)

Teacher data: 5,395 finished bf16 thinking traces on MetaMathQA train questions (12.4M tokens; 605 unfinished dropped).
- Student: frozen e20 stage-1 weights + rank-8 LoRA on all 248 decoder linears.
- Loss: forward KL(teacher || student) on response tokens, 6K-token windows.
- Optimizer: lr 2e-4, cosine schedule, accum 16, 356 tok/s on one A40.
- Storage: the adapter is int8 with per-row fp16 scales, **0.0352 b/w**, so the total is 3.195 b/w = **19.97%**.
- Rank 16 (0.066 b/w) would have exceeded the 3.20 budget on this base.
- KL/token: 0.129 at step 1, 0.089 at 10, 0.041 at 40, 0.021 at 160.

| arm | % bf16 | acc (of 320) | delta | p | no-box | truncated | L1 / L2 / L3 / L4 / L5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| bf16 | 100% | 0.8812 | -- | -- | -- | 27 | .893 / 1.00 / .926 / .857 / .786 |
| e20 stage 1 | 19.75% | 0.2437 | -63.8 | <.001 | 195 | 69 | .607 / .482 / .250 / .155 / .048 |
| **e20 + r8 distill, step 60** | **19.97%** | **0.8406** | **-4.1** | 0.063 | 28 | 32 | .857 / 1.00 / .926 / .869 / .631 |

Sixty steps (~1,000 traces) of distillation remove the repetition loops. The remaining gap is concentrated in level 5.

| e20 + r8 distill, step 160 | 19.97% | 0.8375 | -4.4 | 0.044 | 28 | 38 | .786 / 1.00 / .926 / .845 / .667 |

Steps 60 and 160 are statistically identical, and KL plateaus at ~0.022 after step 160. The rank-8 adapter is saturated, so the remaining gap comes from the base quantizer. The run was stopped at step ~225; the checkpoint is in ~/cs6013_work/distill/r8/state.pt.

Next: free budget with a frequency-aware embedding (math-seen rows ~3.1 b/w, others ~1.7; measured 1.79 b/w, KL 0.0132) and spend it on MLP and linear-attn rates. Then re-distill; 60-100 steps suffice.

## 2026-10-02 -- 10% tier (<= 1.60 b/w all-in): `tenpct_submission/`

Fork of `ecsq_submission/`. Tooling: `scripts/tenpct/` (run_build/run_steps sbatch, kl_eval.py,
recover.py, pack_adapter.py, gen_onpolicy.py). Sizes from `scripts/nl_size.py`, which includes
adapter tensors (they live in `state_dict`). KL proxy = KL(bf16 || model) per token on 65.5k
held-out bf16 thinking-trace tokens (calib file offset 1.0M, beyond the GPTQ window).

**Bug found in the 20% recipe (ecsq_submission, not edited):** `_solve_row_step` cannot reach the
8.0-bit target under the +-127 clamp, so alpha collapses to 1e-3 and `linear_attn.in_proj_a/b`
(the most sensitive tensors) are clipped to +-0.127 RMS: measured relative error 0.935 / 0.942 in
`e20_s1_ecsq_rht_hf` layer 0. The tenpct quantizer uses per-row absmax INT8 for rate >= 8.

Quantizer changes vs 20%: (1) per-tensor reconstruction LUT -- bin centroids, then Hessian-metric
least-squares refit (Gaussian sim at 1.5 b: midpoint 2.38 dB from RD bound, centroid 1.53 dB;
measured hw err L14 gate -17%); (2) GPTQ rate correction (one re-run with alpha rescaled, GPTQ
inflates entropy at low rate); (3) frequency-aware embedding: 23,304 rows seen in math text
(MetaMathQA/GSM8K train + bf16 thinking traces) at 3.0 b, the rest at 0.9 / 0.6 b, GPTQ against
the lm_head Hessian (final normed hidden states) + I, input-dim-only RHT; (4) optional QTIP-style
bitshift trellis (L=12, k=3, V=2 = 1.5 b/w, random Gaussian codebook, 64x16-tile sequences,
BlockLDLQ with 16-col blocks); (5) per-row LS step refit. Recovery: `recover.py` trains int8 LoRA +
per-row/col fp16 gains on every quantized linear + all raw-stored params (norms, dt_bias, A_log;
free), forward KL to bf16 on the 5,395 bf16 traces (max-len 4096, accum 16), private fla kernels
(~920 tok/s on A40).

| arm | config | % bf16 | b/w | KL | top-1 | MATH-500 (seed 0) | delta | p | trunc |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bf16 | -- | 100% | 16 | 0 | 1 | 0.8812 | -- | -- | 27 |
| 40% frozen (ref) | | 39.48% | 6.32 | 0.0012 | 0.989 | 0.8906 | | | |
| e20 20% stage 1 (ref) | | 19.75% | 3.16 | 0.141 | 0.878 | 0.2437 (main session) | | | |
| t10_T0_base | ECSQ+LUT, rates gate/up 1.42 down/qkv 1.52 z 1.35 out 2.25 q 1.6 kv 3.0 o 2.4 ab INT8, L0-1 +0.5, emb 3.0/0.9 | 9.61% | 1.537 | 0.303 | 0.835 | 0.0813 | -80.0 | 0.000 | 305 |
| t10_T1_trellis | T0 + trellis 1.5 b on MLP & LA qkv (L2-31), emb unseen 0.6 | 9.51% | 1.521 | 0.215 | 0.858 | not run | | | |
| t10_T0_R1 | T0 + recover r12 + gains + free, 267 steps / 150 min | 9.97% | 1.595 | 0.158 | 0.883 | 0.5344 | -34.7 | 0.000 | 114 |
| **t10_T1_R2** | T1 + recover r16 + gains + free, 176 steps / 100 min, lr 1.5e-4 | **9.97%** | **1.595** | 0.127 | 0.894 | **0.6312** | -25.0 | 0.000 | 99 |

Trellis vs ECSQ on real 262k-token Hessians (per-tensor hw-err geomean, T1/T0, layers 2-31):
gate 0.72, up 0.73 (rate 1.42 -> 1.5), down 0.83 (1.55 -> 1.52), LA qkv 0.85 (same rate);
non-trellis tensors 1.00. Trellis build cost: ~65 min compress vs 14 min.
R1 train KL/token: 0.25 (step 1) -> 0.168 (20) -> 0.125 (70) -> 0.113 (95) -> 0.100 (255).

Per-level accuracy (L1/L2/L3/L4/L5): bf16 .893/1.00/.926/.857/.786; T0 .286/.214/.059/.024/.000;
T0_R1 .786/.929/.559/.488/.214; T1_R2 .786/.964/.574/.690/.345.

**Arm verdicts.**
- T0 (scalar ECSQ+LUT, no recovery): kept as base for the recovery ablation only. It collapses
  (0.08, 305/320 truncated = non-termination), as the literature predicts at ~1.5 b/w.
- T1 (trellis on MLP + LA qkv): kept. KL 0.303 -> 0.215 with 16 MB *less* storage. It was not evaluated
  alone; its value shows up after recovery (R2 vs R1).
- R1 (T0 + recovery, r12): 0.08 -> 0.53. Recovery is the dominant lever.
- **R2 (T1 + recovery, r16): best build, 0.6312 at 9.97%.** It beats R1 by +9.7 pts at the same size,
  with fewer training steps (176 vs 267). The gain is concentrated in L4/L5.
- R3 (on-policy GKD round on R2): prepared (`scripts/tenpct/gen_onpolicy.py`, `recover.py --init-state`,
  mixed traces), but cancelled at wrap-up before it ran. Not measured.
- Not confirmed on SAMPLE_SEED=1 (the user stopped new jobs). The seed-0 number carries selection bias over 2 recovered arms.

**Best build reproduction (t10_T1_R2):** see `tenpct_submission/README.md`. Artifacts:
`~/cs6013_work/nl/t10_T1_R2/compressed.pt` (838,632,616 B text tower), restored `~/cs6013_work/nl/t10_T1_R2_hf`,
adapter state `~/cs6013_work/tenpct/runs/T1_R2/state.pt`.

**Next steps (not run):**
(1) seed-1 confirmation;
(2) the on-policy round (R3; truncation is still 99/320 vs 27 for bf16);
(3) trellis on the remaining ECSQ tensors (z, out_proj, FA) with tail-biting / L=14;
(4) rebalance rates now that recovery exists. For example, a smaller LoRA rank, since the 20% tier saturated at r8, with the freed bits going to the base.

## 2026-10-02 -- 20% rev-3 result and AIME 2024+2025 cross-check

**20% rev-3** (a/b gate clipping fixed, frequency-aware embedding, MLP/lin-attn rates raised, r8 distill 100 steps):
19.77% base + 0.0352 b/w adapter = **19.99%**. MATH-500 seed 0: **0.8594** (275/320), delta -2.2 vs bf16 0.8812, p=0.31,
truncated 33. L1-5 .857/1.00/.897/.857/.738. Beats rev-1 step 60 (0.8406). Best 20% build; not yet confirmed on seed 1.

**AIME 2024+2025** (60 problems x 4, temperature 1, 32K, thinking on; `--dataset aime`):

| arm | AIME acc | delta | p | truncated |
| --- | ---: | ---: | ---: | ---: |
| bf16 | 0.4333 | -- | -- | 137/240 |
| 20% rev-3 | 0.3875 | -4.6 | 0.13 | 152 |
| 20% rev-1 step 60 | 0.3375 | -9.6 | 0.001 | 149 |
| 10% T1_R2 | 0.0625 | -37.1 | <0.001 | 220 |
| 40% frozen | 0.4208 | -1.2 | 0.66 | 141 |

bf16 truncates 57% of AIME samples at 32K, so absolute AIME accuracy is budget-limited.

## 2026-10-04 -- Track 2: measured linear-layer speedups per tier (A40)

`scripts/track2/` (code_support.py, bench_kernels.py, bench_graph.py). Whole-model linear stack (249 linears,
distinct weights, one CUDA graph), per-token, M=1: bf16 16.46 ms; 40% W8A16 8.23 ms (2.00x);
20% W4A16+Hadamard 5.68 ms (2.90x), +unmerged r8 LoRA 6.95 ms (2.37x; 1.53x at M=8);
10% 2-bit LUT proxy + W4A16 + Hadamard 6.46 ms (2.55x), +r16 LoRA 7.91 ms (2.08x).
Submissions as shipped restore to bf16 (x1.00). Details: docs/report_notes_full.md section 12.

## 2026-11-03 -- Channel-based bit allocation at 40% (no fine-tuning)

Question: GPTQ only minimizes each layer's own unweighted output error. Does giving precision to
channels that matter for math do better at equal size? Scripts: `scripts/experiments/mechinterp/`.
Data: 120+120 bf16 math traces (MetaMathQA train, split A/B) and 120 non-math MMLU-Pro traces
(history, law, philosophy, psychology, biology, health). No AIME or MATH-500 data used for fitting.

Measured per row and column on every decoder linear: activation energy, and the diagonal Fisher of
the final token distribution w.r.t. the weights (labels sampled from the model, so end to end
across layers).

Channels exist structurally: selectivity of MLP neurons in layer L correlates with the
connection-weighted selectivity of neurons in L+1, r = +0.33 to +0.55 (permutation null sd ~0.02),
over 8 sampled layer pairs. Connection strength is from weights only, so this is correlational.

Real builds: frozen nlE2 recipe (GPTQ, write-back, trace calibration) plus per-row step
multipliers, clamped to +-1 bit on a 1/4-bit grid, rate-neutral by high-resolution estimate. Size is
order-0 entropy per row class. KL on 65,504 held-out trace tokens (`scripts/tenpct/kl_eval.py`).

| build | % bf16 | KL | top-1 | KL change |
| --- | ---: | ---: | ---: | ---: |
| none (reproduces frozen 40%: 3,320,941,694 B vs real 3,321,067,504 B) | 39.48% | 0.00122 | .9889 | - |
| fisher, math traces | 39.45% | 0.00081 | .9920 | -34% |
| fisher, non-math traces | 39.45% | 0.00086 | .9912 | -30% |
| flat: no activation or Fisher data, only evens out absolute step sizes | 39.37% | 0.00088 | .9905 | -28% |
| activation only | 39.43% | 0.00097 | .9906 | -20% |
| math selectivity only | 39.41% | 0.00097 | .9907 | -20% |

Reading: the flat control beats activation and selectivity while being smaller, so those two
signals hurt relative to using no signal. Most of the gain comes from replacing row amax/qmax steps
with more even absolute steps. Adjusted to equal size, math Fisher is about 6% below flat and
non-math Fisher about equal to flat, so channel importance adds a small amount on top.
Second-order predictions were unreliable (math Fisher -53% predicted, -34% real; activation -6%
predicted, -20% real). AIME results for fisher and flat are pending; KL is only a proxy.

## 2026-11-03 -- Can the MLP be shrunk to a lower dimension? (`mechinterp/mlp_structure.py`, `mlp_tradeoff.py`)

Idea tested (user's): replace MLP projections with a low-dimensional form, down to a single vector.
Only the MLP is compressed in these arms. KL on 16,376 held-out trace tokens; no GPTQ or rotation.
Rank-k arms keep unquantized factors in the KL but are charged 8-bit factor storage, which favors them.

| replacement | b/w if 8-bit factors | KL (top-1) | plain ECSQ rounding, nearest rate |
| --- | ---: | --- | --- |
| up rank 1 | 0.004 | 11.28 (.025) | n/a |
| gate rank 1 | 0.004 | 7.34 (.060) | n/a |
| down rank 1 | 0.004 | 9.34 (.057) | n/a |
| up rank 256 | 1.02 | 1.79 (.573) | 0.288 at 1.19 b/w |
| up rank 1024 | 4.09 | 0.286 (.832) | 0.0046 at 4.00 b/w |
| all three rank 1024 | 4.09 | 0.737 (.748) | 0.0118 at 4.00 b/w |

Output R^2 on held-out traces, up rank 1 with down refit by least squares: L3 .759, L14 .677, L22 .708,
L31 .938. Rounding up at 3 b/w with refit: .995, .993, .995, .999.

The values do not support it. Sampled layers 3/14/22: 90% of MLP output energy needs 996-1127 of 2560
dimensions, 99% needs about 2100; hidden activations need 2349-3834 of 9216 for 90%, 6755-8052 for 99%.
Nearest-neighbor neuron cosine has median .09-.25 with none above 0.9 in gate or up.
Exception: layer 31, where 3 dimensions hold 50% of output energy and rank 1 with refit reaches R^2 .94.

Neuron removal: bottom 50% of neurons by Fisher hold 22% of predicted damage. Keeping 50%: Fisher plus
refit KL 0.238, random plus refit 0.598, so the importance ranking is real.

Fewer neurons at more bits vs all neurons, equal MLP storage (KL, MLP only):

| b/w over original MLP weights | all neurons | best with fewer neurons |
| --- | ---: | --- |
| ~1.3 | 1.11 (at 1.36) | 0.345 (50% kept, at 1.22) |
| ~1.65 | 0.424 (at 1.70) | 0.234 (60% kept, at 1.61) |
| ~2.0 | 0.211 (at 2.06) | 0.143 (75% kept, at 2.02) |
| ~2.5 | 0.087 | 0.088 (90% kept), tie |
| ~3.2 | 0.034 | 0.052 (90% kept), worse |

So removal can only help below about 2.5 b/w, i.e. the 10% tier's MLP. Not yet compared with the
real 10% pipeline, whose trellis and GPTQ are much better than rounding (T1 whole-model KL 0.215).

## 2026-11-03 -- 3-bit embedding alone on AIME (`scripts/experiments/emb_only_grid.py`)

Only the tied embedding is compressed: per-row midrise grid with exactly 8 levels, MSE-optimal step
(k = 0.61 x row RMS), plain rounding with no GPTQ, no frequency-aware rates and no recovery; relative
error 0.204. Every other tensor is bit-identical to the original.

| arm | AIME 2024+25 (of 240) | delta | p | truncated | finished / correct |
| --- | ---: | ---: | ---: | ---: | --- |
| bf16 | 0.4333 | - | - | 137 | 103 / 103 |
| embedding 3-bit only | 0.3500 | -8.3 pts | 0.005 | 157 | 83 / 81 |

The loss is almost entirely answers failing to finish within 32K tokens, not wrong finished answers.
So uniform plain 3-bit is not free for the embedding on long reasoning, unlike 4-bit on the older
MATH-500 greedy test (0.722 vs 0.724). 4-bit has not been run on AIME.

AIME results for the 40% channel builds (2026-11-04), 240 answers, paired test:

| build | AIME | vs bf16 (0.4333) | vs frozen (0.4208) | truncated |
| --- | ---: | ---: | ---: | ---: |
| fisher, math | 0.4292 | p 1.00 | p 0.83 | 138 |
| flat control | 0.4500 | p 0.56 | p 0.20 | 136 |

Neither is distinguishable from bf16 or the frozen build, as expected for a tier already at parity.

## 2026-11-05 -- CLAQ on real tensors (`scripts/experiments/claq/`)

Source: Wang et al., "CLAQ: Pushing the Limits of Low-Bit Post-Training Quantization for LLMs", arXiv:2405.17233.
The authors' code is not public (github.com/fayuge/CLAQ returns 404), so this is a reimplementation from the
paper. Interpretations are listed in `claq_bench.py`. Results: `~/cs6013_work/claq/`.

Setup: 8 tensors from layers 14, 15 and 30; 624 quantizer runs in 29 minutes. No model forward pass, generation,
KL or AIME. Hessian-weighted error on a held-out Hessian; GPTQ uses a different one. Rates are true sizes:
fixed-length codes, per-column bf16 codebooks, reserved values and position-mask entropy.

Limitation found afterwards: both cached Hessians (`research20/hess`, `hess_eval`, 2026-10-01) come from only
8 x 512 = 4,096 tokens, while real builds and the CLAQ paper use 128 x 2,048 = 262,144. That is rank-deficient for
`down_proj` (9,216 inputs) and thin for the rest, so GPTQ is weaker here than in a real build and the held-out
metric is noisy. Treat every ratio below as provisional until the whole-model build further down.

Reimplementation check: K-means at the same bits beats official-style fixed-rate GPTQ on all 8 tensors
(error 0.28x at 2 bits, 0.38x at 3, 0.62x at 4), which reproduces the paper's ordering.

Against our scalar stage, at the same true size (best of ECSQ+GPTQ, +RHT, +RHT+LUT, geometric mean):
see the table printed by `summarize.py`. Paper's fusion settings lose by 1.6-1.9x; K-means alone by 1.8x at 2
bits, 2.1x at 3 and 3.2x at 4. No CLAQ setting beat that baseline on any tensor. Entropy-coding the K-means
codes does not close the gap (fusion settings still 1.4-1.7x).

Premise check over 200 matrices: at the paper's S=13, 98.6% of columns contain no outlier (outlier rate 7e-6;
kurtosis 3.3-5.8 by class). Top-10% column choice is therefore mostly arbitrary here, and random column choice
is only about 1% worse at 3.24 bits (1.91x vs 1.94x, against ECSQ+GPTQ+RHT).

Column-level steps inside ECSQ (step^2 x d_j constant, capped at +-1 bit; `claq_checks.py`): worse on held-out
data for 14 of 16 tensors at 3.25 b/w, for example `layers.14.mlp.down_proj` 0.51x on the fit Hessian but 1.84x
on the held-out one. This fit/held-out gap may come from the 4,096-token Hessians rather than the method, so it
does not show the idea fails with real calibration. Exceptions: `layers.30.mlp.down_proj` 0.75x and
`layers.31.mlp.down_proj` 0.52x. With RHT only 5% is left on layer 30; layer 31 was not measured with RHT.

Not a verdict on CLAQ: a whole-model build is the actual test.

**Whole-model build (`build_claq.py`), 2026-11-05.** Same 128 x 2048 calibration tokens, layer order and write-back
as the 20% tier; every decoder linear gets the same bytes as in e20_r3 (19.77%, no adapter); embedding and
in_proj_a/b unchanged. CLAQ settings: 0.13 b/w outliers (Setting 2), S=13, B={b, b+1} with the fraction filling each
tensor's budget (mean 19% of columns at the higher width). KL on 65,504 held-out trace tokens:

| build | % bf16 | KL | top-1 | AIME |
| --- | ---: | ---: | ---: | ---: |
| e20_r3 (existing) | 19.77% | 0.02700 | .9404 | 0.3667 (156 truncated) |
| control through `build_claq.py` | 19.77% | 0.02702 | .9410 | not run |
| CLAQ | 19.77% | 0.03986 | .9327 | 0.2917 (174 truncated) |

The control reproduces e20_r3 (876 bytes apart, KL 0.02702 vs 0.02700), so the comparison is sound. CLAQ's KL is 48%
higher at equal size, a smaller gap than the 1.9x tensor-level error suggested. If its codes were also
entropy-coded, the same CLAQ model would be 19.17% (50 MB smaller); no build was made that spends those bytes.

AIME 2024+2025 (240 answers, paired): CLAQ 0.2917 vs 0.3667, -4.5 problems, p=0.002. Verdict: CLAQ is worse on
this model at the 20% size, on both KL and AIME. Not pursued further. (Reference: e20_r3 base vs bf16 -4.0
problems, p=0.013; the r8 adapter brings it to 0.3875, p=0.13.)

Baseline provenance (checked 2026-11-05): all 1,224 tensors of `e20_r3/compressed.pt` are bit-identical to the
submitted `hf_upload/24B4238-Midsem-Compression20-Submission01/compressed.pt`; the submission only adds 992
int8 LoRA tensors (rank 8, alpha 16 as stored). Decoded `e20_r3` codes equal `e20_r3_hf` weights exactly on three
sampled tensors. So the AIME baseline is the submitted 20% model without its adapter. The GRPO run
(`grpo_adapter`, `sub20_grpo_merged`) was on the September 16.9% build and is unrelated.

CLAQ + adapter: the frozen 20% `distill_lora` and `_q8` run unchanged on the CLAQ build (`adapter_claq.py`),
merged as the decompressor does. Jobs: training 374942, AIME 374943.

Correction: 374942 was cancelled. The submitted adapter (`distill/r8rev3/state.pt`, job 326963) was trained with
`scripts/distill_lora.py --rank 8 --alpha 16 --lr 2e-4 --max-steps 100`, seed 0, on `e20_r3_hf`; the stored payload
says alpha 16. The frozen Week08 20% `compression/distill.py` instead has ALPHA = 32 (its comment says "settings of
the evaluated build"), and shuffles the traces differently. Rerunning that frozen code would therefore not reproduce
the submitted adapter exactly. The frozen folder is left unchanged. The CLAQ adapter now uses the submitted run's
exact command (job 374958, out `distill/claq_r8`, merged `nl/claq20_claq_claq_r8_hf`; AIME 374959).

CLAQ + r8 adapter result (AIME 2024+2025, 240 answers, paired): 0.3500 vs the submitted 20% model's 0.3875,
-2.2 problems, p=0.14, truncated 158/240 vs 152. The adapter narrows CLAQ's gap from -4.5 to -2.2 problems, but CLAQ
is still lower at equal size on both KL and AIME, so there is no reason to switch. CLAQ closed.

## 2026-11-05 -- OnQ / Dynamic KL on the 10% tier (`scripts/experiments/onq/`)

Source: Zheng et al., "Right On Q: Recovering Reasoning under Quantization via Self-Generated Trajectories",
arXiv:2610.29378; code github.com/Boyuannz/onq (Apache-2.0). `chunk_dkl` in `scripts/tenpct/recover.py` follows
their `union_kl.py`: per candidate a p log(p/q) + (1-a) q log(q/p), a = stop_grad(p/(p+q)), candidates = teacher
top-20 + student top-20 + one bucket, teacher smoothing 1e-8. With this a, the value equals Jeffreys divergence
on the categories; only the gradient differs from it. Tests: `test_dkl.py`.

Arms, all from the frozen T1_R2 adapter, seed 2, 100 steps x 16, lr 5e-5 / gain 1.7e-4 / free 1.7e-5:
on-policy forward KL, on-policy Dynamic KL, fixed-response Dynamic KL. On-policy text: 1,500 rollouts of the
frozen student at temperature 1, 8,192 tokens max, on MATH train Level 4-5. MATH test and AIME are not used in
training.

Differs from OnQ: the codes stay frozen and only the adapter trains (OnQ trains latent weights with STE), one
round of rollouts rather than fresh rollouts at every step, and no block-wise calibration stage.

Results so far (2026-11-05):
- Rollouts: 1,500 on MATH train Level 4-5, only 305 (20%) finished within 8,192 tokens; 11.2M tokens.
- Fixed-response Dynamic KL (`OQ_dkl_fix`, 9.97% size unchanged): KL 0.1301 vs T1_R2 0.1266; AIME 0.0833 vs
  0.0625, +1.2 problems, p=0.18 (not significant); truncated 211/240 vs 220.
- On-policy forward KL (`OQ_fkl_onp`): KL 0.1251; AIME 0.0208, -2.5 problems vs T1_R2, p=0.063; truncated 227/240.
- On-policy Dynamic KL (`OQ_dkl_onp`): KL 0.1261; AIME 0.0458, -1.0 problems vs T1_R2, p=0.63; truncated 227/240.
  Against on-policy forward KL: +1.5 problems, p=0.12 (same direction as the paper, not significant).

Verdict: no arm beats the frozen 10% submission significantly; the frozen T1_R2 stays. One round of on-policy
rollouts made AIME worse, not better. Likely reasons (untested): only 20% of rollouts finished, so training was
mostly on long, looping, truncated text from hard problems, and the rollouts were never refreshed, unlike OnQ's fresh
batch each step; only the adapter trains, not the weights. Dynamic KL did slightly better than forward KL in both
settings, but neither difference is significant.

## 2026-11-06 -- Why AIME answers hit the 32,768-token limit (`scripts/experiments/truncation/`)

Our sampling (temperature 1, top_p 1, no presence penalty), not the grader's. Classes (`analyze_truncation.py`):

| model | cut off | answer cut after </think> | verbatim loop | line-level loop | no repetition |
| --- | ---: | ---: | ---: | ---: | ---: |
| bf16 | 137 | 7 | 0 | 0 | 130 |
| 40% (c40) | 141 | 5 | 0 | 0 | 136 |
| 20% submitted (e20_r3_r8) | 152 | 5 | 0 | 0 | 147 |
| CLAQ no adapter | 174 | 4 | 13 | 1 | 156 |
| 10% submitted (T1_R2) | 220 | 9 | 1 | 0 | 210 |
| on-policy forward KL (10%) | 227 | 14 | 33 | 1 | 179 |
| on-policy Dynamic KL (10%) | 227 | 2 | 37 | 0 | 188 |

Loops are rare except in damaged models; the on-policy arms' tails reach 24.8 hedges ("Wait", "Actually", ...)
per 1,000 characters against about 3.3 for the others, which explains their AIME drop.

27 of 60 problems are never solved by bf16, and all 108 of its samples on them are cut off. `had_answer.py` checks
whether a cut-off answer had already written the correct number ("= N", "is N", or N ending a line), with 20 decoy
numbers per answer to estimate spurious hits (2-4%). Estimated real hits:

| model | cut off on problems bf16 solves | ...had the answer | cut off on problems bf16 never solves | ...had the answer |
| --- | ---: | ---: | ---: | ---: |
| bf16 | 29 | 22 | 108 | 35 |
| 40% | 33 | 27 | 108 | 37 |
| 20% submitted | 46 | 35 | 106 | 23 |
| CLAQ + r8 | 51 | 39 | 107 | 26 |
| 10% submitted | 114 | 18 | 106 | 5 |

Spot check of 8 bf16 cases: 7 genuinely reached the final answer and then kept checking ("Is it that simple? Let's
double check"); 1 was a false hit (104 inside 104*sqrt(3)). So the main cause at 40% and 20% is not looping but
failing to commit: the model reaches the answer and keeps verifying until the limit. The 10% model mostly has not
reached the answer.

Caveat for any fix: logit distillation from the bf16 model cannot teach stopping earlier, because the teacher
itself predicts "keep checking" at those points. Shortening needs hard-label training on shortened traces, a teacher
that is itself concise, or RL with a length term.

## 2026-11-06 -- Concise-reasoning adapters on all three tiers (`scripts/concise/`)

Motivation: the cut-off analysis above. Requested by the user for all three tiers, including 40% (this adds a
rank-8 int8 adapter there, about 0.035 b/w).

1. `gen_traces.py`: bf16 on MATH train Level 4-5 (3,992 problems with a boxed reference), one sample each, with
   the grader's exact prompt and sampling (`grader_settings.py`, checked against
   `CS6013Fall_ProjectEval/configs/eval_config.yaml`), 12,288-token cap. MATH test and AIME are not used.
2. `build_trimmed.py`: keep correct finished traces; cut the thinking at the end of the line where the final
   answer is first stated (guards: not in the first 15%; one-character answers need "answer"/"boxed"); keep the
   model's own `</think>` + written answer.
3. `run_train.sbatch`: cross-entropy on those sequences, no teacher (logit KD from bf16 would restore the
   re-checking). 40%: fresh r8/alpha 16 adapter, lr 1e-4. 20%: start from the submitted r8rev3 adapter, lr 5e-5.
   10%: start from T1_R2 (recover.py, gains + free params), lr 2.5e-5. 60 steps x 16 sequences each.
4. AIME with `--protocol grader` (new in `evaluate_math500_vllm.py`), against grader-protocol baselines for bf16,
   40%, 20% and 10% (`g_*` result files).

Trimming: 2,777 correct finished traces, 2,582 trimmed; median thinking kept 33% (p25 0.23, p75 0.48); completion
4,985 -> 2,151 tokens on average. Spot checks: cuts land right after the answer, before "Let's double check" /
"Alternative method"; one premature cut seen (after the first of two candidate values, which was the right one).

KL vs bf16 (65k tokens): concise40 0.0153, concise20 0.0313 (e20_r3 without adapter 0.0270), concise10 0.1379
(T1_R2 0.1266). Training on bf16's own shortened text moves the model slightly away from bf16's distribution.

Grader-protocol AIME (240 answers; paired sign-flip test per problem, `compare_vllm_arms.py`):

| model | acc | change vs same-tier baseline | cut off at 32,000 | cut-off change | tokens/answer |
|---|---:|---|---:|---|---:|
| bf16 | 0.658 | | 77 | | 21,856 |
| 40% submitted | 0.667 | | 78 | | 21,575 |
| concise40 | 0.704 | +2.2 problems, p=0.33 | 51 | -27 (15 problems down, 1 up), p=0.0003 | 16,590 |
| 20% submitted | 0.567 | | 97 | | 23,171 |
| concise20 | 0.600 | +2.0 problems, p=0.30 | 69 | -28 (19 down, 2 up), p=0.0003 | 18,926 |
| 10% submitted | 0.129 | | 197 | | |
| concise10 | pending | | | | |

The grader protocol itself already changes the picture: bf16 is 0.658 with 77 cut off, against 0.433 with 137 cut
off under our earlier protocol (top_p 1.0, no top_k, no presence penalty, different prompt). Earlier absolute
AIME numbers in this log are therefore not leaderboard-comparable; relative comparisons were all within one protocol.

Concise training reliably shortens the reasoning (cut-offs down about 30%, significant at both tiers) and both
accuracy changes are positive, but neither accuracy gain is significant on 60 problems.

### HMMT February 2025 as a second eval set (added 2026-11-06)

`--dataset hmmt` (MathArena/hmmt_feb_2025, 30 problems x 4 samples, evaluation only). Answers are expressions, so
HMMT is graded with the course grader's own `normalize_answer` + math_verify `answers_match`, copied into
`grader_settings.py`. `test_grader_match.py`: our old `answers_equivalent` rejected 7 of 13 equivalent forms
(9/sqrt23, (pi-2)/pi, reordered root pairs, 26!*2^25, sqrt(570)/12, sqrt640); the copied grader accepts all 13
and rejects the wrong one. `\frac{-1\pm\sqrt{17}}{2}` for a two-root answer is rejected by both.
Results file: `evaluation/results/vllm/hmmt25_g_<tag>_t1x4.json`.

## 2026-11-07 -- Candidate teachers for the 20% tier: Qwen3.5-9B and Qwen3.5-27B (grader protocol)

Same limits as every `g_*` run (grader prompt and sampling, 32,000 new tokens, 4 samples). 27B in bf16 on 2 x A40
(`TP=2`, new `--tensor-parallel-size`; the wrapper's tokenizer now follows `TOKENIZER`). Tokenizer, vocab
(248,320) and chat template are byte-identical across 4B / 9B / 27B, so token-level KD is possible with either.
Submit script: `scripts/concise/submit_teachers.sh`.

| model | AIME avg solved /60 | solved >=1 | cut /240 | HMMT avg solved /30 | solved >=1 | cut /120 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3.5-27B | 47.5 | 54 | 50 | 20.8 | 24 | 37 |
| Qwen3.5-9B | 40.2 | 48 | 80 | 13.5 | 19 | 66 |
| Qwen3.5-4B bf16 | 39.5 | 48 | 77 | 15.5 | 22 | 54 |
| 20% submitted | 34.0 | 40 | 97 | 11.8 | 17 | 68 |
| 10% submitted | 7.8 | 10 | 197 | 2.2 | 3 | 105 |

Paired vs 4B bf16: 27B +8.0 AIME problems (p=0.0002), +5.2 HMMT (p=0.0003); 9B +0.8 AIME (p=0.75), -2.0 HMMT
(p=0.25). On the 12 AIME problems the 4B never solves, the 27B solves 7 at least once and the 9B 2. Under these
limits the 9B is not a stronger maths model than the 4B; the 27B clearly is. Runtimes: 9B AIME 3h38, HMMT 2h21;
27B AIME 5h39, HMMT 3h38.

## 2026-11-07 -- Byte budget per layer of the 10% and 20% builds (`scripts/layer_budget.py`)

Every stored tensor (codes, scales, LUTs, trellis tables, adapter) attributed to its original weight; counts from
the bf16 safetensors headers without the MTP head (`mtp.*`, 120.6M params, not stored or graded).

| | 10% `t10_T1_R2` | 20% base `e20_r3` |
|---|---|---|
| total | 838.6 MB (9.97%) | 1,662.9 MB (19.77%) |
| layers 0-1 | 30.2 MB each, 2.14 b/w | 54.2 MB, 3.84 b/w |
| linear-attention layers | 23.6 MB, 1.67 b/w | 47.2 MB, 3.34 b/w |
| full-attention layers | 24.0 MB, 1.78 b/w | 45.9 MB, 3.42 b/w |
| tied embedding | 66.7 MB, 0.84 b/w | 149.0 MB, 1.88 b/w |
| MLP gate/up/down | 153 MB each, 1.62 b/w (55% of bytes) | 311/311/320 MB, 3.29/3.29/3.39 b/w |

The 10% budget is nearly flat across layers. Holding the 20% build's ~3.3 b/w per kept weight inside 838 MB would
mean dropping about half of all block weights, so pruning has to be combined with lower rates.

## 2026-11-07 -- Curriculum pool for 27B teacher traces (`scripts/curriculum/build_pool.py`)

Sources: MATH *train* Level 5, Omni-MATH (answers <= 40 chars), AIME 1983-2022. Dev: AIME 2023 (29 problems).
Test sets (AIME 2024, AIME 2025, HMMT Feb 2025) and AIME 2024 are never used. Decontamination: drop a problem
sharing a 13-word shingle with any test/dev problem, ignoring boilerplate shingles found in >= 5 candidates.
The first version (10-word shingles, no boilerplate rule) dropped half of old AIME on phrases like "where m and n
are relatively prime positive integers. Find m+n". The remaining 47 drops are still mostly such phrases (kept
conservative).

| bucket | problems | sources |
|---|---:|---|
| easy | 3,147 | MATH-L5 2,280, Omni-MATH (<= 3.5) 867 |
| medium | 2,321 | AIME #1-5 216, Omni-MATH (4-5.5) 2,105 |
| hard | 1,324 | AIME #6-15 392, Omni-MATH (>= 6) 932 |

294 exact duplicates dropped (mostly AIME problems also in Omni-MATH). Teacher traces: Qwen3.5-27B, grader prompt
and sampling, 1 sample, 20,000 new tokens, on medium + hard + 800 random easy, graded with the TA matcher
(`scripts/curriculum/gen_pool.py`, jobs 377598/377599, 2 x L40 each).

## 2026-11-07 -- 10% tier: MLP neuron pruning mixed with higher-rate trellis (in progress)

User's idea: at 1.6 b/w each layer has too little capacity; keep fewer neurons at more bits. Implemented behind
env flags in `tenpct_submission/compression/quantize.py` (defaults reproduce T1):
kept neurons = gate/up rows and down columns; down refit by least squares on kept activations
(W_d' = W_d H[:,S] H[S,S]^-1); kept weights quantized with BlockLDLQ + trellis at k/2 b/w; pruned neurons restored
as zeros (`dequantize.py`), keep mask 1.15 KB per layer. Equal-cost menu (kept fraction x rate = 1.5 b/w over the
original MLP): 100% @ 1.5, 75% @ 2.0, 60% @ 2.5, 50% @ 3.0. Layers 0-1 are not pruned.
Each build now prints the relative MLP output error per layer (`[mlperr]`, 4 calibration sequences); with an
equal-cost menu, choosing the per-layer argmin (`scripts/prune/make_plan.py`) is optimal under additive damage.

Neuron rankings compared: `act` (E[a^2] x ||W_down col||^2, local, Wanda-like); attribution patching (Nanda 2023,
EAP arXiv:2310.10348): first-order effect of zero-ablating each neuron on the CE of correct bf16 traces,
`scripts/prune/neuron_attrib.py`; earlier Fisher (`mechinterp/fisher.pt`).

Builds: t10_P75_act, t10_P60_act, t10_P50_act, t10_T1_rerun (no pruning, for per-layer errors).
Gate: pre-recovery KL vs T1 trellis 0.215 (`scripts/tenpct/kl_eval.py`, 65,504 tokens).
Note: `sbatch --export` splits on commas, so CS6013_TRELLIS must be exported in the shell, not in --export.

Results (pre-recovery, KL on 65,504 held-out trace tokens; sizes before the ~39 MB adapter):

| build | MLP neurons kept | trellis on kept | size | KL | top-1 |
|---|---:|---|---:|---:|---:|
| t10_T1_trellis (submitted base) | 100% | 1.5 (3/2) | 799.8 MB | 0.2152 | .858 |
| t10_T1_rerun (new code, pruning off) | 100% | 1.5 | - | 0.2131 | .859 |
| t10_P75_act | 75% (6912) | 2.0 (4/2) | 798.6 MB | **0.1952** | .867 |
| t10_P60_act | 60% (5504) | 2.5 (5/2) | - | 0.2199 | .860 |
| t10_P50_act | 50% (4608) | 3.0 (6/2) | - | 0.2613 | .848 |

Per-layer relative MLP output error (layers 2-19 mean): all 0.121, 75% 0.100, 60% 0.108, 50% 0.124; in layers 26-31
the local optimum moves to 50-60% (L31: all .028, 75% .017, 60% .011, 50% .008). But end to end 60% and 50% are
worse than their local errors suggest, so the local measure is biased toward pruning (refit on the same calibration
data, no compounding). Kept-set overlap between rankings at 60%: act/attr 84-87%, attr/attr_sq 89-95%,
attr/Fisher 83-89%. Locally, attribution ranking is slightly worse than act (60%: 0.113 vs 0.107, layers 2-17).
Running: t10_P86_act (86% @ 1.75, k7/V4), t10_P75_attr, t10_P75late60_act (75%, 60% in layers 26-31), and
recovery of t10_P75_act (T1_R2 recipe) -> t10_P75_R.

More pre-recovery results (2026-11-07 evening):

| build | KL | top-1 |
|---|---:|---:|
| t10_P86_act (86% @ 1.75, k7/V4) | 0.2035 | .864 |
| t10_P60_attr (60%, attribution ranking) | 0.2147 | .862 (act ranking: 0.2199) |
| t10_P75late60_act (75%, 60% in layers 26-31) | 0.1909 | .867 |
| t10_P75_attr (75%, attribution ranking) | **0.1900** | .871 (act ranking: 0.1952) |

Attribution patching beats the local act score end to end at both 60% and 75% (it is worse on the local MLP error),
and going to 60% in the last layers helps. Running: t10_P75late60_attr and t10_P75late60from20_attr (job 377752),
1,600-trace attribution on A100 (377751; the A40 run OOMed at 4096 tokens), recovery of t10_P75_act (377678).
27B traces: queue workers on 3 dgx jobs (9 x A100) + 1 l40 job (2 x TP2); 9/30 chunks done at 20:39,
~85% correct. Student (20%) profiling: 377626.

### Recovery and AIME/HMMT (2026-11-08)

Recovery = T1_R2 recipe (rank-16 int8 LoRA + gains, forward KL on 5,395 bf16 traces, 100 min).

| model | size | KL | AIME acc (avg solved /60) | AIME cut /240 | HMMT acc | HMMT cut /120 |
|---|---:|---:|---:|---:|---:|---:|
| t10_T1_R2 (submitted) | 9.97% | 0.1266 | 0.129 (7.8) | 197 | 0.075 | 105 |
| concise10 | - | - | 0.117 (7.0) | 143 | 0.067 | 72 |
| t10_P75_R (75% kept, act) | 9.96% | 0.1214 | **0.175 (10.5)** | 180 | 0.092 | 88 |
| t10_L60A_R (75%/late 60%, attribution 240 traces) | 9.95% | 0.1217 | pending | | | |
| t10_L60B_R (75%/late 60%, attribution 1,600 traces) | 9.95% | **0.1188** | pending | | | |

P75_R vs submitted: AIME +2.8 problems (p=0.083), HMMT +0.5 (p=0.81); vs concise10 AIME +3.5 (p=0.024).
Pre-recovery: t10_P75late60_attrbig 0.1872 (1,600-trace attribution beats 240-trace 0.1887).
27B teacher pool traces: 4,445, 2,043 correct (MATH-L5 81%, AIME 1-5 81%, AIME 6-15 54%, Omni 4-5.5 44%,
Omni >= 6 11%), median correct completion 12.2k tokens. Curriculum runs: `trim` (answer-trimmed, max 16k, dgx) and
`full` (untrimmed, max 12,288, a40), both from the concise20 adapter.

### Nov 9: L60B_R and curriculum results (grader protocol, 4 samples)

10%: L60B_R (attrib_big ranking + 60% keep in layers 26-31, KL 0.1188, the lowest so far) does not beat P75_R on
the benchmarks. AIME 0.113 (-1.0 problems vs submitted c10, p=0.63; truncated 194/240), HMMT 0.100 (+0.8, p=0.50).
P75_R stays the 10% pick (AIME 0.175, HMMT 0.092). Lower KL again failed to predict accuracy.

Truncated P75_R AIME samples (180): only 10 loop (a 12-gram repeated 5+ times in the last 6k characters), and only 26
contain the gold answer in the first 80% of the text. The 10% model is not over-checking a found answer, so
"stop earlier" methods (trimming, direction edits) are not the lever there; concise10 confirmed this (fewer
truncations, no accuracy gain). Next: longer recovery (400 min vs 100), with and without the 27B traces
(P75_R400, P75_R400X, L60B_R400; jobs 379041/379042).

20% curriculum (from the concise20 adapter, CE on correct 27B traces, staged by the 20% student's pass rate):
| run | stage | AIME | vs concise20 | trunc | HMMT | vs concise20 |
| full (max 12,288) | 1 (907 traces, 56 steps) | 0.583 | -1.0, p=0.71 | 94 | 0.392 | -1.0, p=0.51 |
| full | 2 (+74 traces, 4 steps) | 0.6125 | +0.8, p=0.78 | 86 | 0.433 | +0.2, p=1.0 |
| trim (16k, cut at first answer statement) | 1 (1,262) | 0.513 | -5.2, p=0.009 | 77 | 0.342 | -2.5, p=0.05 |
| trim | 2 (294) | 0.488 | -6.8, p=0.002 | 65 | 0.300 | -3.8, p=0.01 |
Trimming the teacher's traces teaches early stopping, not better reasoning: accuracy falls with truncation, and gets
worse with each stage, so the trim run is dropped. The full run has almost no hard data (stage 3: 21 traces; 1,041
correct teacher traces were longer than 12,288 tokens) and is level with concise20.

Packaging (staged under 24B4238/_next/, not yet a week folder):
- 20%: frozen Week08 code with distill.py rewritten as staged training that reproduces the evaluated chain
  (KL r8 alpha 16 lr 2e-4 100 steps, then concise CE lr 5e-5 60 steps, then optional curriculum stages 1-2), fixing
  the frozen ALPHA = 32 mismatch. Bundles concise_traces.pt and curriculum_stage{1,2}.pt. Check: scripts/pack20.py
  (job 379043).
- 10%: frozen Week08 code plus the pruning path from tenpct_submission, with keep 0.75 / k 4 / act score as defaults
  and recovery STEPS = 177 (P75_R). Bundled calib_tokens.bin equals the first 262,144 tokens of
  calib/thinking_traces.pt used for the P75 build. Check: end-to-end compress (job 379045).

Nov 9 evening. 20% stage 3 (full): AIME 0.592 (-0.5 vs concise20), HMMT 0.417 (-0.2); trim stage 3: AIME 0.471
(p=0.001), HMMT 0.300. No curriculum stage beats concise20 and the full runs truncate more (86-96 vs 69), so the 20%
pick is concise20 and the package has CURRICULUM = False.
Package checks: 20% pack (concise20 state into e20_r3 with the package's adapter.py) is 19.99%, KL 0.03133 (evaluated
0.0313); 24 of 723 tensors differ from the merge-script restore by at most 3.7e-3 relative (bf16 merge order).
10%: the package decompressor reproduces the evaluated P75_R restore bit for bit (723/723 tensors); a from-scratch
compress.py run gives 9.96% and KL 0.1243 (evaluated P75_R 0.1214; GPU nondeterminism in GPTQ/recovery).
Longer 10% recovery (400 min): KL P75_R400 0.1090 (705 steps), P75_R400X (+27B traces) 0.1085 (630 steps),
L60B_R400 0.1068 (706 steps), vs 0.1214 / 0.1188 at 100 min. AIME/HMMT jobs 379603-379608.

### Nov 9: PV-style rounds for 10% (PV-Tuning, Malinovskii et al. arXiv:2405.14852, adapted)
Continuous step: full-weight KL distillation of the restored P75_R (quantized weights + merged adapter), every
decoder-layer parameter trainable, FSDP2 over 4 GPUs (fp32 master + AdamW sharded, bf16 compute), 400 steps x 16
sequences of the bf16 MetaMathQA-train traces (scripts/pv/ft_full.py). Discrete step: fresh GPTQ/LDLQ trellis
quantization of the trained weights with the P75 settings (staged package quantizer), then the usual recovery at
100 and 400 min (scripts/pv/run_pv.sh). Differs from PV-Tuning's V-step, which moves a trust-region subset of
codes; here the projection is a Hessian-weighted re-quantization from a point that already lies on the codes.
Arms: PV1a lr 1e-5 (dgx, 379632), PV1b lr 3e-6 (l40, 379633). Also: layer-drop scan (379622), 20% 600-step KL
recovery + concise (379616).

Layer-drop scan (bf16, KL on 32k held-out trace tokens, scripts/prune/layer_drop_scan.py, job 379622):
single-layer drop KL ranges 0.034 (L25) to 0.15 (L14) in the middle, 0.97 for L31 and 7.9 for L0. Greedy
multi-drops: 2 layers [25, 28] 0.078, 3 layers 0.130, 4 layers 0.166, 6 layers 0.302. Each dropped layer frees
~3% of decoder bytes, i.e. about +0.05 b/w for the rest. Between our 10% (1.6 b/w, pre-recovery KL ~0.2) and 20%
(3.2 b/w, ~0.027) builds, KL falls ~0.11 per b/w, so one dropped layer buys roughly 0.005-0.01 KL back and costs
>= 0.034. Depth pruning is not worth it at 10%; not pursued.

### Nov 9: 10% from the 20% model ("work backwards", user's direction)
KL-knapsack allocation (scripts/prune/option_kl.py idea) dropped before running; its builds (379636) cancelled.
The quantizer keeps an unused per-layer rate override (plan "keep" = all neurons + "k", or "qkv_k").
Start = concise20 restored by the 20% package (pkg/c20_concise20_hf; fp32 A_log/norm kept), recovery teacher bf16:
- F20A (379639): P75 10% recipe directly on concise20, recovery 100 and 400 min.
- F20B (379640): concise20 -> ~14% (MLP 75% @ 3.0 b/w, qkv 2.5, ECSQ rates x1.4) + 100-min recovery -> P75 recipe,
  recovery 100 and 400 min (gradual compression with recovery between steps; Zhu & Gupta 2017, teacher-assistant
  distillation arXiv:1902.03393).
Compare with P75_R / P75_R400 (same recipe from bf16).

Nov 9 19:15. 400-min recovery AIME (grader, 4 samples): P75_R400X (bf16 + 27B traces, 630 steps) 0.2375, +3.8
problems vs P75_R (p=0.021), +6.5 vs submitted c10 (p=0.001), truncated 172/240 -> new best 10%. L60B_R400 (KL
0.1068, the lowest) 0.121, -3.2 vs P75_R (p=0.095), truncated 200: the attribution/late-60 pruning loses on AIME
again despite lower KL; dropped. Next: continue R400X 215 min from its state at half the peak lr, with 4096 and
8192-token windows (R400Xc, R400Xc8k, job 379688); PV1a/PV1b resubmitted to start from P75_R400X.
P75_R400 (bf16 traces only, 705 steps): AIME 0.2083, +2.0 vs P75_R (p=0.17), +4.8 vs c10 (p=0.03), truncated 173.

### Nov 10 morning: overnight 10% results (vs P75_R400X: AIME 0.2375, HMMT 0.117)
| model | KL | AIME | vs R400X | HMMT |
| R400Xc (R400X + 215 min, 4k windows) | 0.1062 | 0.204 | -2.0, p=0.12 | 0.117 |
| R400Xc8k (+215 min, 8k windows) | 0.1068 | 0.2125 | -1.5, p=0.24 | 0.150 (+1.0, p=0.49) |
| PV1b_R (full-weight FT lr 3e-6 -> requant -> 100-min recovery) | 0.1171 | 0.175 | -3.8, p=0.008 | 0.092 |
| F20A_R (P75 recipe on concise20, 100 min) | 0.1364 | 0.133 | -6.2, p<0.001 | 0.067 |
| F20A_R400 | 0.1219 | 0.1625 | -4.5, p=0.002 | 0.092 |
| F20B_R (20% -> 13.7% -> 10%, 100 min) | 0.1656 | 0.050 | -11.2 | 0.050 |
| F20B_R400 | 0.1482 | 0.083 | -9.2 | pending |
- Continuing R400X's recovery saturates (KL 0.1085 -> 0.106) with no benchmark gain; R400X stays best.
- PV-style round: continuous FT moved KL 0.1085 -> 0.1032, re-quantization lost it (0.158 before recovery vs
  0.195 for P75 from bf16), recovered to 0.117 (100 min) / 0.109 (400 min), AIME worse. The re-projection does not
  keep the trained change. PV1a (lr 1e-5) crashed: NCCL barrier timeout while rank 0 wrote the checkpoint (fixed:
  2 h process-group timeout).
- From the 20% model: worse at every point (double quantization: 0.216 pre-recovery vs 0.195 from bf16), and the
  gradual path is worst (two quantization steps). Not pursued.
- Size headroom: the grader divides by 8.0585 GiB (8,652.7 MB), not our 8,411.5 MB text-tower bytes, so the 10%
  limit is 865.3 MB (P75 builds 837.4 MB, +27.9 MB free) and 20% is 1,730.5 MB (concise20 1,681.4 MB, +49.1 MB).
  Next: rank-24 adapter with the R400X recipe, 400 and 600 min (job above).
20%: r20long (600-step KL recovery) KL 0.0172 (submitted adapter 100 steps: see above), + concise CE 0.0267 (concise20
0.0313); AIME/HMMT running.

### Nov 11: adapter-rank results and confirmation runs
Sizes by the grader's measure (bytes / 2^30 / 8.0585): rank-24 10% builds 853,617,580 B = 9.87%; rank-16 20% build
1,697,679,268 B = 19.62%.
10% (AIME / HMMT, 4 samples): P75_R400X 0.2375 / 0.117; R24X400 0.2167 / 0.133; R24X600 (KL 0.1033) 0.2167 / 0.125;
R24A400 (all 27B traces, KL 0.1060) 0.2292 / 0.100; R400Xc8k 0.2125 / 0.150; PV1b_R400 HMMT 0.083. No difference
vs R400X reaches p < 0.39: a plateau, and R400X's 0.2375 is the maximum of several noisy arms.
20% (AIME / HMMT): concise20 0.600 / 0.425; concise20long (600-step KL + concise) 0.6167 / 0.475; concise20r16 (rank
16) 0.5875 / 0.5167 (+2.8 HMMT, p=0.053; truncated 61, 41); r20long_kl 0.5833 / 0.350; r20r16_kl 0.6125 / 0.400;
bf16 0.6583 / 0.5167. The concise stage matters more on HMMT than the extra KL steps.
Confirmation: seed 1, 8 samples per problem, tag g_conf_*, on R400X, R24X600, R24A400, R400Xc8k, concise20,
concise20long, concise20r16, bf16. Fresh seed so the pick is not made on the data that shortlisted it.

### Nov 11: 10% from the 40% checkpoint, and 50% / 60% pruning through recovery
All with the R400X recipe (rank 16, 400 min, bf16 + 27B traces, seed 1), AIME + HMMT in the same job:
- F40_R400X: P75 settings applied to the submitted 40% model (w07_c40_sub01_hf) instead of bf16.
- P50_R400X, P60_R400X: uniform 50% @ 3.0 b/w and 60% @ 2.5 b/w. Until now these were judged only on pre-recovery
  KL (0.2613, 0.2199 vs 0.1952 for 75%), never after recovery.
Compare with P75_R400X (AIME 14.25/60, HMMT 3.5/30). bf16 confirmation moved to interactive at 4 samples, seed 1.

### Nov 11 evening: confirmation (seed 1, 8 samples; bf16 4 samples) and pooled with seed 0 (4 samples)
| model | AIME conf | HMMT conf | AIME pooled | HMMT pooled | total /90 |
| 10% P75_R400X | 13.00 | 3.25 | 13.42 | 3.33 | 16.75 |
| 10% R24X600 (rank 24, 9.87%) | 14.12 | 3.50 | 13.75 | 3.58 | 17.33 |
| 10% R24A400 | 12.00 | 3.38 | 12.58 | 3.25 | 15.83 |
| 10% R400Xc8k | 12.62 | 3.62 | 12.67 | 3.92 | 16.58 |
| 20% concise20 | 36.12 | 13.75 | 36.08 | 13.42 | 49.50 |
| 20% concise20long | 36.88 | 14.00 | 36.92 | 14.08 | 51.00 |
| 20% concise20r16 | 35.88 | 14.00 | 35.67 | 14.50 | 50.17 |
| bf16 | 37.50 | 15.00 | 38.50 | 15.25 | 53.75 |
No confirmation difference is significant (all p > 0.27). R400X's seed-0 lead does not repeat (14.25 -> 13.00): the
10% finalists are tied at ~13-14 AIME. 20% pick: concise20long (best pooled total, same rank-8 size 19.43% as
concise20, 2.75 problems /90 below bf16). The 20% package now trains its KL stage for 600 steps (was 100).
Recovered P50_R400X KL 0.1415, P60_R400X 0.1229 (P75_R400X 0.1085); F40 pre-recovery KL 0.1963 (P75 from bf16 0.1952).

### Nov 11: greedy-decoding evals (user request)
`evaluate_math500_vllm.py --greedy`: temperature 0, 1 sample, with the grader's prompt, 32,000-token limit and presence
penalty 1.5 kept (top-p/top-k dropped). The grader protocol now also covers MATH-500 (same stratified draw, grader
prompt, grader's math_verify matcher). Tags gr_*.
- AIME + HMMT (job 381921, dgx 4 GPUs): bf16, concise20long, concise20r16, concise20, cur20_full_s2, r20r16_kl,
  c20 (submitted 20%).
- MATH-500, all 500 problems (job 381922, l40 4 GPUs): bf16, concise20long, concise20r16, concise20.

### Nov 11 evening: 10% adapter soup and recovery on long bf16 self-traces
- Soup (scripts/tenpct/soup.py; uniform model soup, Wortsman et al. arXiv:2203.05482): mean effective weight of the
  four tied finalists (P75_R400X, R24X600, R24A400, R400Xc8k; same P75_act base), gains averaged, remainder
  truncated by SVD to rank 16 (SOUP16, 9.68%) and rank 24 (SOUP24, 9.87%); free params averaged. Job 381929 evaluates
  each at seed 0 x4 and seed 1 x8 (same as the finalists' 12 samples).
- Long bf16 self-traces: Qwen3.5-4B, grader prompt and sampling, 32k tokens, 2 samples on the 4,445-problem pool
  (gen_pool.py --queue, 6 jobs / 32 GPUs: 381930-381935). Recovery LS4k / LS8k (job 381936, after generation):
  R400X recipe with these traces added, 4096 or 8192-token windows; all finished traces kept (KL target is bf16).
Greedy MATH-500 (all 500, grader prompt and matcher): bf16 0.966 (483, truncated 13), concise20long 0.970 (485, 1),
concise20 0.968 (484, 1), concise20r16 0.962 (481, 0). All within 2 problems of bf16 (paired, n.s.); MATH-500 is
saturated for these models and does not separate them. Level 5: bf16 .910, long .933, concise20 .918, r16 .910.
21:00 Nov 11. Heavier pruning after the full R400X recovery (AIME, seed 0 x4): P50_R400X 0.100 (6.0/60, -8.2 vs
P75_R400X, p<0.001, truncated 192); P60_R400X 0.158 (9.5/60, -4.8, p=0.003, truncated 188). The pre-recovery KL
ranking (75% < 60% < 50%) holds after recovery and on AIME; 75% kept stays the right amount of MLP pruning.
Generation of bf16 long traces: 44/170 chunks after ~2 h on the two l40 jobs (dgx and interactive jobs still queued).
HMMT (seed 0 x4): P50_R400X 0.067 (-1.5 vs P75_R400X), P60_R400X 0.083 (-1.0); confirms AIME. Soup KL: SOUP24 0.1049,
SOUP16 0.1061 (members 0.1033-0.1085; rank-24 SVD keeps 99.9% of the residual energy, rank 16 93%).
Generation stopped at 105/170 chunks (2 samples x 40 problems each; l40 jobs only, 5 h cap); unused dgx/interactive generation jobs cancelled.
Nov 12 00:40. F40_R400X (P75 recipe on the 40% checkpoint, R400X recovery): KL 0.1086, AIME 0.204 (12.25/60; -2.0 vs
P75_R400X p=0.12, -0.2 vs P75_R400), HMMT 0.108 (3.25/30, -0.2). Inside the tied group of 10% finalists (pooled
13-14 AIME); starting from the 40% model instead of bf16 changes nothing, as its KL 0.0012 to bf16 predicts.

Nov 12 01:30. Greedy (1 sample, grader prompt/limit/presence penalty) AIME /60, HMMT /30, total /90:
bf16 40 / 21 / 61; concise20 40 / 18 / 58; concise20long 42 / 14 / 56; concise20r16 40 / 15 / 55; cur20_full_s2 36 / 14
/ 50; r20r16_kl 35 / 15 / 50; c20 (submitted) HMMT 12, AIME pending. One sample per problem: only c20 (HMMT -9,
p=0.004) and concise20long/cur20_full_s2 on HMMT (-7, p~0.04) differ from bf16 at p<0.05. Greedy bf16 HMMT (0.70) is far
above its sampled score (0.517), so greedy and sampled rankings need not agree; the grader samples at T=1.
Soup AIME (seed 0 x4): SOUP24 0.2333 (-0.2 vs P75_R400X), SOUP16 0.2167 (-1.2); confirmation runs pending.
LS4k/LS8k recovery: long windows make steps ~3x slower (40 steps in 63 min), so 400 min will give ~250 steps vs 630.
c20 greedy AIME: 34/60

Nov 12 02:00. Final packaging:
- 10% package (24B4238/_next/Compression_10): recovery now the P75_R400X recipe (630 steps; traces = bf16
  MetaMathQA + 27B stages 1-3, each shuffled then mixed, seed 1, as recover.py did); 27B stage files bundled;
  README updated (pruning, 8 h compress). 20% package: concise20long (600-step KL + concise).
- e2e compress-from-scratch of both packages: job 382293 (dgx, 2 GPUs). eval.sh dry runs with the final checkpoints
  (t10_P75_R400X, pkg/c20_long): 382296, 382297.

Nov 12 07:30. End-to-end compress from scratch with the staged packages (l40, job 382334; 4.5 h on L40):
- 10%: 837,381,736 B (9.96% nl_size, 9.68% grader), KL 0.10851 vs evaluated P75_R400X 0.1085.
- 20%: KL 0.02709 vs evaluated concise20long 0.0267 (packed 0.02674).
Both packages reproduce their evaluated models (differences = GPU nondeterminism in GPTQ and training).
Long-trace recovery (~280 steps in 400 min): LS4k KL 0.1093, LS8k 0.1141; AIME/HMMT running.
Nov 12 11:00. Long-trace recovery AIME (seed 0 x4): LS4k 0.196 (-2.5 vs P75_R400X, p=0.09), LS8k 0.200 (-2.2, p=0.12):
fewer steps (~280) and no gain from the in-distribution long traces; dropped.
Soup AIME confirmation (seed 1 x8): SOUP16 0.2479 (+1.9 vs P75_R400X 0.2167, p=0.17), SOUP24 0.2167 (+0.0);
pooled 12 samples AIME: SOUP16 14.25, R24X600 13.75, R400X 13.42, SOUP24 13.33. HMMT confirmation pending.
HMMT (seed 0 x4): LS4k 0.142 (+0.8 vs P75_R400X, p=0.63), LS8k 0.083 (-1.0). Totals /90: LS4k 16.0, LS8k 14.5 vs R400X 17.75 (seed 0); long-trace recovery not adopted.

Nov 12 13:30. Final 10% comparison, 12 samples per problem pooled (seed 0 x4 + seed 1 x8), paired test on all 90:
| model | AIME /60 | HMMT /30 | total /90 | vs P75_R400X |
| SOUP16 (uniform soup of 4 finalists, rank 16, 9.68%) | 14.25 | 3.83 | 18.08 | +1.33, p=0.24 |
| R24X600 (rank 24, 9.87%) | 13.75 | 3.58 | 17.33 | +0.58, p=0.60 |
| SOUP24 (9.87%) | 13.33 | 3.83 | 17.17 | +0.42, p=0.76 |
| P75_R400X (9.68%) | 13.42 | 3.33 | 16.75 | - |
| R400Xc8k | 12.67 | 3.92 | 16.58 | -0.17 |
| R24A400 | 12.58 | 3.25 | 15.83 | -0.92 |
SOUP16 is best on AIME and on the total, at the same size as P75_R400X; not significant.

### Nov 12 afternoon: MATH-500 for the 10% finalists; goal now "10% as close to bf16 as possible"
Greedy MATH-500 (all 500): bf16 0.966 (13 truncated), P75_R400X 0.758 (84), SOUP16 0.742 (92; -8 vs R400X, p=0.39).
SOUP16's AIME/HMMT lead does not carry over, so it does not consistently beat P75_R400X; P75_R400X stays packaged.
Failure analysis of P75_R400X greedy MATH-500: 84 truncated (73 end in a repeated 10-gram loop, 38 contain the gold
answer in their first half; by level 1/3/10/26/44 for L1-L5) and 40 finished-but-wrong (bf16 7). So ~70 of the 104
lost problems are non-termination, half of them after the answer was already found.
Next (running): concise stage on P75_R400X (CE on trimmed traces, 60 steps; C10a lr 2.5e-5, C10b lr 5e-5), job
382740; sampled (grader, 4 samples) MATH-500 for bf16, P75_R400X, concise20long, SOUP16, job 382741, since greedy
amplifies loops and the grader samples at T=1.
C10b greedy MATH-500: 0.786 (+14 vs P75_R400X 0.758, p=0.15), truncated 20 (was 84).
Greedy MATH-500: C10a (lr 2.5e-5) 0.762 (+2, truncated 39); C10s (concise on SOUP16, lr 2.5e-5) 0.802 (+22 vs
P75_R400X, p=0.009; +30 vs SOUP16; truncated 40). First 10% result significantly above P75_R400X on any benchmark.
HMMT (seed 0 x4): C10a 0.067 (-1.5 vs P75_R400X), C10b 0.083 (-1.0); truncated 43 / 30 of 120 (was 96).
Note: the TA sample set (eval.sh, CS6013_sample_math_format_dataset) has MATH level 2-3 style problems (divisor
sum of 100, sum of prime factors), so MATH-500 may track the hidden benchmark better than AIME/HMMT.
Next: C10sb (SOUP16 + concise lr 5e-5, 60 steps) and C10sc (lr 5e-5, 120 steps).
Packaging for a soup-based winner: 24B4238/_next/Compression_10/Submission02 (Submission01 = verified P75_R400X
package, untouched). compression/recover.py generalized to per-run configs (rank, lrs, max_len, steps, seed, traces,
loss kl|ce, init state); compression/soup.py (uniform soup + SVD refit); __init__.py trains the four members with their
evaluated step counts (R400X 630, R24X600 940, R24A400 560, R400Xc8k 258 from R400X), soups to rank 16, then the
concise CE stage (C10s settings: lr 2.5e-5, 60 steps). Bundles all 27B traces and the concise traces (145 MB total).
Compress from scratch started speculatively (job 382954, CS6013_KEEP_SOUP=1 keeps the soup state for re-testing other
concise settings).
Nov 12 18:00. Sampled MATH-500 (grader, 4 samples, all 500): bf16 0.9650 (45/2000 truncated); concise20long 0.9655
(+0.2 problems, 24 truncated) -- the 20% model equals bf16 on MATH-500 under the grader's own sampling.
C10s HMMT (seed 0 x4): 0.133 (4.0/30; +0.5 vs P75_R400X and SOUP16), truncated 66/120 (was 96): unlike C10a/C10b,
the soup-based concise model does not lose on HMMT.
C10b AIME (seed 0 x4):  acc 0.1500 delta -0.0875 (-5.2 problems) p=0.001 truncated 77/240
AIME (seed 0 x4): aime2425_g_t10_C10a: acc 0.1792 delta -0.0583 (-3.5 problems) p=0.049 truncated 110/240;aime2425_g_t10_C10s: acc 0.1833 delta -0.0542 (-3.2 problems) p=0.017 truncated 137/240;
Greedy MATH-500 C10sb (SOUP16 + concise lr 5e-5, 60 steps): 0.772 (+7 vs P75_R400X; truncated 21); below C10s 0.802.
Nov 12 21:15. Sampled MATH-500 (grader: T=1, top-p .95, top-k 20, presence 1.5; 4 samples; all 500):
bf16 0.965 (45/2000 truncated); P75_R400X 0.798 (294); SOUP16 0.805 (278); C10b 0.7075 (82).
Reversal: under the grader's sampling the 10% models score ~4-6 points HIGHER than greedy (greedy loops), and the
concise stage HURTS (C10b -9 points vs P75_R400X) by cutting reasoning short. The greedy MATH-500 gain of the concise
arms was an artifact of greedy looping. Grader-protocol evidence now favours the non-concise models; SOUP16 leads.
Decision (21:30): 10% pick -> SOUP16 (no concise stage); leads on AIME and HMMT (12 samples) and sampled MATH-500
under the grader's protocol. Submission02 switched to soup-only (CONCISE = None), README updated; strong concise
arms C10sb/C10sc cancelled. eval.sh dry run on t10_SOUP16 with Submission02 code submitted. The running e2e (382954)
uses the old code and will fail at its concise stage (trace file removed) after saving the soup state, which is what
gets verified against SOUP16.
Next: rejection-sampling fine-tune (RFT) of SOUP16 on its own correct, finished answers at the grader's sampling on the
curriculum pool (generation jobs 383186-383189; training/eval job after the two l40 generation jobs): RFTa lr 2.5e-5,
RFTb lr 1e-5, 60 CE steps from the SOUP16 state; eval sampled MATH-500, AIME, HMMT.
Sampled MATH-500: C10a (mild concise on P75_R400X)  acc 0.7730 delta -0.0250 (-12.5 problems) p=0.003 truncated 135/2000
RFT (383190) now depends only on the running a40 generation job 383239 (l40 generation jobs never started).
Sampled MATH-500: C10s (concise on SOUP16)  acc 0.7900 delta -0.0150 (-7.5 problems) p=0.088 truncated 171/2000 vs SOUP16. Concise stage rejected for 10%.
RFT traces: [rft] 2640 completions, 1718 finished, 1432 correct+finished, median 7592 tokens, 817 problems. RFT jobs split to a40: 383408 (RFTa), 383409 (RFTb).
10% SOUP16: checkpoint tensors 1504.4 MB; int8 adapter factors 32.5 MB -> entropy bound 29.1 MB (saves 3.4 MB = 0.22% of the checkpoint); fp16 adapter parts 6.3 MB
20% concise20long: checkpoint tensors 2348.5 MB; int8 adapter factors 16.2 MB -> entropy bound 15.4 MB (saves 0.9 MB = 0.04% of the checkpoint); fp16 adapter parts 2.3 MB
RFTa AIME (seed 0 x4): 0.192 (11.5/60), -1.5 vs SOUP16 seed-0 (13.0, p=0.42), truncated 162/240 (SOUP16 173).
RFTb AIME (seed 0 x4): 0.204 (12.25/60), -0.8 vs SOUP16 seed-0 (p=0.70), truncated 159/240.
Nov 13 09:40: e2e soup state saved (residual 0.0700, same as SOUP16); verification job (pack + KL vs 0.1061) submitted.
{"student": "/home/rethinkingai-self/24b4238/cs6013_work/pkg/e2e10soup_hf", "tokens": 65504, "kl": 0.10639, "top1_agree": 0.9038, "nll_student": 0.7249, "nll_teacher": 0.664}

### Nov 13 12:30: RFT results (final experiment)
Sampled MATH-500 (grader, 4 samples): SOUP16 0.805 (278 truncated); RFTa 0.8235 (+9.2 problems, p=0.016; 209 truncated);
RFTb 0.804 (-0.5). AIME (seed 0 x4): RFTa 11.5 (-1.5 vs SOUP16 13.0, p=0.42), RFTb 12.25. HMMT: RFTa 4.75 (+1.2, p=0.24),
RFTb 3.0. RFTa = SOUP16 + 60 CE steps (lr 2.5e-5) on its own 1,432 correct, finished grader-sampled answers on the
curriculum pool (rejection-sampling fine-tuning, Yuan et al. arXiv:2308.01825; STaR arXiv:2203.14465).
Decision: final 10% pick -> RFTa (significant MATH-500 gain, fewer truncations, AIME loss within noise).
Packaging: Submission02 FINAL_STAGE = RFT (rft_traces.pt bundled, 58 MB); verification job 383779 (RFT stage from the e2e soup state with package code); eval.sh dry run on t10_RFTa 383783.

### Nov 13 12:45: final run, pre-midterm settings (user request)
Greedy (temperature 0, top-p 1, no top-k, no presence penalty), 1 sample, course-harness prompt ("ours" protocol),
thinking on, 32,768 new tokens. Models: bf16; 20% = pkg/c20_long_hf (package restore of concise20long); 10% =
t10_RFTa_hf. Datasets: MATH-500 (all 500), AIME 2024+2025, HMMT Feb 2025, HMMT Nov 2025 (added:
MathArena/hmmt_nov_2025, 30 problems, math_verify grading as HMMT Feb). Tags fin_*. Jobs 383801, 383802.
RFTa package verification (383779): RFT stage from the from-scratch soup state with Submission02 code -> KL 0.11425 vs evaluated t10_RFTa 0.11636; 837,381,736 B (9.68% grader). eval.sh dry run on t10_RFTa: ok, size_frac 0.0968. 10% package verified.
Nov 13 15:30. TA evaluator repo (~/CS6013Fall_ProjectEval, branch public-release) is current: no upstream commits since
2026-09-11. Its settings (configs/eval_config.yaml): instruction "Answer the following mathematics problem... keep the
reasoning concise... \boxed{X} exactly once", user message only (no system prompt), temperature 1.0, top-p 0.95,
top-k 20, min-p 0, presence penalty 1.5, repetition 1.0, max_new_tokens 32000, enable_thinking true, seed 42.
These are exactly our --protocol grader settings (scripts/concise/grader_settings.py), except per-request seed.
Added grader-protocol HMMT Nov 2025 runs (4 samples) for bf16, concise20long, t10_RFTa.

### Nov 13 evening: EndTerm packaging (final)
- 20%: concise20long -> 24B4238/EndTerm/Compression_20/Submission01 (from _next/Compression_20/Submission01);
  HF staging ~/cs6013_work/hf_upload/24B4238-EndTerm-Compression20-Submission01 (pkg/c20_long).
- 10%: RFTa -> 24B4238/EndTerm/Compression_10/Submission01 (from _next/Compression_10/Submission02);
  HF staging ~/cs6013_work/hf_upload/24B4238-EndTerm-Compression10-Submission01 (nl/t10_RFTa).
- ~/CS6013Fall_ProjectEval/eval_endterm.sh = eval_midsem.sh with the label EndTerm; local dry runs in
  eval_par_endterm_{10,20} (staged repo + staged checkpoint, Slack off). Tensor check vs evaluated models: job 384109.

== greedy settings
model                 MATH-500              AIME 24+25             HMMT Feb 25             HMMT Nov 25
bf16     0.820 (410.0/500) tr 21%   0.500 ( 30.0/60 ) tr 52%   0.367 ( 11.0/30 ) tr 67%   0.300 (  9.0/30 ) tr 77%
20%      0.910 (455.0/500) tr  5%   0.550 ( 33.0/60 ) tr 40%   0.500 ( 15.0/30 ) tr 43%   0.500 ( 15.0/30 ) tr 43%
10%      0.738 (369.0/500) tr 20%   0.167 ( 10.0/60 ) tr 77%   0.100 (  3.0/30 ) tr 77%   0.067 (  2.0/30 ) tr 67%

== TA settings
model                 MATH-500              AIME 24+25             HMMT Feb 25             HMMT Nov 25
bf16     0.965 (482.5/500) tr  2%   0.642 ( 38.5/60 ) tr 34%   0.508 ( 15.2/30 ) tr 47%   0.525 ( 15.8/30 ) tr 45%
20%      0.966 (482.8/500) tr  1%   0.615 ( 36.9/60 ) tr 32%   0.469 ( 14.1/30 ) tr 42%   0.475 ( 14.2/30 ) tr 39%
10%      0.824 (411.8/500) tr 10%   0.192 ( 11.5/60 ) tr 68%   0.158 (  4.8/30 ) tr 56%   0.092 (  2.8/30 ) tr 68%

(TA rows pool every grader-protocol sample available: 4-12 per problem.)
EndTerm eval_endterm.sh dry runs: 0.5,1.0,1,2,0.194325,ok (20%), 0.5,1.0,1,2,0.096776,ok (10%). Tensor check: 723/723 identical for both. Submission script: scripts/submit_endterm.py (user runs with --execute).

### Nov 13 19:30: second RFT round (user decision)
Generation: RFTa on the curriculum pool, grader sampling, 2 samples, 32k (jobs in curriculum/rfta_self_genjobs.txt, 4 h
cap). Training jobs start 4 h 10 min later (they cancel any generation still queued): RFT2a = RFTa + 60 CE steps on
round-2 correct answers; RFT2b = SOUP16 + 60 CE steps on round-1 + round-2 correct answers. Eval: sampled MATH-500,
AIME, HMMT Feb (grader, 4 samples) vs RFTa. Switch only on a clear win.
Nov 13: second RFT round cancelled by the user before any job ran (generation 384210-384216, training 384218-384219). Final: 20% concise20long, 10% RFTa.
Nov 13: second RFT round resumed by the user (generation: 384232 384233  384234 384235 384236 384237; training begins 2026-11-13T23:19:51).

### Nov 14 07:30: second RFT round results
Round-2 data: 2,480 RFTa completions, 1,809 finished, 1,402 correct+finished (median 6,527 tokens); combined with
round 1: 2,834. TA settings, 4 samples, vs RFTa:
| model | MATH-500 | AIME /60 | HMMT Feb /30 | MATH-500 truncated /2000 | KL |
| RFTa | 0.8235 | 11.5 | 4.75 | 209 | 0.116 |
| RFT2a (RFTa + round 2) | 0.8225 (-0.5) | 12.75 (+1.2, p=0.49) | 4.5 (-0.2) | 131 | 0.146 |
| RFT2b (SOUP16 + rounds 1+2) | 0.8235 (0) | 15.75 (+4.2, p=0.011) | 4.25 (-0.5, p=0.75) | 161 | 0.125 |
RFT2b: best 10% AIME so far, MATH-500 unchanged, HMMT within noise. Staged as 24B4238/_next/Compression_10/Submission03
(FINAL_STAGE traces = rft_traces_r1.pt + rft_traces_r2.pt as one logical file, loader concatenates parts in order);
verification job 384634; HF staging ~/cs6013_work/hf_upload_rft2b/24B4238-EndTerm-Compression10-Submission01.
Nov 14: switched the 10% EndTerm submission to RFT2b (user decision). Package verification: split traces == combined
(2,834), rebuilt KL 0.1210 vs evaluated 0.1255, 9.68%. EndTerm/Compression_10/Submission01 = Submission03; HF staging
replaced with t10_RFT2b (RFTa backups: _next/Compression_10/Submission02, ~/cs6013_work/hf_upload_rfta/). Tensor check
384674, eval_endterm dry run 384675.

## 2026-11-15 -- 10% tier: attention-head pruning and per-layer budgets from per-layer KL (user's direction)

Idea: do for attention what worked for the MLP (keep fewer units at more bits), and choose the kept fraction per
layer from measured KL, the way the 20% rates were allocated from KL sensitivity before the midterm.
Per-layer KL = KL(bf16 || bf16 with only that layer's component taken from a uniform single-option build), held-out
trace tokens (`scripts/prune/option_kl.py`); equal-cost menus, so the per-layer argmin is optimal under additive
damage (`scripts/prune/layer_plan.py`).

Attention units (Qwen3.5-4B): 24 DeltaNet layers, 16 key heads x 128, 32 value heads x 128 (key head j feeds value
heads 2j, 2j+1); 8 full-attention layers (3, 7, ..., 31), 16 query heads x 256 with output gate, 4 KV heads.
Quantizer (`tenpct_submission/compression/quantize.py`, CS6013_ATTN_*): drops key groups (q,k rows + 2 value heads:
v/z/a/b rows, out_proj columns) or value heads; query heads (q_proj 512 rows incl. gate, o_proj 256 columns) or
KV groups; out_proj/o_proj least-squares refit on kept inputs; kept tensors at base rate / kept fraction; per-tensor
keep masks, decompressor unchanged. Checked: pruned-row layout == masking the heads, max |logit diff| 0.0 in all
four unit modes.

Error ceiling of the P75 build (8 held-out sequences, `scripts/prune/attn_scan.py` part A): base KL 0.213;
put back to bf16: all attention 0.141 (34% of the error; DeltaNet 0.154, full attention 0.197), MLP 0.081 (62%),
embedding 0.201. Attention is about a third of the 10% model's damage, mostly the DeltaNet layers.

bf16 head ablation (`attn_scan.py` part B, 4 seqs): single head KL, DeltaNet layers median 0.0006-0.0023 (max up to
0.024), full-attention layers median 0.002-0.012 (L11/L15 most sensitive, L23-31 least).
Uniform head pruning at bf16 (part C, units ranked by single-head KL, 8 seqs; refit = least-squares out_proj/o_proj):

| kept heads | DeltaNet only | full attn only | both | both, no refit |
|---|---:|---:|---:|---:|
| 87.5% | 0.021 | 0.020 | 0.043 | 0.077 |
| 75% | 0.052 | 0.038 | 0.100 | 0.242 |
| 62.5% | 0.104 | 0.106 | 0.263 | 0.898 |
| 50% | 0.192 | 0.189 | 0.568 | 1.68 |

75% by key groups (DeltaNet) 0.057 vs value heads 0.052; full KV groups 0.071 vs query heads 0.038; random 75% heads
(both) 0.167 vs ranked 0.100. The refit matters a lot (halves the damage), and the ranking is real.

Uniform equal-cost builds (P75 MLP + attention kept fraction f in layers 2-31 at base rate / f, act ranking),
pre-recovery KL on 65,504 tokens (P75 = 0.1952):

| build | size (text, pre-adapter) | KL | top-1 |
|---|---:|---:|---:|
| P75 (attention unpruned) | 798.6 MB | **0.1952** | .867 |
| A875 (87.5%) | 799.6 MB | 0.2121 | .862 |
| A75 (75%, key groups / query heads) | 797.0 MB | 0.2549 | .849 |
| A75v (75%, value heads / KV groups) | 796.3 MB | 0.2532 | .848 |
| A50 (50%) | 795.7 MB | 0.5214 | .775 |
| A625 | broken: qkv got trellis k10/V4 (proxy error 0.80); fixed to V=2 for k > 8, not rebuilt | | |

Uniform attention pruning loses at every fraction, unlike the MLP (75% @ 2.0 beat 100% @ 1.5): heads are far less
redundant than MLP neurons (12.5% of heads cost 0.043 KL at bf16), and attention is only a third of the damage.

Per-layer MLP option KL (equal-cost menu, 16 seqs; `option_kl.py` + `layer_plan.py`): the argmin keeps all neurons
in layers 2, 5, 12, 13, 15-17 and 30, prunes to 60% in 4 and 26-29, 86% in 19, 75% elsewhere. Additive sum of
per-layer KL 0.1283 (uniform 75%) -> 0.1242 (-3%). Running: per-layer attention option KL (387673) and the
MLP-plan build t10_PKL + R400X recovery + AIME/HMMT (387674).

Per-layer attention option KL (16 seqs): pruning helps in a minority of layers, mostly at 87.5% (L2 75%, L4, L5, L15,
L26, L28-30 at 87.5% with a 5% noise margin); the most sensitive to pruning are full-attention L7, L11, L19, L27 and
DeltaNet L3/L6. Additive sum 0.0740 (no attention pruning) -> 0.0704 with the plan. bf16 reference: 25% MLP neurons
pruned with refit cost KL 0.1046, about the same as 25% of all attention heads (0.100).
Running: t10_PKLA = MLP plan + attention plan (plan_attn_kl.json), same recovery and evals (387813), next to t10_PKL
(MLP plan only, 387674); compare both with P75_R400X (AIME 14.25/60, HMMT 3.5/30, seed 0).

t10_PKL (per-layer MLP plan, attention unpruned): 798.5 MB (same as P75 798.6 MB), pre-recovery KL **0.1918** vs P75
0.1952 (-1.7%; additive prediction -3%), top-1 .866 vs .867. Recovery (R400X recipe) running.
t10_PKLA (MLP plan + attention plan): 795.4 MB, pre-recovery KL **0.1910** (P75 0.1952, PKL 0.1918), top-1 .869
(best pre-recovery 10% build so far, and 3 MB smaller). Recovery running.

Confound found: P75_R400X reached only 630 steps in 400 min (926 tok/s node); PKL/PKLA on A100 run ~1,750-1,950 tok/s
(~1,200-1,350 steps). Step-matched controls PKL_R630 / PKLA_R630 (--max-steps 630, same recipe) submitted (389551/2).
PKL_R400X (A100, ~1,340 steps): 837.3 MB, recovered KL **0.1001** (P75_R400X 0.1085 at 630 steps; R24X600 0.1033;
SOUP16 0.1061), top-1 .909. AIME/HMMT running.
PKL_R400X AIME (grader, seed 0 x4): 13.25/60 (truncated 175/240) vs P75_R400X 14.25 (p=0.67), SOUP16 13.00 (p=1.0):
a tie. Recovered KL 0.1001 (lowest yet) again does not carry over to AIME.
Recovered KL: PKL_R630 0.1053, PKLA_R630 0.1075 (step-matched; P75_R400X 0.1085), PKLA_R400X 0.1050 (~760 steps, slow node).
So per-layer MLP plan -0.003 KL at equal steps; the attention plan adds nothing after recovery (+0.002).
AIME (seed 0 x4) step-matched: PKL_R630 10.75/60 (-3.5 vs P75_R400X 14.25, p=0.07), PKLA_R630 12.00 (-2.25,
p=0.08). P75_R400X's seed-0 14.25 was a high draw (pooled 13.42), but even against that both plans are lower. At equal
recovery steps the per-layer budgets do not help on AIME; lower KL again does not carry over.

Final (Nov 15 23:15), grader protocol, seed 0 x4, paired vs P75_R400X (AIME 14.25/60, HMMT 3.50/30; pooled 13.42 / 3.33):

| model | recovery steps | recovered KL | AIME /60 | HMMT /30 |
|---|---:|---:|---:|---:|
| P75_R400X (uniform 75% MLP, reference) | 630 | 0.1085 | 14.25 | 3.50 |
| PKL_R630 (per-layer MLP plan) | 630 | 0.1053 | 10.75 (p=0.07) | 3.25 |
| PKLA_R630 (+ per-layer attention plan) | 630 | 0.1075 | 12.00 (p=0.08) | 2.75 |
| PKLA_R400X | ~760 | 0.1050 | 12.75 (p=0.43) | 3.25 |
| PKL_R400X | ~1,340 | **0.1001** | 13.25 (p=0.67) | 3.75 |

**Conclusion.** Attention-head pruning does not pay at 10%: uniformly it loses at every kept fraction (heads are far
less redundant than MLP neurons), and per layer it helps only 8 of 30 layers, by an amount recovery erases. Per-layer
budgets chosen from per-layer KL cut pre-recovery KL by 2% and recovered KL by up to 3% (8% with 2x steps), but none
of the four plan models beats uniform 75% MLP pruning on AIME or HMMT; at equal steps they are lower (p~0.07-0.08).
Fourth independent case of lower KL not carrying over to AIME. 10% submission unchanged (RFT2b). Not pursued further
(user's decision). Code kept: CS6013_ATTN_* path in tenpct_submission quantizer (off by default),
scripts/prune/{attn_scan,option_kl,layer_plan}.py.
