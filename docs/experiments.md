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
