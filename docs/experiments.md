# Experiment log

Running record of compression methods tried, and whether they worked. Source
material for the checkpoint reports (which must be written without AI
assistance — this file is notes/data only).

Base model: `Qwen/Qwen3-4B-Instruct-2507` (8.22 GiB bf16, 4.41B params).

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

**Checkpoint size.** 8.22 GiB → 4.48 GiB (**1.84×**). Harness accounting:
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

## Ideas not yet tried

- Quantize the tied `embed_tokens`/`lm_head` (biggest remaining bf16 block).
- Group-wise scales (g=128) instead of per-row — the usual next step down in
  bit-width before accuracy falls off.
- INT4 RTN, then GPTQ/AWQ at INT4 (`gptq_submission/` already has the int8 GPTQ
  flow to build on).
- Track 2 angle: which of these map onto a plausible CUDA-speedup story
  (per-channel int8 dequant fuses into the GEMM epilogue; group-wise less so).
