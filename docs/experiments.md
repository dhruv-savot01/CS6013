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

**Checkpoint size.** 8.22 GiB → 4.48 GiB (**1.84×**). Quantizing the tied
embedding as well would approach 1.97×; untried so far.

**Accuracy.** _(pending — filled in from the run below)_

| Model | MMLU-Pro math acc | parse rate |
| --- | ---: | ---: |
| BF16 baseline | | |
| INT8 RTN | | |

**Verdict.** _(pending)_

---

## Ideas not yet tried

- Quantize the tied `embed_tokens`/`lm_head` (biggest remaining bf16 block).
- Group-wise scales (g=128) instead of per-row — the usual next step down in
  bit-width before accuracy falls off.
- INT4 RTN, then GPTQ/AWQ at INT4 (`gptq_submission/` already has the int8 GPTQ
  flow to build on).
- Track 2 angle: which of these map onto a plausible CUDA-speedup story
  (per-channel int8 dequant fuses into the GEMM epilogue; group-wise less so).
