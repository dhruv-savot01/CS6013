# Research notes: 40% and 20% tiers (2026-10-01)

Literature/measurement notes from two research-only Claude agents.
These are working notes for the code and for citing sources. They are not report text.

## 40% tier (<= 6.40 b/w over the text tower)

Key point: with entropy-coded codes, the **step size** sets the rate, not the
nominal alphabet width. Each doubling of the step costs exactly 1 b/w.
Measured RTN, per-row absmax, real Qwen3.5-4B weights (login-node CPU):

| tensor | INT8-step H | INT7-step H | INT6-step H |
| --- | ---: | ---: | ---: |
| L10 mlp.gate | 7.089 | 6.078 | 5.056 |
| L10 mlp.down | 6.891 | 5.880 | 4.858 |
| L3 self_attn.q | 7.050 | 6.040 | 5.018 |
| L10 linear_attn.in_proj_qkv | 7.041 | 6.030 | 5.008 |
| embed_tokens | 6.942 | 5.931 | 4.910 |

Param split: embed 635.7M, MLP 2,264.9M, linear-attn 1,010.6M, full-attn
293.6M, other 0.96M (MTP 120.6M separate).

Recommended: GPTQ rounding, no RHT (RHT Gaussianizes and raises entropy),
attn INT8-step / MLP INT7-step / emb INT7-step, per-row scales -> ~6.34 b/w
(39.6%). All-INT7-step ~6.03 b/w (37.7%). Non-uniform (k-means/NF) is
dominated by uniform+entropy coding at high rate (Gish-Pierce vs Panter-Dite).

Sources: GPTQ arXiv:2210.17323; AWQ arXiv:2306.00978; Gish & Pierce,
"Asymptotically efficient quantizing", IEEE T-IT 1968; Chou/Lookabaugh/Gray
ECSQ, IEEE T-IT 1989; Liu et al. "Quantization Hurts Reasoning?"
arXiv:2504.04823 (8-bit <=1% drop on MATH-500); Zheng et al. "Empirical Study
of Qwen3 Quantization" arXiv:2505.02214; Kurtic et al. "Give Me BF16 or Give Me
Death" arXiv:2411.02355; llama.cpp Q6_K perplexity table; SqueezeLLM
arXiv:2306.07629; NF4 arXiv:2305.14314; DFloat11 arXiv:2504.11651.

## 20% tier (<= 3.20 b/w)

**Bug-level finding in the current INT3 path:** `_qrange(3)` scales groups by
amax/3, so level -4 is never used and MLP INT3 codes carry only 2.21 bits of
entropy (~2.49 b/w deflated). The 0.39-scoring "mlp3" arm ran its MLP at
~2.5 b/w and left ~0.14 b/w (~590 Mbit) of budget unspent. An ECSQ step
(~0.62 sigma per group, 16-level grid, entropy ~2.75) should roughly halve
MLP MSE at the same budget (Gaussian-block simulation: relerr 27.4% -> 17.3%).

Ranked: (1) ECSQ step on MLP, hours of work; (2) QTIP trellis arXiv:2406.11235
(github.com/Cornell-RelaxML/qtip), 2-4 days port; (3) GPTVQ arXiv:2402.15319;
(4) VPTQ arXiv:2409.17066; (5) EfficientQAT arXiv:2407.11062 (borrow E2E-QP);
(6) AQLM/PV-tuning arXiv:2401.06118, 2405.14852 (too expensive).

Recovery: needed at 3 bits for reasoning models. Reasoning-QAT
arXiv:2601.14888 (GPTQ init -> KL distill from bf16 teacher on OpenR1-Math ->
GRPO; Qwen3-4B W3G128 MATH-500 90.07 -> 93.47 vs bf16 95.33; GRPO without
distill cold start collapsed). On-policy distillation arXiv:2609.26708 / GKD
arXiv:2306.13649. Numina-Math calibration beat WikiText2 by 9.8 points
(arXiv:2504.04823). Training must stay on the quantization grid (STE codes or
scales/norms only); a merged LoRA leaves the grid.

Recommended budget: emb INT4 ECSQ 3.51 b/w + attn QTIP 3-bit (4-bit for the
8 full-attn layers) + MLP QTIP 3-bit -> ~3.18 b/w. Scalar fallback: emb 2,231
+ attn INT4 ECSQ 4,577 + MLP ECSQ 2.875 b/w 6,512 Mbit = 3.167 b/w.

## 20% tier -- deep research round (2026-10-01, measured on real weights)

Full scripts/data: `~/cs6013_work/research20/` (qlib.py, measure.py, lowrank.py,
emb.py, sens.py, alloc.py; results/*.jsonl). Metric: output-weighted error
hw = tr(E H E^T)/tr(W H W^T), held-out MetaMathQA Hessian, 512 rows/tensor
from layers 0/3/14/15/30/31 (4096 tokens -- under-determined for down_proj).

**Graded eval = temperature 1, 32K tokens, thinking on** (updated_instructions.pdf
section 3.2). Our earlier greedy/16K runs truncated 11/80 bf16 thinking traces.

hw relative to ECSQ+GPTQ at 3.0 b/w (geomean, 12 tensors):

| method | all-in b/w | hw ratio | equiv bits |
| --- | ---: | ---: | ---: |
| INT3 g128 RTN, correct grid | 3.125 | 3.89 | 2.02 |
| INT3 g128 GPTQ, correct grid | 3.125 | 1.68 | 2.63 |
| INT3 g128 GPTQ+RHT, correct grid | 3.125 | 1.31 | 2.81 |
| INT3 GPTQ+RHT amax/3 bug (current code) | 3.125 (2.37 coded) | 2.71 | 2.28 |
| ECSQ+GPTQ | 3.00 | 1.00 | 3.00 |
| **ECSQ+GPTQ+RHT** | 3.00 | **0.87** | **3.10** |
| 4-D VQ + RHT (GPTVQ-like) | 3.034 | 0.97 | 3.02 |
| E8 two-stage (QuIP#-like) | 3.005 | 1.21 | 2.87 |
| **trellis 12-bit state + RHT (QTIP-like)** | 3.04 | **0.72** | **3.24** |

RHT helps at matched entropy for out_proj/o_proj/down_proj (hw -13..-43%).

Sensitivity (KL per 100M params, one group at ~2.49 b/w, 1024 math tokens):
lin-attn a/b gates 0.043 (3.9M params), full-attn k/v 0.039, full-attn o
0.016, layers 0-1 0.0138 (mid/last 0.0065), lin-attn out 0.0134, L31
full-attn 0.0104, full-attn q 0.0054, lin-attn qkv 0.0052, MLP down 0.0051,
MLP gate/up 0.0045, lin-attn z 0.0040, embedding as lm_head 0.0034, as input
0.0010.

Embedding: GPTQ-ECSQ with lm_head Hessian+I at 3.07 b/w gives KL 0.0039 (vs
INT4 g128 at 4.125 b/w, 0.0085). Only 19,818/248,320 tokens occur in 28.8M
math tokens; frequency-aware (seen rows 3.06, rest ~1.7) gives 1.79 b/w with KL
0.0132. Do NOT hard-prune vocab (bf16 picks an "unseen" token top-1 at 23/4096
positions).

**Low-rank (user-requested route): measured, loses.** There is no low-rank
structure (90% of plain energy needs 1550-1700 of 2560). Pure whitened low-rank
at 3.2 b/w is 10-60x worse hw than ECSQ+GPTQ (gate 0.042 vs 0.0043; q 0.015 vs
0.0015; down 0.119 vs 0.017). Quant+low-rank hybrids (LQER/QERA, CALDERA/
LQ-LoRA) lose to spending the same bits on the quantizer. Embedding low-rank
is catastrophic (KL 4-5). Low-rank is worth it only as an int8 r16 recovery
LoRA (~0.06 b/w; dense restore = Q + L R).

Recommended recipe (3.166 b/w): ECSQ (step = alpha x row RMS) + GPTQ + RHT,
rANS coding, per-row fp16 steps, calibration on bf16 thinking traces in the
chat template, A_log/linear_attn.norm in fp32. Budget: emb 2.2 (freq-aware),
MLP gate/up 3.10, down 3.20, lin-attn qkv 3.20, z 3.00, a/b 8, out 3.85,
full-attn q 3.25, k/v 4.6, o 4.0, layers 0-1 +0.5, int8 r16 LoRA 0.06.
Stages: (1) base build, go if >= 52/80 and KL <= 0.6x arm D; (2) embedding
split ablation; (3) distillation of the LoRA (5-10k bf16 thinking traces,
fwd KL + on-policy reverse KL, lr 2e-5 -> 3e-6); (4) GRPO from distill
checkpoint with overlong/termination rewards; (5) optional trellis on MLP.
Expected MATH-500 [extrapolated]: 0.58-0.66 base, 0.62-0.70 after distill.

Extra citations: QERA 2410.06040; LQ-LoRA 2311.12023; LoftQ 2310.08659;
SVD-LLM V2 2503.12340; ASVD 2312.05821; Basis Sharing 2410.03765; ParetoQ
2502.02631; EntQuant 2601.22787; GRPO 2402.03300; DAPO 2503.14476; RATIO
2609.39801; QAOPD github.com/MingZwhy/QAOPD; Gated DeltaNet 4-bit 2609.04098;
Marcellin & Fischer TCQ, IEEE T-Comm 1990; ResQ 2412.14363 (math-subspace
mixed precision, user-proposed direction -- measured below).

### Math-subspace mixed precision (ResQ-style, user-proposed) -- measured, loses

Basis U from a math-calibration Hessian (MetaMathQA chat traces), scored on a
held-out math Hessian; U stored at 8 bits, charged once per shared input
(gate+up; q+k+v). Full tensors: L14 mlp.gate_proj, L15 self_attn.k_proj.
Script `~/cs6013_work/research20/resq.py`, results `results/resq.jsonl`.

| | gate | k_proj |
| --- | ---: | ---: |
| trace in top-32/64/128/256 eigvecs | 57/65/73/81% | 65/71/78/85% |
| coding gain AM/GM | 13.96 (1.90 bits) | 18.12 (2.09 bits) |
| (a) uniform ECSQ+GPTQ+RHT @3.2 b/w | **0.00420** | **0.00311** |
| (b) top-32 at 8b + residual (3.07 b/w) | 0.00499 (+19%) | 0.00382 (+23%) |
| (b) top-256 at 8b + residual | 0.01467 | 0.01222 |
| (c) water-filling, full U charged | 0.0251 | 0.0452 |
| (c) water-filling, U free (bound) | 0.00617 | 0.00445 |

The math subspace is real and concentrated, but GPTQ/LDLQ already harvests that
coding gain in the original basis. Storing W U_k at 8 bits starves the
residual, and per-direction rounding in the eigenbasis is 1.4-1.5x worse than
GPTQ error feedback even with U free. down_proj's U alone would cost ~29 b/w.
Subspace overlap (k=32..256): math vs held-out math 0.68-0.53 (gate),
0.73-0.56 (k); math vs generic text 0.31-0.28, 0.39-0.33. The math-specific
structure is best exploited by **calibrating GPTQ on math (ideally the
model's own thinking traces)**, not by storing a subspace (cf. +9.8 points
for math calibration, arXiv:2504.04823).
