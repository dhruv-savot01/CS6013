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
