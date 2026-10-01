# 40% tier: step-by-step implementation (frozen build, Week07 Submission01)

Engineering record of how the frozen 40% submission is built, written up from
the code and run logs. It is a technical reference, **not report text**: the
PDF report must be written unassisted.

- **Code:** `24B4238/Week07/Compression_40/Submission01/`. The development copy, with env-var
  overrides, is `near_lossless_submission/`.
- **Base model:** `Qwen/Qwen3.5-4B`, a hybrid of 24 Gated DeltaNet linear-attention layers and
  8 full-attention layers, with hidden size 2560 and MLP width 9216.
- **Text tower:** 4,205,751,296 params, which is 8,411,502,592 B in bf16.
- **Result:** 3,321,067,504 B, i.e. **39.48% of bf16** (6.317 bits/weight all-in). It scores at
  bf16 accuracy under the graded protocol.

---

## Step 0: Load the base checkpoint and record its fp32 tensors

- `compress_checkpoint()` loads the model with `AutoModelForImageTextToText`, in bf16, on CPU.
  The model architecture is rebuilt from the local `config.json`, so no network is needed.
- The base checkpoint stores **48 text tensors in fp32**: `linear_attn.A_log` and
  `linear_attn.norm.weight` in each of the 24 linear-attention layers. Loading in bf16 silently
  downcasts them.
- `_fp32_tensors()` reads those tensors straight from the safetensors files so they can be passed
  through at full precision (Step 7).
- Without this, the norm weights shifted by up to 2.4e-3. This was a real pipeline bug, found
  on 2026-10-01.

## Step 1: Build the calibration set

- `compression/calibration.py::load_calibration()` reads `compression/calib_tokens.bin`, which
  ships inside the submission: 262,144 int32 tokens reshaped to **128 x 2048**.
- **Where the tokens come from:** `scripts/gen_calib_traces.py` produced them.
  - It drew 480 questions from **MetaMathQA train** (`meta-math/MetaMathQA`, seed 1234).
  - Each was answered by the bf16 base model with thinking enabled, at temperature 1, with a
    6,144-token cap, using the same instruction as the evaluation prompt.
  - Each prompt and response was rendered through the chat template, and all of them were
    concatenated into one token stream: 1,296,824 tokens in total, of which the first 262,144
    are used.
- **No leakage:** MetaMathQA is built from GSM8K and MATH *train* questions, so no MATH-500
  (MATH *test*) problem is in it.
- **Why traces:**
  - GPTQ's Hessian should reflect the activations the model sees while *reasoning in the chat
    format*, rather than raw GSM8K text.
  - The same build calibrated on GSM8K scored 0.8750, versus 0.8906 with traces (seed-0 sample).
  - Math calibration is supported by arXiv:2504.04823.

## Step 2: Capture the inputs to decoder layer 0

- A `_Catcher` module temporarily replaces layer 0. Running the 128 calibration sequences through
  the embedding stores each sequence's hidden states, along with the layer kwargs (position
  embeddings, masks), and then aborts the forward pass.
- The hidden states are kept as a `[128, 2048, 2560]` bf16 buffer on CPU.

## Step 3: Quantize the decoder layer by layer with GPTQ

For each of the 32 decoder layers, on GPU:

1. **Collect Hessians.** Forward hooks on every `nn.Linear` in the layer accumulate
   `H = 2 * sum(x x^T)` over all 262,144 calibration tokens, then divide by the token count.
   - Linear-attention layers have 5 linears: `in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`
     and `out_proj`.
   - Full-attention layers have 4: `q_proj`, `k_proj`, `v_proj` and `o_proj`.
   - Every layer also has the MLP's `gate_proj`, `up_proj` and `down_proj`.
2. **Choose the grid** (`_qmax_for()`). Codes are symmetric integers in `[-qmax, qmax]`:
   - **attention and linear-attention projections:** `qmax = 127`, the "8-bit" grid;
   - **MLP projections:** `qmax = 63`, the "7-bit" grid.
3. **One step per output row.** `GROUP_SIZE = 1 << 20` exceeds every input dimension, so each row
   gets a single scale: `step = row_absmax / qmax`, stored as fp16.
   - Per-row scales beat group-128 scales here. Group scaling re-normalizes every 128 weights to
     fill the grid, which flattens the code histogram and costs entropy.
   - The group-128 6/6/8-bit arm measured 38.05% where about 34% had been predicted.
4. **No rotation.** `CS6013_ROTATE` defaults to 0.
   - A randomized Hadamard transform makes weights close to i.i.d. Gaussian, which *maximizes*
     code entropy at a fixed step. That works against the entropy coder.
   - At 7-8 bits the outlier problem that rotation solves at 4 bits is small.
5. **GPTQ / LDLQ rounding** (`_gptq_quantize()`, after Frantar et al., arXiv:2210.17323):
   - **Prepare the Hessian.** Dead input columns (`diag(H) == 0`) are zeroed. The diagonal is
     damped by `0.01 * mean(diag H)`, with escalating damping (x10, x100, x1000) if the Cholesky
     factorization fails.
   - **Upper Cholesky factor.** Compute the upper Cholesky factor of `H^-1`.
   - **Column sweep.** Columns are processed in blocks of 128. Each column is rounded to the grid,
     and its rounding error, scaled by the inverse-Hessian factors, is propagated onto the
     not-yet-quantized columns. This minimizes the layer's output error `tr(E H E^T)` rather
     than the weight error.
6. **Pack.** `_pack_codes()` stores the codes one per byte as `uint8 = code + 128`.
7. **Entropy-code** (Step 5) and store the code payload, the histogram and the per-row fp16
   steps under `<name>.__q`, `<name>.__hist` and `<name>.__scale`.
8. **Write back.** The dequantized weight replaces the layer's weight, and the layer is re-run on
   the 128 sequences. The *next* layer is therefore calibrated on the activations the compressed
   model will actually produce, so errors are compensated sequentially across depth.

## Step 4: Quantize the tied embedding

- `model.language_model.embed_tokens.weight` has shape [248320, 2560], or 635.7M params, about
  15% of the text tower. It is also the output head, through `lm_head` tying.
- It is quantized by round-to-nearest (`_quantize_rtn()`), because there is no Hessian at this
  point. It uses the **7-bit grid** (`qmax = 63`) with one step per row.
- `lm_head` is listed as a tied alias. It is not stored, and `tie_weights()` rebuilds it at
  decompression.

## Step 5: Lossless entropy coding of the codes (range coder)

- `compression/rangecode.py::encode()`:
  - computes the tensor's 256-bin code histogram, stored as 1 KB of int32;
  - builds a categorical model with `constriction` (`Categorical(..., perfect=False)`);
  - range-codes all codes in 16M-symbol chunks;
  - stores the result as int32 words.
- `decode()` rebuilds the identical model from the stored histogram and decodes. The round trip
  is bit-exact.
- **Why not zlib:** measured on the earlier B' build, deflate left **0.07-0.40 b/w** above the
  order-0 entropy, about 76 MB or 0.9% of bf16. Most of that was in the embedding.

  | coder | embedding | MLP down | attention q |
  | --- | --- | --- | --- |
  | zlib | 5.417 | 5.979 | 7.137 |
  | lzma | 5.214 | 5.927 | 7.140 |
  | range coder | **5.095** | **5.847** | **7.063** |
  | order-0 entropy bound | 5.094 | 5.847 | 7.062 |

  The range coder sits essentially on the entropy bound.
- **This is the only bit-exact lossless stage.** Steps 3-4 are the lossy part, and they are
  sized so that no accuracy is lost.
- **Why "step size sets the rate":** with entropy coding, the stored size follows the code
  entropy, which is about `log2(qmax) + const`, not the nominal bit width. The 7-bit grid
  therefore codes at about 6.0 b/w and the 8-bit grid at about 7.0 (after Gish & Pierce,
  IEEE T-IT 1968).

## Step 6: Pass through everything else

- **fp32 from safetensors:** the 48 fp32 tensors from Step 0.
- **bf16:** norms, `conv1d`, `dt_bias` and other small tensors.
- **bf16, not scored:** the vision tower. Track 1 accounting covers the language model only.

## Step 7: Save

- **`compressed.pt`** contains:
  - `format: near_lossless_v2`;
  - the `meta` map: name -> (shape, qmax, packed shape);
  - group size, rotation flag, qmax table and coder id;
  - the tied-alias list;
  - the state dict.
- The config and tokenizer sidecars are copied next to it, so decompression is self-contained.

## Step 8: Decompress (`decompress.py`, offline)

1. Rebuild the architecture from the local `config.json`.
2. For each quantized tensor, range-decode the codes with the stored histogram, subtract 128,
   reshape, and multiply by the per-row fp16 step (`_dequantize_codes()`).
3. Load the passthrough tensors. fp32 tensors stay fp32: they are re-assigned after
   `load_state_dict`, because `load_state_dict` would cast them into the bf16 parameters.
4. Run `tie_weights()`, then `save_pretrained()` together with the tokenizer.

## Size accounting (measured, `scripts/nl_size.py`)

- **Text-tower bytes:** codes + histograms + scales + passthrough, with `visual.*` excluded.
- **Total:** 3,321,067,504 B, which is **39.48%** of 8,411,502,592 B, or 6.317 b/w.
- **Reproducibility:** rebuilding from the Week07 folder alone gave the identical byte count.

## Evaluation protocol and results

- **Protocol:** graded settings (`updated_instructions.pdf` section 3.2): temperature 1,
  32K tokens, thinking on.
  - 80 MATH-500 problems, stratified by level, with 4 samples each, in vLLM.
  - Arms are compared with a paired per-problem permutation test (`scripts/compare_vllm_arms.py`).

| sample | bf16 | this build (39.48%) | delta | p |
| --- | ---: | ---: | ---: | ---: |
| seed 0 | 0.8812 | 0.8906 | +0.9 pts | 0.64 |
| seed 1 (fresh; 68/80 new problems) | 0.8750 | 0.8750 | 0.0 pts | 1.00 |

## What it took to get here (the decisions that mattered)

1. **Measured ceiling.** Bit-exact lossless coding of per-channel INT8 caps at about 43.5% of
   bf16 (6.95 b/w entropy), so a lossy rounding stage is unavoidable below 40%. INT8 everywhere
   (44.24%) matched bf16 exactly. That established that the pipeline itself costs nothing.
2. **Evaluation protocol.** Greedy decoding with a 16K cap cut off 11/80 bf16 thinking traces
   and made quantized arms look 5-8 points worse than they were. Switching to the graded
   settings removed most of the apparent loss.
3. **fp32 passthrough fix** (Step 0).
4. **Range coding instead of zlib** freed about 0.9% of bf16. That made room to put the
   embedding back at 7 bits; the B' arm had needed 6 bits for it, using zlib.
5. **Thinking-trace calibration** instead of GSM8K text.
6. **Ablations that ruled things out:**

   | build | size | accuracy | delta |
   | --- | ---: | ---: | ---: |
   | 8/7/8 bits | 41.01% | 0.8781 | -0.3 |
   | 8/8/6 bits | 42.64% | 0.9000 | +1.9 |
   | 8/7/6 bits, zlib | 39.41% | 0.8531 | -2.8, p = 0.16 |

   No single cut was measurably harmful.

## Sources to cite

- GPTQ, arXiv:2210.17323.
- Gish & Pierce, "Asymptotically efficient quantizing", IEEE T-IT 1968: uniform step plus
  entropy coding.
- Chou, Lookabaugh & Gray, entropy-constrained scalar quantization (ECSQ), IEEE T-IT 1989.
- constriction range coder, github.com/bamler-lab/constriction.
- Liu et al., "Quantization Hurts Reasoning?", arXiv:2504.04823: math calibration.
- MetaMathQA, arXiv:2309.12284: calibration questions.
- Mao et al., arXiv:2403.01384: per-channel vs per-tensor INT8 compressibility, used for the
  ceiling argument.
- QuIP#, arXiv:2402.04396: RHT, considered and turned off.
