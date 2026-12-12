# CS6013 compression project: context for making presentation slides

Numbers were checked against the raw result files on 2026-11-04.

## 1. Instructions for the Claude making the slides

Build a slide deck from this file. Section 4 gives each slide's content, visual and speaker script.

- **Format:** 14 slides, about 13 minutes. Put the script in the speaker notes.
- **To shorten:** dropping slides 11 and 12 gives about 10.5 minutes. The presenter hasn't confirmed a time limit, so ask if you need one.
- **Voice:** first person, as the student presenting their own project.
- **Audience (assumed):** the course instructor, TAs and classmates, who already know quantization basics.
- **Style:** one idea per slide, few words, large numbers, and charts built from section 5. Don't explain each technique in depth, because the story matters more than the mechanics.
- **Numbers:** use only numbers in this file. Don't round a tie into a win, and keep the caveats in section 6.
- **Placeholders:** anything in `[square brackets]` must be filled in by the presenter. Don't invent it.
- **Scope:** this is for the talk only. The course's PDF report has a strict no-AI policy, where any AI involvement scores 0 for the whole project. Don't write, edit or check report text, even if asked.

## 2. The story in one paragraph

The project starts as "how few bits can each weight survive on?" and becomes "what breaks a compressed reasoning model, and how do you repair it?" Compressed models rarely forget how to do maths. They lose the ability to finish their reasoning. At 40% nothing measurably breaks, at 20% the model falls into repetition loops that a tiny trained correction largely fixes, and at 10% it reasons too slowly and runs out of tokens. Later experiments tested channel-based bit allocation and shrinking the MLP, and both results are reported honestly, including where the ideas failed.

## 3. Background

- **Course:** CS6013 Efficient AI, Autumn 2026-27. Compress a model while preserving its performance in a target domain.
- **Task:** compress `Qwen3.5-4B` to 40%, 20% and 10% of its size, keeping maths performance. The graded dataset is hidden.
- **Grading conditions stated in the instructions:** temperature 1, 32K tokens, thinking on.
- **Tracks:** Track 1 is memory only. Track 2 is memory compression with techniques that could speed up the model on CUDA, explained but not implemented. Track 2+ is optional real kernels.
- **Model:** 32 layers (24 Gated DeltaNet, 8 full attention), 4.2 billion text parameters, 8.41 GB in 16-bit.
- **Parameter split:** MLP 54%, linear attention 24%, tied embedding 15%, full attention 7%.
- **MLP form:** `y = down(silu(gate(x)) * up(x))`, with 9,216 neurons per layer.
- **Reasoning traces:** calibration and training use the original model's reasoning on MetaMathQA training questions. Test problems were never used for calibration or training.

## 4. Slides

### Slide 1: The question (0:45)
**On slide:** Title `[project title]`, `[presenter details]`. "How few bits can a reasoning model survive on?"

**Script:** "Our task was to compress Qwen3.5-4B to 40, 20 and 10 percent of its size while keeping its maths performance. I started out asking how few bits each weight could survive on. I ended up asking a different question, because compressed models rarely forgot how to do maths. What they lost was the ability to finish their reasoning. That changed how I measured everything and how I built every model after that. I'll walk you through how I got there, including what failed."

### Slide 2: It looked easy (0:45)
**On slide:** 8-bit 0.876 vs original 0.876. 4-bit with GPTQ and rotation 0.890 vs 0.865. "Compression looked free."

**Visual:** two small paired bars.

**Script:** "I began on the earlier base model, with an MMLU-Pro maths test. At 8 bits, plain rounding scored exactly the same as the original: 0.876 for both. At 4 bits, with GPTQ and a random rotation, it scored 0.890 against 0.865. Compression looked almost free. It wasn't. The test was too easy."

### Slide 3: Fixing the measurement (1:15)
**On slide:** Three traps: easy test, 2,048-token limit (original scores only 0.448), greedy noise (nearly 5 points). The new test: temperature 1, 32K tokens, thinking on, 80 problems × 4 samples, paired significance test, fresh-sample recheck.

**Script:** "On the harder MATH-500 test, that loss appeared, mostly on the hardest problems. On Qwen3.5 the same 4-bit recipe scored 0.676 against 0.840. Then my test misled me twice more. With a 2,048-token limit, even the uncompressed model scored only 0.448, because answers were cut off mid-reasoning. And with greedy decoding, repeat runs of the same method differed by nearly 5 points. So I rebuilt the evaluation: temperature 1, 32K tokens, thinking on, 80 problems stratified by difficulty, four samples each, and a paired significance test against the original. Winners were rechecked on fresh problems. I also built a 20-second probe to screen ideas before spending hours on a full run."

### Slide 4: Finding the bit budgets (1:00)
**On slide:** KL by bit width. Embedding: 16-bit to 4-bit changes accuracy from 0.724 to 0.722. MLP at 3 bits: 0.39.

**Visual:** KL against bit width on a log scale, using table 5.2.

**Script:** "Before any fine-tuning, I wanted to know which bit budgets were feasible for which parts of the model. The probe showed 8 bits is nearly harmless, 4 is a mild loss, 3 is a cliff, and 2 destroys the model. Attention was about twice as sensitive per parameter as the MLP. The embedding was the surprise. Taking it from 16 bits to 4 barely moved accuracy, 0.724 to 0.722, and shrank the model from 34 percent to 22. That became useful later, because only about 20 to 30 thousand of its 248 thousand tokens appear in maths text. The MLP had no such margin. At 3 bits, the score collapsed to 0.39, and even easy problems failed. My first submissions were these builds: 22 percent in the 40 slot, and 19 percent in the 20 slot."

### Slide 5: What didn't work (1:00)
**On slide:** Lossless coding stops at 43.5%. Pruning: 10-30x the damage at twice the bits. Low-rank: 10-60x worse. Maths subspace: about 20% worse. Reinforcement learning: mostly improved stopping.

**Script:** "Then I tested the obvious alternatives. Lossless coding stops at 43.5 percent, so it can't reach even the 40 target. Pruning did 10 to 30 times the damage of 4-bit, at about twice the bits. Two of the ideas were my own: low-rank compression, and keeping a maths subspace at higher precision. Low-rank was 10 to 60 times worse. The maths subspace was real, but it came out about 20 percent worse at equal bits, because GPTQ already captures that gain. I also tried reinforcement learning on a low-bit build. It mostly improved stopping, not maths, which turned out to be a clue."

### Slide 6: The 40% model (1:00)
**On slide:** 39.48%. MATH-500 0.891 vs 0.881. Fresh problems 0.875 vs 0.875. AIME 0.421 vs 0.433, p = 0.66. "A tie, with no fine-tuning."

**Script:** "My first 40-slot submission was only using 22 percent, so I went the other way and spent the whole budget on precision. An 8-bit model at 44 percent matched the original exactly, at 0.881. The hard part was the last four points. Lossless coding couldn't do it, so I moved the MLP and embedding to 7 bits, calibrated GPTQ on the model's own reasoning traces, and used range coding to sit right at the entropy limit. That gave 39.48 percent and 0.891 against 0.881. I treat that as a tie, not a win: on fresh problems both scored 0.875. On AIME it was 0.421 against 0.433, with p of 0.66. This tier uses no fine-tuning at all."

### Slide 7: The turning point at 20% (1:30)
**On slide:** 0.244 to 0.841 to 0.859. Correction: 18.5 MB, about 0.2% of the original. "It didn't forget maths. It lost control of generation."

**Visual:** a jump chart of the three scores, with the original (0.881) as a reference line. This is the key slide of the talk.

**Script:** "At 20 percent, my best quantizer alone scored 0.244. It looked like compression had simply failed. So I read the outputs. The reasoning was coherent, and then it locked up, repeating the same line. 195 of 320 answers had no usable boxed answer, yet only 69 answers hit the token limit. The problem wasn't lost arithmetic. The model had lost control of its own generation. So I trained a very small correction to imitate the original model on its own finished reasoning traces, with half the training windows ending at the trace's end to teach it how to stop. It's low-rank, the same idea that had failed as compression, but it works as a small trained fix. It costs 18.5 megabytes, about 0.2 percent of the original. The score went from 0.244 to 0.841. After fixing a bug that was clipping the gate weights and giving maths tokens more embedding bits, it reached 0.859 at 19.99 percent. That isn't statistically distinguishable from the original, with p of 0.31, though I've only measured it on one sample."

### Slide 8: Finding the limit at 10% (1:00)
**On slide:** 0.081 to 0.534 to 0.631. AIME 0.063. Median answer 37K characters vs 21K. About 80% of lost points are answers running out of tokens.

**Script:** "At 10 percent, I used the same playbook. The base model scored 0.081, with 305 of 320 answers running out of tokens. Recovery brought it to 0.534, and adding a trellis quantizer, based on QTIP, reached 0.631. That's still 25 points down, and AIME falls to 0.063, so this is my weakest result. But the failure had changed again. The loops were gone. The model now reasons slowly, with a median answer of 37 thousand characters against 21 thousand, and about 80 percent of the lost points are answers running out of tokens."

### Slide 9: Results (0:30)
**On slide:** table 5.1, with the failure column.

**Script:** "Each step down in size changes how the model fails: at 40 percent it doesn't, at 20 percent it loops, and at 10 percent it runs out of time."

### Slide 10: Track 2 (0:45)
**On slide:** About 2.0x, 2.4x and 2.1x on linear layers. "Benchmark only: as submitted, all tiers run at original speed."

**Script:** "As submitted, all three decompress to a dense model and run at the original speed. The Track 2 question is whether these formats could run faster if they stayed compressed on the GPU. Decoding is limited by memory bandwidth, so reading fewer bytes per weight helps. In a linear-layer benchmark on an A40, using random weights, I measured about 2.0x for 40 percent, 2.4x for 20 percent and 2.1x for 10 percent. The 10 percent figure uses a lookup kernel as a stand-in for the real trellis decoder, and none of this is a full-model speedup."

### Slide 11: Do maths channels help? (1:15)
**On slide:** table 5.4. "Closer to the original, but no measurable accuracy change."

**Script:** "GPTQ only looks at each layer's own error, so I asked whether maths-specific channels across layers could guide where the bits go. They do seem to exist: maths-selective neurons tend to feed maths-selective neurons in the next layer, with correlations of 0.33 to 0.55 where chance gives about 0.02. So I built models at the same size as my 40 percent model, with no fine-tuning. Giving bits to the rows that most affect the final output on maths cut KL divergence by 34 percent. But a control using no neuron information, which only evened out step sizes, cut it by 28 percent, and it beat selecting by activation or maths-specificity, which cut it by 20. So most of the gain came from fixing how I set step sizes, not from channels. On AIME, neither of the two builds I tested was distinguishable from the original. This tier was already tied, so that isn't surprising."

### Slide 12: Can the MLP be shrunk? (1:00)
**On slide:** Single vector: top-1 agreement 2-6%. Low rank loses to rounding at every tested size. Removing neurons helps only below about 2.5 bits per weight. 3-bit embedding alone: 0.350 vs 0.433.

**Visual:** table 5.6 as a small line chart (all neurons vs fewer neurons), or tables 5.5 and 5.6 side by side.

**Script:** "The MLP is 54 percent of the model, so I asked whether its projections could be replaced by something far smaller, even a single vector. The values don't support that. A single vector destroys the model, and low rank loses to plain rounding at every size I tested, because 90 percent of the MLP's output energy needs over a thousand of its 2,560 dimensions. Removing whole neurons did better. By importance, it beats a random choice, and below about 2.5 bits per weight, fewer neurons at more bits beats all neurons at fewer bits. I haven't tested that in the real 10 percent pipeline yet. I also found a limit on the embedding: plain 3-bit on its own took AIME from 0.433 to 0.350, again because answers failed to finish."

### Slide 13: How I worked, and caveats (0:45)
**On slide:** AI use for engineering. Scores are from my own evaluation, not the course grader.

**Script:** "I used AI heavily for the engineering. Claude Code ran the builds and evaluations, research agents compared methods on real weights, and a separate agent built most of the 10 percent tier and found the clipping bug. Key comparisons were re-run rather than taken on trust. One caveat: these scores come from my own evaluation, which doesn't use the course grader's exact sampling settings or prompt, so graded scores may differ. And the 20 and 10 percent results are each from one sample."

### Slide 14: What's next (0:30)
**On slide:** The goal for 10%: finish within budget. Planned: on-policy distillation, a real neuron-removal build, even step sizes at lower tiers, and using the spare size budget.

**Script:** "I now test on AIME, because I believe it's closest to what we're graded on, and on AIME finishing is nearly everything: almost every answer that finishes is right. So the next target is teaching the 10 percent model to finish in budget. Where I started by asking how few bits a model can survive on, I now ask what it needs in order to finish its reasoning. Thank you."

## 5. Data for charts and tables

### 5.1 Final results
"Size" counts the text model against 8.41 GB. The course grader's tool, run locally, reports 38.38%, 19.43% and 9.69%, because its denominator is larger. Use one count throughout.

| Target | Size | MATH-500, 320 answers | AIME 2024+25, 240 answers | How it fails |
|---|---:|---:|---:|---|
| Original | 100% | 0.881 | 0.433 | Long problems run out of tokens |
| 40% | 39.48% | 0.891 (p=0.64) | 0.421 (p=0.66) | Nothing measurable |
| 20% | 19.99% | 0.859 (p=0.31) | 0.388 (p=0.13) | Loops, largely repaired |
| 10% | 9.97% | 0.631 (p<0.001) | 0.063 (p<0.001) | Too slow, partly repaired |

| Target | Answers hitting 32K, MATH-500 | Answers hitting 32K, AIME | AIME finished answers correct |
|---|---:|---:|---:|
| Original | 27 | 137 | 103 of 103 |
| 40% | 27 | 141 | 99 of 99 |
| 20% | 33 | 152 | 88 of 88 |
| 10% | 99 | 220 | 15 of 20 |

Fresh-sample check for 40%: 0.875 for both the original and the 40% model. The 20% and 10% tiers have no fresh-sample check.

### 5.2 Early probe: KL from the original, by bit width

| Bits | KL per token |
|---:|---:|
| 8 | 0.00065 |
| 4 | 0.048 |
| 3 | 0.433 |
| 2 | 12.2 |

### 5.3 Recovery

| Tier | Build | Size | MATH-500 | Hit 32K (of 320) |
|---|---|---:|---:|---:|
| 20% | Quantizer only | 19.75% | 0.244 | 69 |
| 20% | + correction | 19.97% | 0.841 | 32 |
| 20% | Final, with bug fix and better bit split | 19.99% | 0.859 | 33 |
| 10% | Base | 9.61% | 0.081 | 305 |
| 10% | + recovery | 9.97% | 0.534 | 114 |
| 10% | Trellis + recovery | 9.97% | 0.631 | 99 |

Only the 0.244 to 0.841 step is the correction alone on the same base model.

### 5.4 Channel-based bit allocation at 40%, no fine-tuning
Experimental builds. Size is estimated from entropy, and they aren't in a submittable format. The control row reproduces the frozen model: 3,320,941,694 bytes vs the real 3,321,067,504, with identical KL. KL is on 65,504 held-out tokens.

| Build | Size | KL | Change | Top-1 agreement | AIME |
|---|---:|---:|---:|---:|---:|
| Frozen 40% model | 39.48% | 0.00122 | n/a | 98.89% | 0.421 |
| Importance on maths | 39.45% | 0.00081 | -34% | 99.20% | 0.429 |
| Importance on non-maths | 39.45% | 0.00086 | -30% | 99.12% | Not run |
| No neuron information | 39.37% | 0.00088 | -28% | 99.05% | 0.450 |
| Most active on maths | 39.43% | 0.00097 | -20% | 99.06% | Not run |
| Most maths-specific | 39.41% | 0.00097 | -20% | 99.07% | Not run |

AIME differences aren't significant: 0.429 vs original p=1.00, 0.450 vs original p=0.56, and against the frozen model p=0.83 and p=0.20.

Cross-layer channels were measured over 8 sampled layer pairs. Correlation is 0.33 to 0.55, with a chance level around 0.02. Connection strength comes from weights only, so this is correlational.

### 5.5 Replacing MLP projections with low rank
Only the MLP is compressed. Low-rank factors are charged 8-bit storage but tested unquantized, which favours them. Rounding has no GPTQ.

| Replacement | Bits per weight | KL | Top-1 | Plain rounding at closest size |
|---|---:|---:|---:|---:|
| `up`, single vector pair | 0.004 | 11.28 | 2.5% | n/a |
| `gate`, single vector pair | 0.004 | 7.34 | 6.0% | n/a |
| `down`, single vector pair | 0.004 | 9.34 | 5.7% | n/a |
| `up`, rank 256 | 1.02 | 1.79 | 57% | 0.288 at 1.19 |
| `up`, rank 1,024 | 4.09 | 0.286 | 83% | 0.0046 at 4.00 |
| All three, rank 1,024 | 4.09 | 0.737 | 75% | 0.0118 at 4.00 |

Layers 3, 14 and 22:
- 90% of output energy needs 996-1,127 of 2,560 dimensions, and 99% needs about 2,100.
- Hidden activations need 2,349-3,834 of 9,216 for 90%.
- No `gate` or `up` neurons are near-duplicates.
- Single-vector `up` with a least-squares refit of `down` explains 68-76% of layer output, vs over 99% for 3-bit rounding.

Layer 31 is an exception (94%), but it's only about 1.7% of the model.

### 5.6 Fewer neurons at more bits vs all neurons, at equal MLP storage
Neurons ranked by importance, `down` refit by least squares, plain rounding, MLP only. Lower KL is better.

| MLP bits per weight | All neurons | Best with fewer neurons |
|---:|---:|---:|
| ~1.3 | 1.11 | 0.345 (keep 50%) |
| ~1.65 | 0.424 | 0.234 (keep 60%) |
| ~2.0 | 0.211 | 0.143 (keep 75%) |
| ~2.5 | 0.087 | 0.088 (keep 90%) |
| ~3.2 | 0.034 | 0.052 (keep 90%) |

Keeping 50% with a refit gives KL 0.238 by importance vs 0.598 at random. The real 10% model's trellis and GPTQ already reach KL 0.215 for the whole model, before recovery, so this isn't yet a win.

### 5.7 3-bit embedding alone on AIME
Plain rounding at a fixed 3 bits, no GPTQ, frequency-aware rates or recovery. Everything else is uncompressed.

| Model | AIME | Hit 32K (of 240) | Finished answers correct |
|---|---:|---:|---:|
| Original | 0.433 | 137 | 103 of 103 |
| 3-bit embedding | 0.350 (p about 0.005) | 157 | 81 of 83 |

### 5.8 Track 2 linear-layer benchmark
One A40, batch 1, one decode step, random weights in each format, linear layers only.

| Format | Time | Speedup |
|---|---:|---:|
| Original, dense 16-bit | 16.46 ms | 1.00x |
| 40%: 8-bit weights | 8.23 ms | 2.00x |
| 20%: 4-bit weights, with correction kept separate | 6.95 ms | 2.37x |
| 10%: lookup kernel, with correction kept separate | 7.91 ms | 2.08x |

## 6. Claims to avoid
- Don't say the 40% model beats the original, or that any channel build improved accuracy. These are ties within noise.
- Don't call these graded or leaderboard scores. They come from the presenter's own evaluation.
- Don't say "RTN preserves accuracy at 50%". That was never measured. The 8-bit result at 44% used GPTQ and entropy coding.
- Don't say the embedding works below 4 bits. Accuracy held at 4 bits only on the older MATH-500 greedy test, and 4-bit hasn't been run on AIME.
- Don't credit the "fp32 fix" with accuracy gains. It probably had no effect.
- Don't say Track 2 speedups apply to the submitted models or the full model.
- Don't state the AIME match to the hidden dataset as fact. It's the presenter's belief, so word it that way.
- Don't compare KL across tables without saying what was compressed. Tables 5.5 and 5.6 compress only the MLP.
- Don't mention week numbers or submission history beyond "my first submissions". Those details aren't confirmed.

## 7. Glossary
- **KL:** how far the compressed model's next-token distribution is from the original's. Lower is better.
- **Top-1 agreement:** how often both models pick the same most likely next token.
- **GPTQ:** rounding that accounts for activations and pushes each rounding error into columns not yet rounded.
- **Range coding / ECSQ:** lossless coding, and uniform rounding with a step chosen to hit a target bit rate.
- **Trellis (QTIP):** a vector quantizer that works at a fixed low bit rate.
- **Correction / recovery:** a small low-rank adjustment trained to match the original model's outputs, stored as int8.
- **On-policy distillation:** training on the compressed model's own outputs, to fix failures it actually produces.

## 8. Sources to cite
- GPTQ, arXiv:2210.17323
- QuIP#, arXiv:2402.04396
- QTIP, arXiv:2406.11235
- ECSQ: Chou, Lookabaugh and Gray, IEEE T-IT 1989
- LoRA, arXiv:2106.09685
- GKD, arXiv:2306.13649
- Reasoning-QAT, arXiv:2601.14888
- ResQ, arXiv:2412.14363
- GRPO, arXiv:2402.03300
- MetaMathQA, arXiv:2309.12284
- Marlin, arXiv:2408.11743
- constriction, github.com/bamler-lab/constriction
- Related work on task-aware or neuron-level allocation (read only from search summaries, so check before citing):
  - TAQ, arXiv:2511.06516
  - Nikankin et al., arXiv:2410.21272
  - Khalidi Siam et al., arXiv:2604.27115
  - Gradient-based post-training quantization, arXiv:2308.07662

## 9. To add
- `[project title]` and `[presenter details]`
- `[leaderboard position, if the presenter wants it]`
- `[time limit, if it differs from 13 minutes]`
