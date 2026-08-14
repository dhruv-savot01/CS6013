# CS6013 — Efficient AI: Model Compression Project

Private repo (forked from the CS6013 course template) for the semester-long model
compression project. Goal: compress a given model while preserving performance on a
hidden "math"-domain benchmark, evaluated at two checkpoints (Sept 15 2026, Nov 15 2026).

Full assignment text: `docs/assignment.md`. Key constraints to keep in mind:

- **Tracks:** Track 1 (memory-only compression) and Track 2 (memory compression via
  techniques that are plausibly CUDA-speedup-aligned, explained but not implemented) are
  both required. Track 2+ (submit real CUDA kernels showing measured speedup) is optional
  bonus, opened only to checkpoint-1 top performers.
- **Grading:** Project = 60% of course grade. Each checkpoint = 50% of project grade,
  split 60% leaderboard position / 40% report.
- **Report:** PDF, max 3 pages of text (figures/tables go after page 3, referenced in
  text). **Strict NO-AI policy** — any AI involvement in the report (including
  grammar/spell-check) is a 0 for the entire project.
- **Code/ideation:** Any-AI policy — Claude is fair game here, and interesting AI usage is
  rewarded if written up in the report.
- **Submissions:** max 1/week. Push the compressed model to Hugging Face and submit the
  link. Once a `code.py` is submitted for an evaluation, freeze it — don't keep editing
  the frozen version.
- **Honor code:** no sharing code/artifacts with other students until the post-checkpoint
  public snapshot; final report must cite any reused ideas (classmates' post-checkpoint
  code, papers, GitHub repos).

## Repo layout

- `evaluation/` — eval harness: GPQA Diamond + MMLU-Pro, zero-shot with `\boxed{X}`
  answer extraction. See `evaluation/README.md` for prompt format, dataset details, and
  CLI usage.
- `sample_submission/code.py` — reference submission (toy last-dim sparsification)
  showing the required interface.
- `gptq_submission/code.py` — GPTQ int8 quantization submission example.
- `pyproject.toml` — keep dependencies current here whenever a submission needs a new
  library; TAs reproduce runs from this file.

## Submission interface

Each submission module implements:
- `convert_from_hf_checkpoint(model_name, output_path, sparsity=...)` — load the HF
  model and write a compressed checkpoint.
- `convert_to_hf_checkpoint(model_name, checkpoint_path, output_path)` — restore the
  compressed checkpoint into a full bf16 HF model directory for evaluation.

Run an end-to-end check with:
```bash
python evaluation/eval_submission.py \
  --submission <submission_dir>/code.py \
  --model Qwen/Qwen3-4B-Instruct-2507
```
(`--limit 1` for a fast smoke test; default eval model is `Qwen/Qwen3-4B-Instruct-2507`.)

## Working with Claude

- Any-AI policy covers this repo's code — brainstorm compression techniques, implement
  submissions, debug eval runs, etc. freely.
- **Never draft, edit, or polish text for the PDF report** — not even grammar or wording
  suggestions. The report has a strict no-AI policy and any AI contribution zeroes the
  whole project grade. Discuss results and framing verbally if useful, but the user must
  write the report unassisted.
- When a technique is reused from a paper, GitHub repo, or (post-checkpoint) a classmate's
  code, note the source clearly in commit messages or local notes — the report must cite
  it.
- Track what was tried and whether it worked/failed as you go (e.g. in commit messages or
  a local experiment log) — checkpoint reports need this and it's easy to lose track of
  over a full semester.
