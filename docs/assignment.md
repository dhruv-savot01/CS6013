# Efficient AI (CS 6013) — Project Assignment

Checkpoint 1: September 15, 2026
Checkpoint 2: November 15, 2026

## 1. Project Description

Course-long project to develop a recipe of model compression: given a model and a target
domain, the recipe should compress the model while maintaining performance on the target
domain. The recipe (which may reuse existing research/GitHub repos/papers as a starting
point) should keep improving over the course of the semester as compression techniques are
covered in class.

**Domain:** "math". The exact evaluation dataset is hidden and used only to populate the
leaderboard. It is likely the final evaluation dataset is not public today.

## 1.1 Tracks

Every student submits for Track 1 and Track 2. Track 2+ is optional/bonus.

- **Track 1:** Models evaluated on memory alone (size of the model checkpoint in memory).
  Whether this memory translates into CUDA speedups is not considered. Pure model
  compression track.
- **Track 2:** Models evaluated on memory, but techniques used should be aligned with ones
  that could in principle speed up the model on CUDA. Implementation of the speedup itself
  is not required, but you should be able to explain how your techniques would speed up the
  model on CUDA.
- **Track 2+ (bonus):** Develop and submit CUDA kernels for speedup. Must show speedups in
  specific submodules (e.g. linear layers, attention layers) at some large-scale regime.
  Opened only to mid-term top performers; provided A100/H100 GPU access. Boosts overall
  grade.

## 1.2 Evaluation and Timelines

Two checkpoints: mid-term and end-term. Mid-term top-performers become eligible for
Track 2+.

Each evaluation has two components:
1. Position on the leaderboard.
2. Detailed report of techniques tried — including what failed and what worked.

Top-k performers at checkpoint 1 present their ideas in the session immediately following
that evaluation. Until then, everyone's code stays hidden. After the presentations, a
"snapshot" of all code is made public so students can learn from each other; final
submissions must cite which ideas from the class (or elsewhere) were reused.

Work continues after checkpoint 1 with new ideas plus reuse of checkpoint-1 ideas from the
class and other research. Checkpoint 2 follows the same format; all updated code is made
public afterward.

## 1.3 Weightage

Project = 60% of course grade. Track 2+ can add up to +5% of the total grade on top.

| | Eval 1 | Eval 2 |
| --- | --- | --- |
| Weight | 50% | 50% |
| Leaderboard position | 60% | 60% |
| Report | 40% | 40% |

**Report constraints:** PDF, max 3 pages of text (figures/tables/artifacts excluded from
the page count but must appear after page 3 and be referenced in the text). Reports over 3
pages of text are not considered. **Strict NO-AI policy on the report** — any AI use
(including grammar/spell-check) results in a grade of 0 for the entire project.

## 1.4 Resources

Kaggle, Google Colab, Molab, etc. are fine for development.

## 1.5 Submission Details

- Max 1 submission per week; leaderboard updates weekly with the latest submission.
- Push the compressed model to your Hugging Face account and submit the model link (exact
  process TBD from TAs).
- Starter codebase: use the "use template" button to create a **private** repo. Do not
  share it with other students. Add TAs and the instructor as collaborators.
- For every evaluation, reproduction uses `roll_no/model_name_on_huggingface/code.py` to
  rebuild the checkpoint and convert it to full bf16. Once a model is submitted for
  evaluation, freeze `code.py` and don't update it.
- Keep `pyproject.toml` up to date for any external libraries — TAs won't reverse-engineer
  dependencies.
- Leaderboard is anonymized; submitters are told their own score after evaluation.

## 1.6 Honor Code

Signed at every submission:

> "I hereby declare that this submission is my own work and I have not shared my code or
> artifacts with any other student. I understand that any violation of the honor code will
> result in a grade of 0 for the project."

## 1.7 AI Policy

- **Coding / ideation:** Any-AI policy — any AI tool is allowed, and interesting AI usage
  is encouraged and rewarded if reported in the report.
- **Report writing:** Strict NO-AI policy — no AI use even for grammar/spell-check.
  Violation results in 0 for the entire project.
