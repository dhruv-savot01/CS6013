#!/usr/bin/env python3
"""Curriculum stages from 27B teacher traces and the 20% student's pass rates on the same problems.

Only finished, correct teacher traces are kept (TA matcher). Difficulty is measured on the student, not by the
source label: stage 1 = problems the student solves in every sample (teaches the teacher's style and when to stop),
stage 2 = solved sometimes, stage 3 = never solved (new capability). Problems the student was not profiled on fall
back to the pool bucket (easy -> 1, medium -> 2, hard -> 3). Writes stage{1,2,3}.pt in the
{"traces": [{"ids", "prompt_len"}]} format of scripts/distill_lora.py (CE on the teacher's tokens).

    python scripts/curriculum/build_stages.py --teacher ~/cs6013_work/curriculum/teacher27b \
        --student ~/cs6013_work/curriculum/student20 --out ~/cs6013_work/curriculum/stages
"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import torch

ap = argparse.ArgumentParser()
ap.add_argument("--teacher", required=True)
ap.add_argument("--student", default="")
ap.add_argument("--out", required=True)
ap.add_argument("--max-len", type=int, default=16384, help="drop traces longer than this (prompt + completion)")
ap.add_argument("--trim", action="store_true", help="cut the thinking after the first statement of the answer "
                "(scripts/concise/build_trimmed.py), keeping the teacher's own closing; untrimmable traces are kept whole")
args = ap.parse_args()


def load(d):
    return [r for f in sorted(list(Path(d).glob("s*_*.pt")) + list(Path(d).glob("q_*.pt"))) for r in torch.load(f, weights_only=False)["records"]]


teach = load(args.teacher)
if args.trim:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "concise"))
    from build_trimmed import first_statement
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
    eos = tok.convert_tokens_to_ids("<|im_end|>")


def completion_ids(r):
    if not args.trim:
        return list(r["ids"]), False
    text = r["text"]
    i = text.index("</think>")
    think, closing = text[:i], text[i:]
    hit = first_statement(think, [r["pred"], r["gold"]])
    if hit is None:
        return list(r["ids"]), False
    trail = think[len(think.rstrip()):]
    return tok(think[:hit[1]].rstrip() + trail + closing, add_special_tokens=False).input_ids + [eos], True


stu = defaultdict(list)
if args.student:
    for r in load(args.student):
        stu[r["id"]].append(r["correct"])
fallback = {"easy": 1, "medium": 2, "hard": 3}
stages, why = defaultdict(list), Counter()
for r in teach:
    if not r["correct"]:
        why["teacher wrong or unfinished"] += 1
        continue
    comp, trimmed = completion_ids(r)
    why["trimmed"] += trimmed
    n = len(r["prompt_ids"]) + len(comp)
    if n > args.max_len:
        why["too long"] += 1
        continue
    if r["id"] in stu:
        p = sum(stu[r["id"]]) / len(stu[r["id"]])
        s = 1 if p == 1 else 3 if p == 0 else 2
    else:
        s = fallback[r["bucket"]]
    stages[s].append({"ids": torch.tensor(list(r["prompt_ids"]) + comp, dtype=torch.int32),
                      "prompt_len": len(r["prompt_ids"]), "id": r["id"], "bucket": r["bucket"]})
    why[f"stage {s}"] += 1
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
for s, tr in sorted(stages.items()):
    torch.save({"traces": tr, "source": f"Qwen3.5-27B grader-protocol traces, curriculum stage {s}"},
               out / f"stage{s}.pt")
    lens = sorted(int(t["ids"].numel()) for t in tr)
    print(f"stage {s}: {len(tr)} traces, median {lens[len(lens) // 2]} tokens, "
          f"buckets {dict(Counter(t['bucket'] for t in tr))}")
print(f"teacher records {len(teach)}, student-profiled problems {len(stu)}; {dict(why)}")
