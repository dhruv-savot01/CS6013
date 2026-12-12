#!/usr/bin/env python3
"""Training-problem pool for teacher (Qwen3.5-27B) traces, with difficulty buckets for curriculum training.

Sources (all public, none of them a test set):
  MATH train Level 5          EleutherAI/hendrycks_math (train split only)
  Omni-MATH                   KbsdJames/Omni-MATH (difficulty 1-10, released Oct 2024)
  AIME 1983-2022              di-zhang-fdu/AIME_1983_2024 (2023 -> dev set, 2024 dropped)

Held out:
  test  AIME 2024 (HuggingFaceH4/aime_2024), AIME 2025 (MathArena/aime_2025), HMMT Feb 2025 (MathArena/hmmt_feb_2025)
  dev   AIME 2023 I+II, used only to choose between curriculum stages

Decontamination: a training problem is dropped if it shares a 13-word shingle (after normalisation) with a
test or dev problem, ignoring boilerplate shingles that occur in >= 5 candidate problems (AIME's "where m and n
are relatively prime positive integers. Find m+n" otherwise blocks half of AIME). Exact duplicates across
sources are dropped (the later source loses). Buckets:
  easy    MATH Level 5, Omni-MATH difficulty <= 3.5
  medium  Omni-MATH 4-5.5, AIME problems 1-5
  hard    Omni-MATH >= 6, AIME problems 6-15
Writes ~/cs6013_work/curriculum/{pool,dev}.jsonl and prints the counts. Runs on the login node (no GPU).
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "evaluation"))
sys.path.insert(0, str(ROOT / "scripts" / "concise"))
OUT = Path.home() / "cs6013_work" / "curriculum"
N = 13  # shingle length in words (GPT-3 style 13-gram decontamination)
BOILERPLATE = 5  # a shingle in this many candidate problems is boilerplate, not contamination
MAX_ANSWER_CHARS = 40  # Omni-MATH has proof-style answers; keep short, checkable ones


def norm_words(text: str) -> list[str]:
    text = text.lower().replace("\\", " ")
    return re.sub(r"[^a-z0-9]+", " ", text).split()


def shingles(text: str) -> set:
    w = norm_words(text)
    return {tuple(w[i:i + N]) for i in range(max(1, len(w) - N + 1))}


def main() -> None:
    from datasets import load_dataset

    from evaluate_math500 import extract_boxed
    from grader_settings import MATH_CONFIGS

    test = [r["problem"] for r in load_dataset("HuggingFaceH4/aime_2024", split="train")]
    test += [r["problem"] for r in load_dataset("MathArena/aime_2025", split="train")]
    test += [r["problem"] for r in load_dataset("MathArena/hmmt_feb_2025", split="train")]
    assert len(test) == 90, len(test)

    aime = load_dataset("di-zhang-fdu/AIME_1983_2024", split="train")
    dev = [dict(id=f"aime{r['ID']}", source="AIME", year=r["Year"], number=r["Problem Number"],
                problem=r["Question"], gold=str(r["Answer"]).strip()) for r in aime if r["Year"] == 2023]
    blocked = set().union(*(shingles(t) for t in test + [d["problem"] for d in dev]))

    cand = []
    for c in MATH_CONFIGS:
        for i, r in enumerate(load_dataset("EleutherAI/hendrycks_math", c, split="train")):
            g = extract_boxed(r["solution"])
            if r["level"] == "Level 5" and g:
                cand.append(dict(id=f"math/{c}/{i}", source="MATH-L5", difficulty=None, bucket="easy",
                                 problem=r["problem"], gold=g))
    for i, r in enumerate(load_dataset("KbsdJames/Omni-MATH", split="test")):
        d, a = float(r["difficulty"]), str(r["answer"]).strip()
        if not a or len(a) > MAX_ANSWER_CHARS:
            continue
        b = "easy" if d <= 3.5 else "medium" if d <= 5.5 else "hard"
        cand.append(dict(id=f"omni/{i}", source=f"Omni-MATH/{r['source']}", difficulty=d, bucket=b,
                         problem=r["problem"], gold=a))
    for r in aime:
        if r["Year"] <= 2022:
            n = int(r["Problem Number"])
            cand.append(dict(id=f"aime{r['ID']}", source="AIME", difficulty=None, bucket="medium" if n <= 5 else "hard",
                             year=r["Year"], number=n, problem=r["Question"], gold=str(r["Answer"]).strip()))

    freq = Counter(g for c in cand for g in shingles(c["problem"]))
    blocked = {g for g in blocked if freq[g] < BOILERPLATE}
    seen, pool, drop = set(), [], Counter()
    examples = []
    for c in cand:
        key = " ".join(norm_words(c["problem"]))
        if key in seen:
            drop["duplicate"] += 1
            continue
        hit = shingles(c["problem"]) & blocked
        if hit:
            drop[f"overlap:{c['source'].split('/')[0]}"] += 1
            examples.append((c["id"], " ".join(next(iter(hit)))))
            continue
        seen.add(key)
        pool.append(c)

    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows in (("pool", pool), ("dev", dev)):
        with open(OUT / f"{name}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    for e in examples:
        print("  overlap", *e)
    print(f"candidates {len(cand)}, kept {len(pool)}, dropped {dict(drop)}; dev {len(dev)} (AIME 2023)")
    by = Counter((r["bucket"], r["source"].split("/")[0]) for r in pool)
    for b in ("easy", "medium", "hard"):
        print(f"  {b:6} {sum(v for (bb, _), v in by.items() if bb == b):5}  " +
              ", ".join(f"{s} {v}" for (bb, s), v in sorted(by.items()) if bb == b))


if __name__ == "__main__":
    main()
