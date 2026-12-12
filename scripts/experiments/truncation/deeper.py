#!/usr/bin/env python3
"""Second pass on cut-off answers: problem difficulty, whether the right number shows up at all, and hedging."""
import json
import re
import sys
from collections import defaultdict

sys.path.insert(0, "scripts/experiments/truncation")
from analyze_truncation import finish, R  # noqa: E402

ARMS = ["bf16", "c40", "e20_r3_r8", "claq20_r8", "t10_T1_R2", "t10_OQ_dkl_onp"]
HEDGE = re.compile(r"\b(Wait|Let me (?:re-?check|double[- ]check|verify|re-?read|reconsider)|Actually|Hmm|Maybe I|Did I|Is it possible|Let's check|Check)\b")


def load(arm):
    return json.load(open(f"{R}/aime2425_{arm}_t1x4.json"))["predictions"]


bf = load("bf16")
pid = lambda p: p["example_id"].split("#")[0]  # noqa: E731
bf_solved = defaultdict(int)
for p in bf:
    bf_solved[pid(p)] += p["correct"] in (True, "True")
print("problems the original model solves at least once:", sum(v > 0 for v in bf_solved.values()), "of", len(bf_solved))
print(f"{'arm':16s} {'cut':>4s} {'cut on bf16-unsolved':>21s} {'cut, same model solved it in another sample':>44s} {'gold number appears':>20s} {'hedges/1k chars first20k->last20k':>34s} {'fin tokens~':>11s}")
for arm in ARMS:
    P = load(arm)
    solved = defaultdict(int)
    for p in P:
        solved[pid(p)] += p["correct"] in (True, "True")
    cut = [p for p in P if finish(p) == "length"]
    fin = [p for p in P if finish(p) != "length"]
    hard = sum(bf_solved[pid(p)] == 0 for p in cut)
    other = sum(solved[pid(p)] > 0 for p in cut)
    goldany = sum(bool(re.search(rf"(?<![\d.]){re.escape(str(p['gold']).strip())}(?![\d.])", p["response"])) for p in cut)
    h1 = sum(len(HEDGE.findall(p["response"][:20000])) for p in cut) / max(1, 20 * len(cut))
    h2 = sum(len(HEDGE.findall(p["response"][-20000:])) for p in cut) / max(1, 20 * len(cut))
    fl = sorted(len(p["response"]) for p in fin)
    print(f"{arm:16s} {len(cut):4d} {hard:21d} {other:44d} {goldany:20d} {h1:16.2f} -> {h2:.2f} {fl[len(fl) // 2] / 2.3 if fl else 0:11.0f}")
