#!/usr/bin/env python3
"""Final comparison under two decoding settings, for bf16 and the 20% / 10% submissions.

Greedy = pre-midterm settings (course-harness prompt, temperature 0, 1 sample, 32,768 tokens; tags fin_*).
TA = the course grader's settings (grader prompt, T 1.0, top-p .95, top-k 20, presence 1.5, 32,000 tokens; all
available samples per problem pooled; tags g_* and g_conf_*). Accuracy = mean over samples; truncated = share of
answers that hit the token limit.
"""
import json
import os
from collections import defaultdict

V = "evaluation/results/vllm/"
MODELS = [("bf16", "bf16", "bf16"), ("20%", "c20", "concise20long"), ("10%", "t10", "t10_RFTa")]
DATA = [("MATH-500", "math500_{}_n500s0", 500), ("AIME 24+25", "aime2425_{}", 60), ("HMMT Feb 25", "hmmt25_{}", 30),
        ("HMMT Nov 25", "hmmtnov25_{}", 30)]


def score(files):
    per, tr, n = defaultdict(list), 0, 0
    for f in files:
        for p in json.load(open(f))["predictions"]:
            per[p["example_id"].split("#")[0]].append(p["correct"])
            tr += p["metadata"]["finish_reason"] == "length"
            n += 1
    if not per:
        return None
    return sum(sum(v) / len(v) for v in per.values()) / len(per), tr / n, n // len(per)


for setting in ("greedy", "TA"):
    print(f"\n== {setting} settings")
    print(f"{'model':6s}" + "".join(f"{d:>24s}" for d, _, _ in DATA))
    for name, fin_tag, g_tag in MODELS:
        row = f"{name:6s}"
        for d, pat, n in DATA:
            if setting == "greedy":
                fs = [V + pat.format(f"fin_{fin_tag}") + "_t1x4.json"]
            else:
                fs = [V + pat.format(f"g_{g_tag}") + "_t1x4.json", V + pat.format(f"g_conf_{g_tag}") + "_t1x4.json"]
            r = score([f for f in fs if os.path.exists(f)])
            row += f"{'missing':>24s}" if r is None else f"{r[0]:>8.3f} ({r[0] * n:5.1f}/{n:<3d}) tr{100 * r[1]:3.0f}%"
        print(row)
print("\n(TA rows pool every grader-protocol sample available: 4-12 per problem.)")
