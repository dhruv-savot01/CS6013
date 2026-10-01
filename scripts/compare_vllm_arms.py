#!/usr/bin/env python3
"""Paired per-problem comparison of multi-sample vLLM MATH-500 results.

Each problem has n samples; per-problem score = fraction correct. Reports mean
accuracy, truncation, and a paired sign-flip permutation test on per-problem
score differences vs the control (first argument).

    python scripts/compare_vllm_arms.py control.json arm1.json [arm2.json ...]
"""
import json
import random
import sys
from collections import defaultdict


def load(path):
    d = json.load(open(path))
    per = defaultdict(list)
    trunc = 0
    for p in d["predictions"]:
        per[p["example_id"].split("#")[0]].append(p["correct"])
        trunc += p["metadata"].get("finish_reason") == "length"
    return {k: sum(v) / len(v) for k, v in per.items()}, trunc, len(d["predictions"])


ctrl, ct, cn = load(sys.argv[1])
print(f"{sys.argv[1].split('/')[-1]}: acc {sum(ctrl.values()) / len(ctrl):.4f} truncated {ct}/{cn}")
rng = random.Random(0)
for path in sys.argv[2:]:
    arm, t, n = load(path)
    ids = sorted(set(ctrl) & set(arm))
    diffs = [arm[i] - ctrl[i] for i in ids]
    obs = sum(diffs) / len(diffs)
    perm = sum(abs(sum(d if rng.random() < 0.5 else -d for d in diffs) / len(diffs)) >= abs(obs) - 1e-12
               for _ in range(20000)) / 20000
    print(f"{path.split('/')[-1]}: acc {sum(arm[i] for i in ids) / len(ids):.4f} "
          f"delta {obs:+.4f} ({obs * len(ids):+.1f} problems) p={perm:.3f} truncated {t}/{n}")
