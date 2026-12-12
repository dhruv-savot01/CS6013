#!/usr/bin/env python3
"""Why do AIME answers hit the 32,768-token limit? Pure Python; reads evaluation/results/vllm JSONs.

Each cut-off answer is put in one class, checked in this order:
  answer_cut   reasoning ended (</think> present) but the final answer was cut off
  loop_exact   verbatim cycle: the last 300 characters occur at least 3 times in the last 30,000
  loop_lines   paraphrase-level repetition: at least 40% of the last 300 non-trivial lines already
               appeared earlier in that window
  had_answer   no repetition, but the correct answer was already stated (boxed, or "answer is X")
               and the model kept going (re-verifying)
  exploring    no repetition and no correct answer yet: still working on the problem
Thresholds were checked against finished answers, which should almost never be flagged as loops.
"""
import glob
import json
import os
import re
import sys
import zlib
from collections import Counter

R = "evaluation/results/vllm"
ARMS = sys.argv[1:] or ["bf16", "c40", "e20_r3_r8", "e20_r3_base", "claq20_full", "claq20_r8", "t10_T1_R2",
                        "t10_OQ_dkl_fix", "t10_OQ_fkl_onp", "t10_OQ_dkl_onp"]
CLASSES = ("answer_cut", "loop_exact", "loop_lines", "had_answer", "exploring")


def finish(p):
    m = p["metadata"]
    return m.get("finish_reason") if isinstance(m, dict) else ("length" if "'length'" in m else "stop")


def loop_exact(t):
    w = t[-30000:]
    tail = w[-300:]
    return len(tail.strip()) > 50 and w.count(tail) >= 3


def line_dup(t):
    lines = [ln.strip() for ln in t[-60000:].split("\n") if len(ln.strip()) >= 12][-300:]
    if len(lines) < 30:
        return 0.0
    seen, dup = set(), 0
    for ln in lines:
        dup += ln in seen
        seen.add(ln)
    return dup / len(lines)


def states_gold(t, gold):
    g = re.escape(str(gold).strip())
    pats = [rf"\\boxed\{{\s*{g}\s*\}}", rf"answer\s*(?:is|:|=)\s*\$?\**\s*{g}(?![\d.])"]
    hits = [m.start() for p in pats for m in re.finditer(p, t, flags=re.I)]
    return (min(hits) / max(len(t), 1)) if hits else None


def classify(p):
    t = p["response"]
    if "</think>" in t:
        return "answer_cut", None
    if loop_exact(t):
        return "loop_exact", None
    if line_dup(t) >= 0.40:
        return "loop_lines", None
    pos = states_gold(t, p["gold"])
    return ("had_answer", pos) if pos is not None else ("exploring", None)


def main():
    rows = {}
    for arm in ARMS:
        f = f"{R}/aime2425_{arm}_t1x4.json"
        if not os.path.exists(f):
            print("missing", f)
            continue
        P = json.load(open(f))["predictions"]
        cut = [p for p in P if finish(p) == "length"]
        fin = [p for p in P if finish(p) != "length"]
        c = Counter()
        firstpos = []
        for p in cut:
            k, pos = classify(p)
            c[k] += 1
            if pos is not None:
                firstpos.append(pos)
        false_loop = sum(loop_exact(p["response"]) or line_dup(p["response"]) >= 0.40 for p in fin)
        fin_ok = sum(p["correct"] in (True, "True") for p in fin)
        z_cut = [len(zlib.compress(p["response"][-30000:].encode())) / max(len(p["response"][-30000:].encode()), 1) for p in cut]
        rows[arm] = dict(n=len(P), cut=len(cut), fin=len(fin), fin_correct=fin_ok, false_loop_in_finished=false_loop,
                         first_correct_at=round(sorted(firstpos)[len(firstpos) // 2], 2) if firstpos else None,
                         tail_zlib=round(sorted(z_cut)[len(z_cut) // 2], 3) if z_cut else None, **{k: c[k] for k in CLASSES})
    hdr = f"{'arm':16s} {'cut':>4s} " + " ".join(f"{k:>10s}" for k in CLASSES) + f" {'fin ok':>7s} {'falseLoop':>9s} {'1st@':>5s} {'zlib':>5s}"
    print(hdr)
    for arm, r in rows.items():
        print(f"{arm:16s} {r['cut']:4d} " + " ".join(f"{r[k]:10d}" for k in CLASSES)
              + f" {r['fin_correct']:3d}/{r['fin']:<3d} {r['false_loop_in_finished']:9d} {str(r['first_correct_at']):>5s} {str(r['tail_zlib']):>5s}")
    json.dump(rows, open(os.path.expanduser("~/cs6013_work/truncation_summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
