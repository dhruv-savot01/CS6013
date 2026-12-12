#!/usr/bin/env python3
"""How often had a cut-off answer already reached the right number? Checked against decoy numbers.

A response "reaches" N if it writes "= N", "is N" or "N" at the end of a line or sentence. Spurious hits are
estimated with 20 decoys per answer (random 0-999 numbers that are not the answer), so the excess over the
decoy rate estimates how many cut-off answers really had the correct result and kept going.
"""
import json
import random
import re
import sys

sys.path.insert(0, "scripts/experiments/truncation")
from analyze_truncation import finish, R  # noqa: E402

ARMS = sys.argv[1:] or ["bf16", "c40", "e20_r3_r8", "claq20_r8", "t10_T1_R2"]


def reaches(t, n):
    n = re.escape(str(n))
    return bool(re.search(rf"(?:=|\bis|\bequals)\s*\$?\s*{n}(?![\d.,/^])|(?<![\d.]){n}\s*\$?\s*(?:\.\s*$|$)", t, flags=re.M))


rng = random.Random(0)
bf = json.load(open(f"{R}/aime2425_bf16_t1x4.json"))["predictions"]
bf_ok = {}
for p in bf:
    k = p["example_id"].split("#")[0]
    bf_ok[k] = bf_ok.get(k, 0) + (p["correct"] in (True, "True"))
print(f"{'arm':12s} {'group':22s} {'n':>4s} {'reaches answer':>15s} {'decoy rate':>11s} {'est. real':>10s}")
for arm in ARMS:
    P = json.load(open(f"{R}/aime2425_{arm}_t1x4.json"))["predictions"]
    cut = [p for p in P if finish(p) == "length"]
    for name, grp in (("solvable by original", [p for p in cut if bf_ok[p["example_id"].split("#")[0]] > 0]),
                      ("unsolved by original", [p for p in cut if bf_ok[p["example_id"].split("#")[0]] == 0])):
        if not grp:
            continue
        hit = sum(reaches(p["response"], int(p["gold"])) for p in grp)
        dec = []
        for p in grp:
            g = int(p["gold"])
            ds = [d for d in rng.sample(range(1000), 21) if d != g][:20]
            dec.append(sum(reaches(p["response"], d) for d in ds) / 20)
        dr = sum(dec) / len(dec)
        print(f"{arm:12s} {name:22s} {len(grp):4d} {hit:15d} {dr:11.2f} {max(0.0, hit - dr * len(grp)):10.0f}")
