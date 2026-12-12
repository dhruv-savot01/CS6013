#!/usr/bin/env python3
"""Per-layer mix of pruning and quantization rate from measured MLP output errors.

Every option on the menu costs the same storage (kept fraction x trellis rate = 1.5 b/w over the original
MLP weights): all neurons at 1.5, 86% at 1.75 (V=4), 75% at 2.0, 60% at 2.5, 50% at 3.0. With equal cost per layer, picking the
option with the smallest relative MLP output error in each layer is optimal under an additive, per-layer
damage model, whatever the layers' relative sensitivities. Errors come from the "[mlperr]" lines that
quantize.py prints for each build (same calibration inputs, MLP-only error).

    python scripts/prune/make_plan.py logs/cs6013-t10build-{A,B,C,D}.out --out plan.json
"""
import argparse
import json
import re
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("logs", nargs="+")
ap.add_argument("--out", required=True)
ap.add_argument("--neurons", type=int, default=9216)
args = ap.parse_args()

pat = re.compile(r"\[mlperr\] L(\d+) keep=(\S+) k=(\S+)(?: V=(\S+))? rel_err ([0-9.eE+-]+)")
err = defaultdict(dict)
for f in args.logs:
    for line in open(f):
        m = pat.search(line)
        if m:
            li, keep, k, e = int(m[1]), m[2], m[3], float(m[5])
            opt = (args.neurons, 3, 2) if keep == "all" else (int(keep), int(k), int(m[4] or 2))
            err[li][opt] = e
plan, rows = {}, []
for li in sorted(err):
    best = min(err[li], key=err[li].get)
    rows.append(f"L{li:2d} " + "  ".join(f"{o[0]}/{o[1]}/{o[2]}:{e:.4f}{'*' if o == best else ' '}"
                                       for o, e in sorted(err[li].items(), reverse=True)))
    if li >= 2 and best[0] < args.neurons:
        plan[str(li)] = {"keep": best[0], "k": best[1], "V": best[2]}
print("\n".join(rows))
print(f"pruned layers: {len(plan)}; keep counts: {sorted(v['keep'] for v in plan.values())}")
json.dump(plan, open(args.out, "w"), indent=1)
