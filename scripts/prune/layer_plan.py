#!/usr/bin/env python3
"""Per-layer pruning plan from measured per-layer KL (scripts/prune/option_kl.py output).

For each layer and component the options on one menu cost the same bytes (kept fraction x rate is constant), so
the option with the smallest KL(bf16 || bf16 with only that layer's component replaced) is chosen per layer;
under the additive per-layer damage model (HAWQ-style, arXiv:2011.10680) that minimizes the total. A margin
keeps the default option unless another one is better by more than --margin (relative), which guards against
measurement noise on small per-layer KLs.

Writes CS6013_PRUNE_PLAN ({"<layer>": {"keep", "k", "V"}}) and CS6013_ATTN_PLAN ({"<layer>": kept fraction}).

    python scripts/prune/layer_plan.py ~/cs6013_work/prune/option_kl.jsonl --mlp-out mlp_plan.json \
        --attn-out attn_plan.json [--attn-options attn_100,attn_875,attn_75,attn_625,attn_50]
"""
import argparse
import json
from collections import defaultdict

MLP = {  # option -> (kept neurons of 9216, trellis k, V)
    "mlp_100_1.5": (9216, 3, 2), "mlp_86_1.75": (7936, 7, 4), "mlp_75_2.0": (6912, 4, 2),
    "mlp_60_2.5": (5504, 5, 2), "mlp_50_3.0": (4608, 6, 2),
}
ATTN = {"attn_100": 1.0, "attn_875": 0.875, "attn_75": 0.75, "attn_625": 0.625, "attn_50": 0.5}

ap = argparse.ArgumentParser()
ap.add_argument("jsonl")
ap.add_argument("--mlp-out", default="")
ap.add_argument("--attn-out", default="")
ap.add_argument("--mlp-options", default=",".join(MLP))
ap.add_argument("--attn-options", default=",".join(ATTN))
ap.add_argument("--mlp-default", default="mlp_75_2.0")
ap.add_argument("--attn-default", default="attn_100")
ap.add_argument("--margin", type=float, default=0.0, help="relative KL gain needed to leave the default option")
a = ap.parse_args()

kl = defaultdict(dict)
for r in map(json.loads, open(a.jsonl)):
    kl[r["layer"]][r["option"]] = r["kl"]


def choose(opts, default, label):
    plan, tot_def, tot_best = {}, 0.0, 0.0
    if not opts:
        return plan
    print(f"\n{label}: per-layer KL x1e3 (chosen in [])")
    print("layer " + " ".join(f"{o:>12s}" for o in opts))
    for li in sorted(kl):
        row = {o: kl[li][o] for o in opts if o in kl[li]}
        if len(row) < len(opts):
            continue
        best = min(row, key=row.get)
        if default in row and row[best] > row[default] * (1 - a.margin):
            best = default
        plan[li] = best
        tot_def += row.get(default, float("nan"))
        tot_best += row[best]
        print(f"L{li:<4d} " + " ".join((f"[{row[o] * 1e3:10.3f}]" if o == best else f"{row[o] * 1e3:12.3f}")
                                      for o in opts))
    counts = defaultdict(int)
    for o in plan.values():
        counts[o] += 1
    print(f"sum of per-layer KL: default {tot_def:.4f} -> plan {tot_best:.4f}; choices {dict(counts)}")
    return plan


mopts = [o for o in a.mlp_options.split(",") if o]
aopts = [o for o in a.attn_options.split(",") if o]
mp = choose(mopts, a.mlp_default, "MLP")
ap_ = choose(aopts, a.attn_default, "attention")
if a.mlp_out and mp:
    json.dump({str(li): dict(zip(("keep", "k", "V"), MLP[o])) for li, o in mp.items()}, open(a.mlp_out, "w"), indent=1)
    print(f"-> {a.mlp_out}")
if a.attn_out and ap_:
    json.dump({str(li): ATTN[o] for li, o in ap_.items()}, open(a.attn_out, "w"), indent=1)
    print(f"-> {a.attn_out}")
