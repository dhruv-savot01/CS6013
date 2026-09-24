#!/usr/bin/env python3
"""Compare the GRPO-adapted 16.9% build against its un-adapted control.

The control is not re-run: the earlier full-500 evaluation of the same
artifact already contains a prediction for every example, so it is subset by
``example_id`` to exactly the problems the adapted arm saw. That makes the
comparison paired -- same problems, same grader, same decode settings -- and
costs no GPU time.
"""
from __future__ import annotations

import argparse, glob, json, math
from collections import defaultdict


def load_shards(pattern: str) -> list[dict]:
    files = sorted(glob.glob(pattern))
    if not files:
        raise SystemExit(f"no shards matched {pattern}")
    preds, seen = [], set()
    for f in files:
        d = json.load(open(f))
        print(f"  {f}: n={len(d['predictions'])} acc={d['summary']['accuracy']:.4f}")
        for p in d["predictions"]:
            if p["example_id"] in seen:
                raise SystemExit(f"duplicate {p['example_id']} -- shards overlap")
            seen.add(p["example_id"])
            preds.append(p)
    return preds


def stats(preds: list[dict]) -> tuple[float, float, int]:
    n = len(preds)
    return sum(p["correct"] for p in preds) / n, sum(1 for p in preds if p.get("prediction")) / n, n


def by_level(preds: list[dict]) -> dict[str, list[bool]]:
    d = defaultdict(list)
    for p in preds:
        d[str(p.get("metadata", {}).get("level", "?"))].append(bool(p["correct"]))
    return d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="evaluation/results/queue/math500_16pct_grpo_s*of3.json")
    ap.add_argument("--control", default="evaluation/results/queue/math500_mixed16pct.json")
    args = ap.parse_args()

    print("=== adapted arm (GRPO LoRA merged) ===")
    arm = load_shards(args.arm)
    ids = {p["example_id"] for p in arm}

    ctrl_all = json.load(open(args.control))["predictions"]
    ctrl = [p for p in ctrl_all if p["example_id"] in ids]
    if len(ctrl) != len(arm):
        print(f"!! control covers {len(ctrl)}/{len(arm)} of the arm's examples")

    a_acc, a_par, n = stats(arm)
    c_acc, c_par, _ = stats(ctrl)

    # Paired comparison: McNemar's discordant pairs.
    ca = {p["example_id"]: bool(p["correct"]) for p in ctrl}
    aa = {p["example_id"]: bool(p["correct"]) for p in arm}
    both = [i for i in aa if i in ca]
    gained = sum(1 for i in both if aa[i] and not ca[i])
    lost = sum(1 for i in both if ca[i] and not aa[i])
    disc = gained + lost
    z = (gained - lost) / math.sqrt(disc) if disc else 0.0

    print(f"\n{'':<14}{'control':>10}{'adapted':>10}{'delta':>10}")
    print(f"{'accuracy':<14}{c_acc:>10.4f}{a_acc:>10.4f}{a_acc-c_acc:>+10.4f}")
    print(f"{'parse_rate':<14}{c_par:>10.4f}{a_par:>10.4f}{a_par-c_par:>+10.4f}")
    print(f"{'n':<14}{n:>10}{n:>10}")

    print(f"\npaired (McNemar): gained {gained}, lost {lost}, discordant {disc}, z={z:+.2f}")
    print("  (|z| > 1.96 ~ p<0.05; anything less is not a real difference)")

    cl, al = by_level(ctrl), by_level(arm)
    print(f"\n{'level':>6}{'control':>10}{'adapted':>10}{'delta':>10}{'n':>6}")
    for lvl in sorted(set(cl) | set(al)):
        c, a = cl.get(lvl, []), al.get(lvl, [])
        cv, av = (sum(c)/len(c) if c else float('nan')), (sum(a)/len(a) if a else float('nan'))
        print(f"{lvl:>6}{cv:>10.4f}{av:>10.4f}{av-cv:>+10.4f}{len(a):>6}")


if __name__ == "__main__":
    main()
