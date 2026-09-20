#!/usr/bin/env python3
"""Merge sharded MATH-500 results into one summary.

Shards stride the dataset (i::N), so their union is exactly the full set and
the merged accuracy equals what a single un-sharded run would have produced.
"""
from __future__ import annotations

import argparse, glob, json
from collections import defaultdict


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pattern", help="glob for shard jsons, e.g. 'evaluation/results/queue/tag_s*of3.json'")
    args = ap.parse_args()

    files = sorted(glob.glob(args.pattern))
    if not files:
        raise SystemExit(f"no shards matched {args.pattern}")

    preds, seen = [], set()
    for f in files:
        d = json.load(open(f))
        n = len(d["predictions"])
        print(f"  {f}: {n} examples, acc {d['summary']['accuracy']:.4f}")
        for p in d["predictions"]:
            if p["example_id"] in seen:      # shards must be disjoint
                raise SystemExit(f"duplicate example {p['example_id']} -- shards overlap")
            seen.add(p["example_id"])
            preds.append(p)

    n = len(preds)
    correct = sum(1 for p in preds if p["correct"])
    parsed = sum(1 for p in preds if p.get("prediction"))
    print(f"\nMERGED: {n} examples")
    print(f"  accuracy   : {correct/n:.4f} ({correct}/{n})")
    print(f"  parse rate : {parsed/n:.4f}")

    by = defaultdict(list)
    for p in preds:
        by[str(p.get("metadata", {}).get("level", "?"))].append(p["correct"])
    for lvl in sorted(by):
        v = by[lvl]
        print(f"  level {lvl}: {sum(v)/len(v):.4f} ({sum(v)}/{len(v)})")


if __name__ == "__main__":
    main()
