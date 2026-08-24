#!/usr/bin/env python3
"""Aggregate evaluation/results/runs.jsonl into a table for analysis.

    python scripts/collect_results.py                 # table, newest last
    python scripts/collect_results.py --csv out.csv   # also write a CSV
    python scripts/collect_results.py --limit 1351    # only full-split runs
    python scripts/collect_results.py --baseline bf16_full

Every queued arm appends one line to runs.jsonl, so this is the single place to
look at accumulated results without re-reading Slurm logs.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

RUNS = Path(__file__).resolve().parent.parent / "evaluation" / "results" / "runs.jsonl"

FIELDS = [
    "tag", "limit", "accuracy", "num_correct", "num_examples", "parse_rate",
    "ratio_vs_bf16", "compressed_bytes", "config", "submission", "seconds",
    "job_id", "finished_at",
]


def stderr(acc: float, n: int) -> float:
    """Binomial standard error -- the scale below which deltas are noise."""
    return math.sqrt(acc * (1 - acc) / n) if n else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="")
    ap.add_argument("--limit", type=int, default=0, help="only rows with this limit")
    ap.add_argument("--baseline", default="", help="tag to compute deltas against")
    args = ap.parse_args()

    if not RUNS.exists():
        raise SystemExit(f"no runs recorded yet: {RUNS}")

    rows = [json.loads(l) for l in RUNS.read_text().splitlines() if l.strip()]
    if args.limit:
        rows = [r for r in rows if r.get("limit") == args.limit]
    if not rows:
        raise SystemExit("no rows match")

    # Baseline: explicit tag, else the highest-accuracy unquantized run.
    base = None
    if args.baseline:
        base = next((r for r in rows if r["tag"] == args.baseline), None)
    if base is None:
        base = next((r for r in rows if r.get("submission") in ("-", "")), None)

    w = max(len(r["tag"]) for r in rows) + 2
    print()
    print(f"{'tag':<{w}} {'n':>5} {'acc':>8} {'±se':>6} {'parse':>7} "
          f"{'ratio':>7} {'Δacc':>8} {'config':<40}")
    print("-" * (w + 85))
    for r in rows:
        se = stderr(r["accuracy"], r["num_examples"])
        ratio = r.get("ratio_vs_bf16")
        if base and r is not base and r["limit"] == base["limit"]:
            d = r["accuracy"] - base["accuracy"]
            # Delta of two independent proportions.
            dse = math.sqrt(se**2 + stderr(base["accuracy"], base["num_examples"]) ** 2)
            delta = f"{d:+.4f}" + ("*" if abs(d) > 2 * dse else "")
        else:
            delta = "  —  " if base and r is base else ""
        print(f"{r['tag']:<{w}} {r['num_examples']:>5} {r['accuracy']:>8.4f} "
              f"{se:>6.3f} {r['parse_rate']:>7.4f} "
              f"{(f'{ratio:.2f}x' if ratio else '-'):>7} {delta:>8} "
              f"{r.get('config', '')[:40]:<40}")
    print()
    print("* = |Δ| exceeds 2 standard errors of the difference (not noise).")
    if base:
        print(f"baseline: {base['tag']}")
    print()

    if args.csv:
        with open(args.csv, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
            wr.writeheader()
            wr.writerows(rows)
        print(f"wrote {args.csv} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
