#!/usr/bin/env python3
"""Print a side-by-side comparison of two eval result JSON files.

Usage:
    python scripts/compare_results.py baseline.json compressed.json [...]

The first file is treated as the baseline; every later file is reported as a
delta against it. Also reports per-example agreement, which separates "the
compressed model is differently wrong" from "the compressed model is equally
accurate on the same questions".
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


def load(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def label_for(payload: dict[str, Any], path: str | Path) -> str:
    """Short display name: the model id's last segment, or the file stem."""
    model = str(payload.get("model_name", ""))
    if model and not Path(model).is_absolute():
        return model.split("/")[-1]
    return Path(path).stem


def correct_map(payload: dict[str, Any]) -> dict[str, bool]:
    return {p["example_id"]: bool(p["correct"]) for p in payload["predictions"]}


def main() -> None:
    paths = sys.argv[1:]
    if len(paths) < 2:
        raise SystemExit(__doc__)

    payloads = [load(p) for p in paths]
    labels = [label_for(pl, p) for pl, p in zip(payloads, paths)]

    base, base_label = payloads[0], labels[0]
    base_summary = base["summary"]
    base_acc = base_summary["accuracy"]

    width = max(len(x) for x in labels) + 2
    print()
    print(f"{'model':<{width}} {'acc':>8} {'correct':>10} {'parse':>8} {'Δacc':>8}")
    print("-" * (width + 38))
    for payload, label in zip(payloads, labels):
        s = payload["summary"]
        delta = s["accuracy"] - base_acc
        delta_str = "  —  " if payload is base else f"{delta:+.4f}"
        print(
            f"{label:<{width}} {s['accuracy']:>8.4f} "
            f"{s['num_correct']:>4}/{s['num_examples']:<5} "
            f"{s['parse_rate']:>8.4f} {delta_str:>8}"
        )

    # Per-example agreement against the baseline.
    base_correct = correct_map(base)
    for payload, label in zip(payloads[1:], labels[1:]):
        other = correct_map(payload)
        shared = sorted(set(base_correct) & set(other))
        if not shared:
            continue
        both = sum(1 for k in shared if base_correct[k] and other[k])
        lost = sum(1 for k in shared if base_correct[k] and not other[k])
        gained = sum(1 for k in shared if not base_correct[k] and other[k])
        neither = sum(1 for k in shared if not base_correct[k] and not other[k])
        print()
        print(f"{base_label} vs {label} on {len(shared)} shared examples:")
        print(f"  both correct    : {both}")
        print(f"  lost by {label:<8}: {lost}")
        print(f"  gained by {label:<6}: {gained}")
        print(f"  both wrong      : {neither}")

    print()


if __name__ == "__main__":
    main()
