#!/usr/bin/env python3
"""Append one structured run record to evaluation/results/runs.jsonl.

Called at the end of every queued arm so that results accumulate in a single
machine-readable log, independent of Slurm stdout. One JSON object per line:

    {"tag", "submission", "config", "limit", "accuracy", "num_correct",
     "num_examples", "parse_rate", "compressed_bytes", "compressed_params",
     "ratio_vs_bf16", "job_id", "node", "seconds", "finished_at", ...}

Usage:
    python scripts/record_run.py --tag TAG --result path.json [--compressed p.pt]
                                 [--submission DIR] [--config 'K=V,K=V']
                                 [--limit N] [--seconds N]
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import time
from pathlib import Path

# bf16 size of the target model's TEXT backbone (Qwen/Qwen3.5-4B, loaded via
# AutoModelForCausalLM -> Qwen3_5ForCausalLM), for the compression ratio.
#
# MEASURED: sum(p.numel() for p in model.parameters()) = 4,205,751,296 unique
# params (tied lm_head/embed_tokens counted once) x 2 bytes. The checkpoint on
# disk is 9,319,828,096 B because Qwen3.5-4B ships as a vision-language model;
# AutoModelForCausalLM resolves the text-only class and never loads the vision
# tower, so those bytes are not part of what we compress or restore -- do not
# use the on-disk total here.
BF16_BYTES = 8_411_502_592

RUNS = Path(__file__).resolve().parent.parent / "evaluation" / "results" / "runs.jsonl"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--result", required=True)
    ap.add_argument("--compressed", default="")
    ap.add_argument("--submission", default="")
    ap.add_argument("--config", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seconds", type=float, default=0.0)
    args = ap.parse_args()

    payload = json.loads(Path(args.result).read_text())
    s = payload["summary"]

    rec = {
        "tag": args.tag,
        "submission": args.submission,
        "config": args.config,
        "limit": args.limit,
        "accuracy": s["accuracy"],
        "num_correct": s["num_correct"],
        "num_examples": s["num_examples"],
        "parse_rate": s["parse_rate"],
        "seconds": round(args.seconds, 1),
        "job_id": os.environ.get("SLURM_JOB_ID", ""),
        "node": socket.gethostname(),
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "result_file": str(args.result),
    }

    # Size accounting, using the same counter the course harness uses.
    # Wrapped: an arm costs hours, and a size-accounting failure must never
    # be the reason its accuracy result is lost.
    try:
        _record_size(rec, args.compressed)
    except Exception as exc:  # noqa: BLE001
        rec["size_error"] = repr(exc)
        print(f"[record] WARNING: size accounting failed: {exc!r}")

    RUNS.parent.mkdir(parents=True, exist_ok=True)
    with RUNS.open("a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"[record] {args.tag}: acc={rec['accuracy']:.4f} -> {RUNS}")


def _record_size(rec: dict, compressed: str) -> None:
    if compressed and Path(compressed).exists():
        import sys

        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "evaluation"))
        import torch
        from eval_submission import count_total_size

        obj = torch.load(compressed, map_location="cpu", weights_only=False)
        sd = obj.get("state_dict", obj) if isinstance(obj, dict) else obj
        # count_total_size returns a dict, not a tuple.
        stats = count_total_size(sd)
        n_bytes = int(stats["total_bytes"])
        rec["compressed_params"] = int(stats["num_parameters"])
        rec["compressed_tensors"] = int(stats["num_tensors"])
        rec["compressed_bytes"] = n_bytes
        rec["on_disk_bytes"] = Path(compressed).stat().st_size
        rec["ratio_vs_bf16"] = round(BF16_BYTES / n_bytes, 4) if n_bytes else None
        del obj, sd


if __name__ == "__main__":
    main()
