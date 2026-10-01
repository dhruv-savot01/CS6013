#!/usr/bin/env python3
"""MATH-500 with vLLM continuous batching.

Same problems, prompt, and grader as ``evaluate_math500.py`` -- only the
generation engine differs. HF ``generate`` uses static batches, so every batch
waits on its longest chain of thought (up to 16k tokens) while finished rows
sit idle; on one A40 a full MATH-500 arm took ~26 h. vLLM receives every prompt
at once and refills freed KV-cache slots immediately, which keeps the GPU
saturated for the whole run.

Greedy decoding in vLLM is not bit-identical to HF greedy, so compare arms only
against a bf16 control produced by *this* script with the same
``--sample``/``--sample-seed``.

Usage
-----
    python evaluation/evaluate_math500_vllm.py --model <path> \\
        --sample 80 --sample-seed 0 --output out.json
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import EvalPrediction, save_results, summarize_predictions
from evaluate_math500 import (
    answers_equivalent,
    build_math500_examples,
    extract_boxed,
    grouped_accuracy,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, help="HF model id or local path")
    p.add_argument("--tokenizer", default=None, help="defaults to --model")
    p.add_argument("--sample", type=int, default=80)
    p.add_argument("--sample-seed", type=int, default=0)
    p.add_argument("--max-new-tokens", type=int, default=16384)
    p.add_argument("--max-model-len", type=int, default=18432)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.92)
    p.add_argument("--max-num-seqs", type=int, default=256)
    p.add_argument("--output", required=True)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    from vllm import LLM, SamplingParams

    examples = build_math500_examples(sample=args.sample, sample_seed=args.sample_seed)
    print(f"Loaded {len(examples)} MATH-500 examples", flush=True)

    llm = LLM(
        model=args.model,
        tokenizer=args.tokenizer or args.model,
        dtype="bfloat16",
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_num_seqs=args.max_num_seqs,
        limit_mm_per_prompt={"image": 0, "video": 0},
        trust_remote_code=True,
    )
    params = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens)
    conversations = [[{"role": "user", "content": ex.prompt}] for ex in examples]

    start = time.time()
    outputs = llm.chat(conversations, params, use_tqdm=True)
    elapsed = time.time() - start

    predictions = []
    n_tokens = 0
    for ex, out in zip(examples, outputs):
        response = out.outputs[0].text
        n_tokens += len(out.outputs[0].token_ids)
        pred = extract_boxed(response)
        predictions.append(EvalPrediction(
            example_id=ex.example_id,
            gold=ex.gold,
            prediction=pred,
            correct=answers_equivalent(pred, ex.gold),
            response=response,
            metadata=ex.metadata,
        ))

    summary = summarize_predictions(predictions)
    by_level = grouped_accuracy(predictions, "level")
    print(
        f"MATH-500 accuracy: {summary['accuracy']:.4f} "
        f"({summary['num_correct']}/{summary['num_examples']}), "
        f"parse_rate={summary['parse_rate']:.4f} | {elapsed:.0f}s, "
        f"{n_tokens / elapsed:.0f} tok/s"
    )
    for level, stats in by_level.items():
        print(f"  level {level}: {stats['accuracy']:.4f} "
              f"({stats['num_correct']}/{stats['num_examples']})")

    save_results(
        args.output,
        benchmark="math500",
        model_name=args.model,
        summary={**summary, "by_level": by_level,
                 "by_subject": grouped_accuracy(predictions, "subject")},
        predictions=predictions,
        extra={
            "engine": "vllm",
            "sample": args.sample,
            "sample_seed": args.sample_seed,
            "temperature": 0.0,
            "max_new_tokens": args.max_new_tokens,
            "elapsed_s": elapsed,
            "generated_tokens": n_tokens,
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
