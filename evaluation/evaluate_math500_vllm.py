#!/usr/bin/env python3
"""MATH-500 with vLLM continuous batching.

Same problems, prompt, and grader as ``evaluate_math500.py`` -- only the
generation engine differs. HF ``generate`` uses static batches, so every batch
waits on its longest chain of thought (up to 16k tokens) while finished rows
sit idle; on one A40 a full MATH-500 arm took ~26 h. vLLM receives every prompt
at once and refills freed KV-cache slots immediately, which keeps the GPU
saturated for the whole run.

Defaults match the graded evaluation (updated_instructions.pdf, section 3.2):
temperature 1, 32K tokens, thinking mode enabled (the Qwen3.5 chat template's
default). At temperature 1 a single pass over 80 problems is too noisy to
resolve 1-3 problem differences, so each problem is sampled ``--n-samples``
times and accuracy is the mean over all samples. Compare arms only against a
bf16 control produced by *this* script with the same sampling settings.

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

from common import EvalExample, EvalPrediction, save_results, summarize_predictions
from evaluate_math500 import (
    answers_equivalent,
    build_math500_examples,
    build_math_prompt,
    extract_boxed,
    grouped_accuracy,
)


def build_aime_examples(build_math_prompt=build_math_prompt) -> list[EvalExample]:
    """All 60 AIME 2024 + 2025 problems (integer answers 0-999), same prompt as MATH-500.

    ``level`` holds the year so the per-level breakdown reads per contest year.
    """
    from datasets import load_dataset

    out = []
    for doc in load_dataset("HuggingFaceH4/aime_2024", split="train"):
        out.append(EvalExample(
            example_id=f"aime2024/{doc['id']}", prompt=build_math_prompt(doc["problem"]),
            gold=str(doc["answer"]).strip(), metadata={"level": "2024", "subject": None}))
    for doc in load_dataset("MathArena/aime_2025", split="train"):
        out.append(EvalExample(
            example_id=f"aime2025/{doc['problem_idx']}", prompt=build_math_prompt(doc["problem"]),
            gold=str(doc["answer"]).strip(),
            metadata={"level": "2025", "subject": ",".join(doc["problem_type"] or [])}))
    return out


def build_hmmt_examples(build_math_prompt=build_math_prompt) -> list[EvalExample]:
    """All 30 HMMT February 2025 problems (MathArena/hmmt_feb_2025). Answers are exact expressions, not
    integers. Evaluation only, never used for training or calibration."""
    from datasets import load_dataset

    return [EvalExample(
        example_id=f"hmmt2025/{doc['problem_idx']}", prompt=build_math_prompt(doc["problem"]),
        gold=str(doc["answer"]).strip(),
        metadata={"level": ",".join(doc["problem_type"] or []), "subject": None})
        for doc in load_dataset("MathArena/hmmt_feb_2025", split="train")]


def build_hmmt_nov_examples(build_math_prompt=build_math_prompt) -> list[EvalExample]:
    """All 30 HMMT November 2025 problems (MathArena/hmmt_nov_2025). Expression answers. Evaluation only."""
    from datasets import load_dataset

    return [EvalExample(
        example_id=f"hmmtnov2025/{doc['problem_idx']}", prompt=build_math_prompt(doc["problem"]),
        gold=str(doc["answer"]).strip(), metadata={"level": "hmmt_nov", "subject": None})
        for doc in load_dataset("MathArena/hmmt_nov_2025", split="train")]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=["math500", "aime", "hmmt", "hmmt_nov"], default="math500",
                   help="aime = all 60 AIME 2024+2025 problems, hmmt = all 30 HMMT Feb 2025 problems (--sample ignored)")
    p.add_argument("--model", required=True, help="HF model id or local path")
    p.add_argument("--tokenizer", default=None, help="defaults to --model")
    p.add_argument("--sample", type=int, default=80)
    p.add_argument("--sample-seed", type=int, default=0)
    p.add_argument("--max-new-tokens", type=int, default=32768)
    p.add_argument("--max-model-len", type=int, default=33792)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--n-samples", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.92)
    p.add_argument("--max-num-seqs", type=int, default=256)
    p.add_argument("--tensor-parallel-size", type=int, default=1, help="GPUs per model (27B bf16 needs 2 x 48 GB)")
    p.add_argument("--output", required=True)
    p.add_argument("--greedy", action="store_true",
                   help="greedy decoding (temperature 0, one sample); with --protocol grader the grader's prompt, "
                        "32000-token limit and presence penalty are kept")
    p.add_argument("--protocol", choices=["ours", "grader"], default="ours",
                   help="grader: the course grader's prompt and sampling (top_p 0.95, top_k 20, presence 1.5, "
                        "32000 tokens), from ~/CS6013Fall_ProjectEval/configs/eval_config.yaml")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    from vllm import LLM, SamplingParams

    if args.dataset in ("hmmt", "hmmt_nov", "math500"):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "concise"))
        from grader_settings import grader_extract_boxed, grader_match

    sampling = dict(temperature=args.temperature, top_p=args.top_p)
    if args.protocol == "grader":
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "concise"))
        from grader_settings import GRADER_MAX_NEW_TOKENS, GRADER_SAMPLING, grader_prompt
        sampling = dict(GRADER_SAMPLING)
        args.max_new_tokens = GRADER_MAX_NEW_TOKENS
        if args.dataset == "math500":  # same stratified draw, grader prompt
            from datasets import load_dataset
            problems = {str(d["unique_id"]): d["problem"] for d in load_dataset("HuggingFaceH4/MATH-500", split="test")}
            examples = build_math500_examples(sample=args.sample, sample_seed=args.sample_seed)
            for ex in examples:
                ex.prompt = grader_prompt(problems[ex.example_id])
        else:
            examples = {"aime": build_aime_examples, "hmmt": build_hmmt_examples,
                        "hmmt_nov": build_hmmt_nov_examples}[args.dataset](grader_prompt)
    elif args.dataset == "aime":
        examples = build_aime_examples()
    elif args.dataset == "hmmt":
        examples = build_hmmt_examples()
    elif args.dataset == "hmmt_nov":
        examples = build_hmmt_nov_examples()
    else:
        examples = build_math500_examples(sample=args.sample, sample_seed=args.sample_seed)
    print(f"Loaded {len(examples)} {args.dataset} examples", flush=True)

    llm = LLM(
        model=args.model,
        tokenizer=args.tokenizer or args.model,
        dtype="bfloat16",
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_num_seqs=args.max_num_seqs,
        limit_mm_per_prompt={"image": 0, "video": 0},
        trust_remote_code=True,
        tensor_parallel_size=args.tensor_parallel_size,
    )
    if args.greedy:
        sampling.update(temperature=0.0, top_p=1.0)
        sampling.pop("top_k", None)
        args.n_samples = 1
    params = SamplingParams(max_tokens=args.max_new_tokens, n=args.n_samples, seed=args.seed, **sampling)
    conversations = [[{"role": "user", "content": ex.prompt}] for ex in examples]

    start = time.time()
    outputs = llm.chat(conversations, params, use_tqdm=True)
    elapsed = time.time() - start

    predictions = []
    n_tokens = 0
    truncated = 0
    for ex, out in zip(examples, outputs):
        for k, comp in enumerate(out.outputs):
            response = comp.text
            n_tokens += len(comp.token_ids)
            truncated += comp.finish_reason == "length"
            pred = extract_boxed(response)
            if args.dataset in ("hmmt", "hmmt_nov") or (args.dataset == "math500" and args.protocol == "grader"):
                # expression answers: grade exactly as the course grader (math_verify)
                pred = grader_extract_boxed(response)
                correct = grader_match(pred, ex.gold)
            else:
                correct = answers_equivalent(pred, ex.gold)
            predictions.append(EvalPrediction(
                example_id=f"{ex.example_id}#{k}",
                gold=ex.gold,
                prediction=pred,
                correct=correct,
                response=response,
                metadata={**ex.metadata, "finish_reason": comp.finish_reason},
            ))

    summary = summarize_predictions(predictions)
    by_level = grouped_accuracy(predictions, "level")
    print(
        f"{args.dataset} accuracy: {summary['accuracy']:.4f} "
        f"({summary['num_correct']}/{summary['num_examples']}), "
        f"parse_rate={summary['parse_rate']:.4f} truncated={truncated} | {elapsed:.0f}s, "
        f"{n_tokens / elapsed:.0f} tok/s"
    )
    for level, stats in by_level.items():
        print(f"  level {level}: {stats['accuracy']:.4f} "
              f"({stats['num_correct']}/{stats['num_examples']})")

    save_results(
        args.output,
        benchmark=args.dataset,
        model_name=args.model,
        summary={**summary, "by_level": by_level,
                 "by_subject": grouped_accuracy(predictions, "subject")},
        predictions=predictions,
        extra={
            "engine": "vllm",
            "sample": args.sample,
            "sample_seed": args.sample_seed,
            "protocol": args.protocol,
            "greedy": args.greedy,
            "sampling": sampling,
            "n_samples": args.n_samples,
            "seed": args.seed,
            "truncated": truncated,
            "max_new_tokens": args.max_new_tokens,
            "elapsed_s": elapsed,
            "generated_tokens": n_tokens,
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
