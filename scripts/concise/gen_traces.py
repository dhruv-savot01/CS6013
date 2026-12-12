#!/usr/bin/env python3
"""bf16 traces on MATH *train* Level 4-5 problems, with the grader's prompt and sampling.

Raw material for concise-reasoning training (build_trimmed.py). Every completion is kept with its token
ids, finish reason and correctness; the MATH test split and AIME are never used.

Run in the vLLM venv:
    python scripts/concise/gen_traces.py --shard 0 --nshards 2 --out ~/cs6013_work/concise/raw_0.pt
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "evaluation"))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main() -> None:
    import torch
    from datasets import load_dataset
    from vllm import LLM, SamplingParams

    from grader_settings import GRADER_SAMPLING, MATH_CONFIGS, grader_prompt
    from evaluate_math500 import answers_equivalent, extract_boxed

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--n-samples", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=12288)
    ap.add_argument("--seed", type=int, default=2468)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = [r for c in MATH_CONFIGS for r in load_dataset("EleutherAI/hendrycks_math", c, split="train")
            if r["level"] in ("Level 4", "Level 5")]
    rows = [r for i, r in enumerate(rows) if i % args.nshards == args.shard]
    golds = [extract_boxed(r["solution"]) for r in rows]
    keep = [i for i, g in enumerate(golds) if g]
    rows, golds = [rows[i] for i in keep], [golds[i] for i in keep]
    print(f"[gen] shard {args.shard}/{args.nshards}: {len(rows)} problems", flush=True)

    llm = LLM(model=args.model, dtype="bfloat16", max_model_len=args.max_tokens + 1024,
              gpu_memory_utilization=0.92, max_num_seqs=256, limit_mm_per_prompt={"image": 0, "video": 0})
    convs = [[{"role": "user", "content": grader_prompt(r["problem"])}] for r in rows]
    sp = SamplingParams(max_tokens=args.max_tokens, n=args.n_samples, seed=args.seed + args.shard, **GRADER_SAMPLING)
    outs = llm.chat(convs, sp, use_tqdm=True)
    recs, n_ok = [], 0
    for r, g, conv, out in zip(rows, golds, convs, outs):
        for comp in out.outputs:
            pred = extract_boxed(comp.text.split("</think>")[-1]) if "</think>" in comp.text else None
            ok = bool(answers_equivalent(pred, g)) if pred is not None else False
            n_ok += ok
            recs.append(dict(problem=r["problem"], level=r["level"], type=r["type"], gold=g, pred=pred, correct=ok,
                             finish=comp.finish_reason, text=comp.text, prompt_ids=list(out.prompt_token_ids),
                             ids=list(comp.token_ids), user=conv[0]["content"]))
    torch.save({"records": recs, "model": args.model, "sampling": GRADER_SAMPLING, "max_tokens": args.max_tokens,
                "source": "MATH train Level 4-5 (EleutherAI/hendrycks_math)"}, args.out)
    print(f"[gen] {len(recs)} completions, {n_ok} correct, "
          f"{sum(x['finish'] == 'length' for x in recs)} hit the limit -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
