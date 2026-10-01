#!/usr/bin/env python3
"""bf16 teacher thinking traces on math *training* questions, for distillation.

Same source and prompt as gen_calib_traces.py (MetaMathQA train questions; no
MATH test problems, so MATH-500 cannot leak), but traces are kept separate,
with the prompt length recorded so the KL loss can mask the prompt, and only
traces that finished (closed </think> and emitted \\boxed{}) are kept.
Training on finished traces matters: the compressed models' main failure is
non-termination.

    python scripts/gen_distill_traces.py --n 6000 --out ~/cs6013_work/distill/traces.pt
"""
import argparse
import random

import torch
from datasets import load_dataset
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

INSTRUCTION = (
    "Solve the following mathematics problem. Reason carefully, but keep the "
    "reasoning concise. After reasoning, output the final answer on its own last "
    "line using exactly this format: \\boxed{ANSWER} where ANSWER is the final "
    "simplified expression or value. Do not write anything after that line."
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=4321)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ds = load_dataset("meta-math/MetaMathQA", split="train")
    rng = random.Random(args.seed)
    idx = rng.sample(range(len(ds)), args.n)
    questions = [ds[i]["query"] for i in idx]

    tok = AutoTokenizer.from_pretrained(args.model)
    llm = LLM(model=args.model, dtype="bfloat16", max_model_len=args.max_tokens + 1024,
              gpu_memory_utilization=0.92, max_num_seqs=256,
              limit_mm_per_prompt={"image": 0, "video": 0})
    convs = [[{"role": "user", "content": f"{INSTRUCTION}\n\nProblem:\n{q.strip()}\n"}]
             for q in questions]
    outs = llm.chat(convs, SamplingParams(temperature=1.0, max_tokens=args.max_tokens,
                                          seed=args.seed))

    traces, dropped = [], 0
    for conv, out in zip(convs, outs):
        comp = out.outputs[0]
        if comp.finish_reason != "stop" or "</think>" not in comp.text or "\\boxed" not in comp.text:
            dropped += 1
            continue
        prompt = tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
        full = tok.apply_chat_template(conv + [{"role": "assistant", "content": comp.text}],
                                       tokenize=False)
        p_ids = tok(prompt, add_special_tokens=False).input_ids
        f_ids = tok(full, add_special_tokens=False).input_ids
        traces.append({"ids": torch.tensor(f_ids, dtype=torch.int32), "prompt_len": len(p_ids)})
    torch.save({"traces": traces, "source": "MetaMathQA train, bf16 thinking traces, finished only",
                "seed": args.seed}, args.out)
    n_tok = sum(t["ids"].numel() for t in traces)
    print(f"kept {len(traces)} / {args.n} traces ({dropped} unfinished dropped), "
          f"{n_tok:,} tokens -> {args.out}")


if __name__ == "__main__":
    main()
