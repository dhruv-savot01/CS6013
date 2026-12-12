#!/usr/bin/env python3
"""bf16 thinking traces on NON-math MMLU-Pro questions, as the control for the
math-channel study. Same format as scripts/gen_distill_traces.py, so math and
non-math traces differ by subject only, not by thinking mode.
"""
import argparse
import random

import torch
from datasets import load_dataset
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

KEEP = {"history", "law", "philosophy", "psychology", "biology", "health"}
INSTRUCTION = (
    "Answer the following question. Reason carefully, but keep the reasoning concise. "
    "After reasoning, output the final answer on its own last line using exactly this "
    "format: \\boxed{ANSWER} where ANSWER is the letter of the correct option. "
    "Do not write anything after that line."
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=2468)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ds = [e for e in load_dataset("TIGER-Lab/MMLU-Pro", split="test") if e["category"] in KEEP]
    random.Random(args.seed).shuffle(ds)
    ds = ds[:args.n]
    questions = [e["question"].strip() + "\n" + "\n".join(
        f"{chr(65 + i)}. {o}" for i, o in enumerate(e["options"])) for e in ds]

    tok = AutoTokenizer.from_pretrained(args.model)
    llm = LLM(model=args.model, dtype="bfloat16", max_model_len=args.max_tokens + 1024,
              gpu_memory_utilization=0.92, max_num_seqs=256,
              limit_mm_per_prompt={"image": 0, "video": 0})
    convs = [[{"role": "user", "content": f"{INSTRUCTION}\n\nQuestion:\n{q}\n"}] for q in questions]
    outs = llm.chat(convs, SamplingParams(temperature=1.0, max_tokens=args.max_tokens, seed=args.seed))

    traces = []
    for conv, out in zip(convs, outs):
        comp = out.outputs[0]
        if comp.finish_reason != "stop" or "</think>" not in comp.text or "\\boxed" not in comp.text:
            continue
        prompt = tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
        full = tok.apply_chat_template(conv + [{"role": "assistant", "content": comp.text}], tokenize=False)
        traces.append({"ids": torch.tensor(tok(full, add_special_tokens=False).input_ids, dtype=torch.int32),
                       "prompt_len": len(tok(prompt, add_special_tokens=False).input_ids)})
    torch.save({"traces": traces, "source": "MMLU-Pro non-math categories, bf16 thinking traces", "seed": args.seed},
               args.out)
    print(f"kept {len(traces)} / {len(convs)}, {sum(t['ids'].numel() for t in traces):,} tokens -> {args.out}")


if __name__ == "__main__":
    main()
