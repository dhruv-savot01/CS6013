#!/usr/bin/env python3
"""Generate bf16 thinking traces on math *training* questions for GPTQ calibration.

Questions come from MetaMathQA (rewrites of the GSM8K/MATH train splits; it
contains no MATH test problems, so it cannot leak MATH-500). Each trace is
rendered through the chat template exactly as at eval time (thinking on), and
all traces are concatenated into one flat token tensor that the near_lossless
calibration loader chunks into [nsamples, seqlen].

    python scripts/gen_calib_traces.py --out ~/cs6013_work/calib/thinking_traces.pt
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
    ap.add_argument("--n", type=int, default=480)
    ap.add_argument("--max-tokens", type=int, default=6144)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ds = load_dataset("meta-math/MetaMathQA", split="train")
    rng = random.Random(args.seed)
    idx = rng.sample(range(len(ds)), args.n)
    questions = [ds[i]["query"] for i in idx]

    tok = AutoTokenizer.from_pretrained(args.model)
    llm = LLM(model=args.model, dtype="bfloat16", max_model_len=args.max_tokens + 1024,
              gpu_memory_utilization=0.92, limit_mm_per_prompt={"image": 0, "video": 0})
    convs = [[{"role": "user", "content": f"{INSTRUCTION}\n\nProblem:\n{q.strip()}\n"}] for q in questions]
    outs = llm.chat(convs, SamplingParams(temperature=1.0, max_tokens=args.max_tokens, seed=args.seed))

    ids = []
    for conv, out in zip(convs, outs):
        full = conv + [{"role": "assistant", "content": out.outputs[0].text}]
        text = tok.apply_chat_template(full, tokenize=False)
        ids.extend(tok(text, add_special_tokens=False).input_ids)
    flat = torch.tensor(ids, dtype=torch.int32)
    torch.save({"ids": flat, "source": "MetaMathQA train, bf16 thinking traces",
                "n": args.n, "seed": args.seed}, args.out)
    print(f"saved {flat.numel():,} tokens from {args.n} traces -> {args.out}")


if __name__ == "__main__":
    main()
