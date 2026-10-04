#!/usr/bin/env python3
"""Student rollouts on math *training* questions for on-policy distillation.

GKD (arXiv:2306.13649) / on-policy distillation: the student samples its own
continuations (where it drifts into loops and never emits \\boxed{}), and the
trainer (recover.py) then matches the bf16 teacher's next-token distribution
on those student-generated prefixes. Unlike gen_distill_traces.py, unfinished
rollouts are KEPT (they are the failure mode being corrected); they are cut at
--max-tokens. Questions: MetaMathQA train, a seed disjoint from the teacher
traces' sample; never MATH test problems.

Run in the vLLM venv:
    python scripts/tenpct/gen_onpolicy.py --model <student_hf_dir> --n 2000 --out <file.pt>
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
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--max-tokens", type=int, default=6144)
    ap.add_argument("--seed", type=int, default=9876)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ds = load_dataset("meta-math/MetaMathQA", split="train")
    rng = random.Random(args.seed)
    idx = rng.sample(range(len(ds)), args.n)
    questions = [ds[i]["query"] for i in idx]
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    llm = LLM(model=args.model, tokenizer=args.tokenizer, dtype="bfloat16",
              max_model_len=args.max_tokens + 1024, gpu_memory_utilization=0.92, max_num_seqs=256,
              limit_mm_per_prompt={"image": 0, "video": 0})
    convs = [[{"role": "user", "content": f"{INSTRUCTION}\n\nProblem:\n{q.strip()}\n"}] for q in questions]
    outs = llm.chat(convs, SamplingParams(temperature=1.0, max_tokens=args.max_tokens, seed=args.seed))
    traces, n_fin = [], 0
    for conv, out in zip(convs, outs):
        comp = out.outputs[0]
        prompt = tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
        p_ids = tok(prompt, add_special_tokens=False).input_ids
        ids = list(p_ids) + list(comp.token_ids)
        fin = comp.finish_reason == "stop"
        n_fin += fin
        traces.append({"ids": torch.tensor(ids, dtype=torch.int32), "prompt_len": len(p_ids), "finished": fin})
    torch.save({"traces": traces, "source": f"student rollouts ({args.model}) on MetaMathQA train, seed {args.seed}",
                "seed": args.seed}, args.out)
    n_tok = sum(t["ids"].numel() for t in traces)
    print(f"[onpolicy] {len(traces)} rollouts, {n_fin} finished ({n_fin / len(traces):.2%}), "
          f"{n_tok:,} tokens -> {args.out}")


if __name__ == "__main__":
    main()
