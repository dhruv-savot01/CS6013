#!/usr/bin/env python3
"""GRPO (RLVR) math fine-tuning of the *compressed* model.

Why this shape
--------------
The goal is to recover math-domain accuracy lost to compression. Reinforcement
learning with a *verifiable* reward is the right tool: for grade-school and
competition math the final answer is checkable, so no reward model is needed --
the reward is simply "did the extracted answer match". That is RLVR, and GRPO
(Shao et al., DeepSeekMath, arXiv:2402.03300) is the cheap policy-gradient
variant for it: it drops the value network and computes advantages by
normalising rewards *within a group* of samples drawn for the same prompt,
which roughly halves memory versus PPO.

Training corpus: GSM8K **train**. Deliberately not MMLU-Pro -- MMLU-Pro has no
train split, its math subset is our evaluation proxy, and the hidden
leaderboard set plausibly overlaps it, so training on it would be training on
test. GSM8K train is math-domain, has verifiable numeric answers, and is
disjoint from MATH-500 (a MATH *test* subset).

Sampling temperature is 1.0 to match the official evaluation setting, so the
policy is optimised under the distribution it will actually be graded in.

What this does NOT solve
------------------------
LoRA updates leave the quantization grid. To keep the artifact compressed, the
adapter has to be merged and the result re-quantized afterwards, which gives
back some of the gain. This script produces the RL-improved fp16 model; the
re-compression is a separate step.
"""
from __future__ import annotations

import argparse
import os
import re

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

INSTRUCTION = (
    "Solve the following mathematics problem. Reason step by step, then give "
    "the final answer on its own last line as \\boxed{ANSWER}."
)

_BOXED = re.compile(r"\\boxed\s*\{([^}]*)\}")
_NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def _gold_from_gsm8k(ans: str) -> str:
    """GSM8K gold answers end with '#### <number>'."""
    tail = ans.split("####")[-1].strip()
    return tail.replace(",", "")


def _pred_from_completion(text: str) -> str | None:
    """Prefer \\boxed{}; fall back to the last number in the text."""
    m = _BOXED.findall(text)
    if m:
        inner = m[-1].strip().replace(",", "").replace("$", "")
        nums = _NUM.findall(inner)
        if nums:
            return nums[-1].replace(",", "")
        return inner
    nums = _NUM.findall(text)
    return nums[-1].replace(",", "") if nums else None


def _num_eq(a: str | None, b: str) -> bool:
    if a is None:
        return False
    try:
        return abs(float(a) - float(b)) < 1e-4
    except ValueError:
        return a.strip() == b.strip()


def reward_correct(completions, answer, **kwargs) -> list[float]:
    """Verifiable reward: 1.0 for a correct final answer, else 0.0."""
    out = []
    for comp, gold in zip(completions, answer):
        text = comp[0]["content"] if isinstance(comp, list) else comp
        out.append(1.0 if _num_eq(_pred_from_completion(text), gold) else 0.0)
    return out


def reward_format(completions, **kwargs) -> list[float]:
    """Small shaping term for actually emitting \\boxed{...}.

    Without it the policy can be 'right' in prose while the grader's extractor
    finds nothing -- exactly the parse-rate failure mode seen in the MATH-500
    runs.
    """
    out = []
    for comp in completions:
        text = comp[0]["content"] if isinstance(comp, list) else comp
        out.append(0.2 if _BOXED.search(text) else 0.0)
    return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="path to the (restored) model to fine-tune")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--train_samples", type=int, default=2000)
    p.add_argument("--num_generations", type=int, default=4)
    p.add_argument("--per_device_batch", type=int, default=2)
    p.add_argument("--max_completion_length", type=int, default=640)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--beta", type=float, default=0.04, help="KL coefficient to the reference policy")
    p.add_argument("--lora_r", type=int, default=32)
    p.add_argument("--max_steps", type=int, default=300)
    p.add_argument("--temperature", type=float, default=1.0)
    args = p.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    ds = load_dataset("openai/gsm8k", "main", split="train")
    ds = ds.select(range(min(args.train_samples, len(ds))))

    def to_prompt(ex):
        return {
            "prompt": [
                {"role": "user", "content": f"{INSTRUCTION}\n\nProblem:\n{ex['question'].strip()}"}
            ],
            "answer": _gold_from_gsm8k(ex["answer"]),
        }

    ds = ds.map(to_prompt, remove_columns=ds.column_names)
    print(f"[grpo] {len(ds)} GSM8K-train prompts; example gold={ds[0]['answer']!r}", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True)
    model.config.use_cache = False

    # LoRA on the projections that carry the reasoning computation. The
    # linear-attention blocks use in_proj_*/out_proj rather than q/k/v/o.
    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=2 * args.lora_r,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["in_proj_qkv", "in_proj_z", "out_proj",
                        "q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )

    # Memory note: the logits tensor is
    #   batch x completion_len x vocab x 4 bytes,
    # and this model's vocab is 248,320 -- so 8 x 1536 alone is ~12 GB, which
    # OOMs an A40 before the model weights are counted. Keep the per-device
    # batch small and recover the group size with gradient accumulation.
    cfg = GRPOConfig(
        output_dir=args.output_dir,
        learning_rate=args.lr,
        beta=args.beta,
        temperature=args.temperature,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        per_device_train_batch_size=args.per_device_batch,
        gradient_accumulation_steps=max(1, args.num_generations // args.per_device_batch),
        gradient_checkpointing=True,
        max_steps=args.max_steps,
        logging_steps=1,
        save_steps=50,
        save_total_limit=2,
        bf16=True,
        report_to=[],
    )

    trainer = GRPOTrainer(
        model=model,
        args=cfg,
        train_dataset=ds,
        processing_class=tok,
        reward_funcs=[reward_correct, reward_format],
        peft_config=peft_config,
    )
    trainer.train()
    trainer.save_model(args.output_dir)
    print(f"[grpo] adapter saved to {args.output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
