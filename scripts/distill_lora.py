#!/usr/bin/env python3
"""KL-distill a low-rank recovery adapter onto a quantized student (20% tier).

Student: the dense bf16 restore of a compressed checkpoint, which is exactly the
quantized weights. It is frozen; only a rank-r LoRA on every decoder linear
trains. Teacher: the bf16 base model. Loss: forward KL(teacher || student) on
the response tokens of finished bf16 thinking traces (gen_distill_traces.py).
The traces come from MetaMathQA train questions, so MATH-500 never leaks.

Why an adapter: at ~3 b/w the failure mode is non-termination, not lost
arithmetic (docs/experiments.md). Distillation from the full-precision teacher
on its own reasoning traces is the published recovery for exactly this
(Reasoning-QAT arXiv:2601.14888; GKD arXiv:2306.13649). Low-rank structure
measured useless as *approximation* at 3.2 b/w but cheap as a trained
correction: int8 rank-16 factors on all linears cost ~0.06 b/w, and the dense
restore is simply Q + B A (LoRA, arXiv:2106.09685; QLoRA arXiv:2305.14314).

Logits over the 248k vocabulary are never materialized for a whole sequence:
the KL is computed in checkpointed chunks from the final hidden states.

    python scripts/distill_lora.py --student <restored_hf_dir> \
        --traces ~/cs6013_work/distill/traces.pt --out ~/cs6013_work/distill/run1
"""

from __future__ import annotations

import argparse
import math
import os
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        y = self.base(x)
        z = F.linear(F.linear(x.to(torch.float32), self.lora_A), self.lora_B)
        return y + (self.scale * z).to(y.dtype)


def attach_lora(model: nn.Module, rank: int, alpha: float) -> dict[str, LoRALinear]:
    wrapped = {}
    layers = model.model.layers
    for li, layer in enumerate(layers):
        for name, mod in list(layer.named_modules()):
            if isinstance(mod, nn.Linear):
                parent = layer.get_submodule(name.rsplit(".", 1)[0]) if "." in name else layer
                child = name.rsplit(".", 1)[-1]
                lora = LoRALinear(mod, rank, alpha)
                setattr(parent, child, lora)
                wrapped[f"model.language_model.layers.{li}.{name}.weight"] = lora
    return wrapped


def chunk_kl(h_s, h_t, lm_w, mask):
    """Sum of forward KL(t||s) over masked positions, for one chunk."""
    ls = F.linear(h_s, lm_w).float()
    lt = F.linear(h_t, lm_w_teacher_holder[0]).float()
    lp_s = F.log_softmax(ls, dim=-1)
    lp_t = F.log_softmax(lt, dim=-1)
    kl = (lp_t.exp() * (lp_t - lp_s)).sum(-1)
    return (kl * mask).sum()


lm_w_teacher_holder: list[torch.Tensor] = []


def chunk_ce(h_s, lm_w, tgt, mask):
    """Sum of cross-entropy on the given target tokens over masked positions (hard labels, no teacher)."""
    ls = F.linear(h_s, lm_w).float()
    return (F.cross_entropy(ls, tgt, reduction="none") * mask).sum()


def load_traces(path: str, max_len: int, rng: random.Random):
    traces = torch.load(path)["traces"]
    items = []
    for t in traces:
        ids, p = t["ids"].long(), t["prompt_len"]
        if ids.numel() <= max_len:
            items.append((ids, p))
        else:
            # keep the prompt, then a window that ends at the real end of the
            # trace half of the time: termination is what we need to teach
            if rng.random() < 0.5:
                start = ids.numel() - (max_len - p)
            else:
                start = p + rng.randrange(0, ids.numel() - max_len + 1)
            items.append((torch.cat([ids[:p], ids[start:start + max_len - p]]), p))
    return items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True)
    ap.add_argument("--teacher", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--traces", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-len", type=int, default=6144)
    ap.add_argument("--accum", type=int, default=16)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--chunk", type=int, default=1024)
    ap.add_argument("--max-steps", type=int, default=0, help="optimizer steps; 0 = from epochs")
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--loss", choices=("kl", "ce"), default="kl",
                    help="ce: cross-entropy on the trace tokens themselves (for edited traces); no teacher is loaded")
    ap.add_argument("--init-state", default="", help="start the adapter from another run's state.pt (weights only)")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda"

    teacher = None
    if args.loss == "kl":
        teacher = AutoModelForCausalLM.from_pretrained(args.teacher, dtype=torch.bfloat16).to(dev).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
    student = AutoModelForCausalLM.from_pretrained(args.student, dtype=torch.bfloat16).to(dev)
    for p in student.parameters():
        p.requires_grad_(False)
    loras = attach_lora(student, args.rank, args.alpha)
    if args.init_state:
        st0 = torch.load(args.init_state, map_location=dev)
        assert st0["rank"] == args.rank and st0["alpha"] == args.alpha, "rank/alpha must match the initial state"
        for k, m in loras.items():
            m.lora_A.data.copy_(st0["lora"][k]["A"])
            m.lora_B.data.copy_(st0["lora"][k]["B"])
        print(f"[distill] adapter initialized from {args.init_state} (step {st0.get('step')})", flush=True)
    params = [p for m in loras.values() for p in (m.lora_A, m.lora_B)]
    n_params = sum(p.numel() for p in params)
    print(f"[distill] {len(loras)} adapted linears, {n_params/1e6:.1f}M adapter params", flush=True)
    student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    student.config.use_cache = False
    student.train()

    items = load_traces(args.traces, args.max_len, rng)
    total_steps = args.max_steps or max(1, int(len(items) * args.epochs) // args.accum)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0, betas=(0.9, 0.99))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 20) * 0.5 * (1 + math.cos(math.pi * min(s, total_steps) / total_steps)))

    state_path = out / "state.pt"
    # Resuming is only safe onto the same student; refuse a stale state from another base.
    student_tag = str(Path(args.student).resolve())
    step, seen = 0, 0
    if state_path.exists():
        st = torch.load(state_path, map_location=dev)
        if st.get("student") not in (None, student_tag):
            raise SystemExit(f"{state_path} was trained on {st['student']}, not {student_tag}; use a new --out")
        for k, m in loras.items():
            m.lora_A.data.copy_(st["lora"][k]["A"])
            m.lora_B.data.copy_(st["lora"][k]["B"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        step, seen = st["step"], st["seen"]
        print(f"[distill] resumed at step {step}", flush=True)

    lm_w_s = student.lm_head.weight
    if teacher is not None:
        lm_w_teacher_holder.append(teacher.lm_head.weight)
    order = list(range(len(items)))
    rng.shuffle(order)
    t0, run_loss, run_tok = time.time(), 0.0, 0
    print(f"[distill] {len(items)} traces, {total_steps} optimizer steps x accum {args.accum}", flush=True)

    while step < total_steps:
        opt.zero_grad(set_to_none=True)
        for _ in range(args.accum):
            ids, p = items[order[seen % len(order)]]
            seen += 1
            ids = ids.to(dev).unsqueeze(0)
            mask = torch.zeros(ids.shape[1] - 1, device=dev)
            mask[p - 1:] = 1.0  # predict response tokens only
            if teacher is not None:
                with torch.no_grad():
                    h_t = teacher.model(input_ids=ids).last_hidden_state[0, :-1]
            h_s = student.model(input_ids=ids).last_hidden_state[0, :-1]
            tgt = ids[0, 1:]
            n_tok = mask.sum()
            loss = 0.0
            for c in range(0, h_s.shape[0], args.chunk):
                sl = slice(c, c + args.chunk)
                if mask[sl].sum() == 0:
                    continue
                if teacher is None:
                    loss = loss + checkpoint(chunk_ce, h_s[sl], lm_w_s, tgt[sl], mask[sl], use_reentrant=False)
                else:
                    loss = loss + checkpoint(chunk_kl, h_s[sl], h_t[sl], lm_w_s, mask[sl], use_reentrant=False)
            (loss / n_tok / args.accum).backward()
            run_loss += float(loss)
            run_tok += float(n_tok)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        step += 1
        if step % 5 == 0 or step == 1:
            el = time.time() - t0
            print(f"[distill] step {step}/{total_steps} {args.loss}/token {run_loss / max(run_tok, 1):.4f} "
                  f"lr {sched.get_last_lr()[0]:.2e} {run_tok / el:.0f} tok/s", flush=True)
            t0, run_loss, run_tok = time.time(), 0.0, 0
        if step % args.save_every == 0 or step == total_steps:
            torch.save({"lora": {k: {"A": m.lora_A.detach(), "B": m.lora_B.detach()} for k, m in loras.items()},
                        "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step, "seen": seen,
                        "rank": args.rank, "alpha": args.alpha, "student": student_tag}, state_path)
            print(f"[distill] saved step {step}", flush=True)
    print("[distill] DONE", flush=True)


if __name__ == "__main__":
    main()
