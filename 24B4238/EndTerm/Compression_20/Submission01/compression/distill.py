"""Train the rank-8 LoRA on the quantized student in stages (KL recovery, then cross-entropy fine-tuning).

The student is the dense bf16 restore of the quantized checkpoint. It is frozen, and only a rank-r LoRA on
every decoder linear trains. The same adapter is carried from one stage to the next:

1. Recovery: forward KL(teacher || student) on the response tokens of finished bf16 thinking traces
   (MetaMathQA train questions), with the base model at --checkpoint_path as the teacher.
2. Concise: cross-entropy on bf16 traces whose thinking is cut after the first statement of the final answer
   (MATH train levels 4-5), which teaches stopping at the answer instead of re-verifying.
3. Curriculum (optional, CURRICULUM below): cross-entropy on correct Qwen3.5-27B traces for problems from
   a pool decontaminated against AIME 2024/2025 and HMMT Feb 2025. Stage 1 is problems the quantized model
   already solves every time, stage 2 those it solves sometimes.

These are the settings and the code path of the evaluated build (scripts/distill_lora.py in the project
repo): the trace windowing, the shuffle and the learning-rate schedule are the same.
"""

from __future__ import annotations

import math
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM

HERE = Path(__file__).parent
RANK = 8
ALPHA = 16.0
ACCUM = 16
CHUNK = 1024
CURRICULUM = False  # the evaluated curriculum stages (cur20_full_s2) tied with concise20 and truncated more

# (name, traces, loss, lr, max_steps (0 = one epoch), max_len, seed)
STAGES = [
    ("recovery", "distill_traces.pt", "kl", 2e-4, 600, 6144, 0),
    ("concise", "concise_traces.pt", "ce", 5e-5, 60, 10240, 0),
]
if CURRICULUM:
    STAGES += [
        ("curriculum-1", "curriculum_stage1.pt", "ce", 5e-5, 0, 12288, 1),
        ("curriculum-2", "curriculum_stage2.pt", "ce", 5e-5, 0, 12288, 2),
    ]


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


def _attach_lora(model: nn.Module, rank: int, alpha: float) -> dict[str, LoRALinear]:
    wrapped = {}
    for li, layer in enumerate(model.model.layers):
        for name, mod in list(layer.named_modules()):
            if isinstance(mod, nn.Linear):
                parent = layer.get_submodule(name.rsplit(".", 1)[0]) if "." in name else layer
                lora = LoRALinear(mod, rank, alpha)
                setattr(parent, name.rsplit(".", 1)[-1], lora)
                wrapped[f"model.language_model.layers.{li}.{name}.weight"] = lora
    return wrapped


def _chunk_kl(h_s, h_t, lm_s, lm_t, mask):
    lp_s = F.log_softmax(F.linear(h_s, lm_s).float(), dim=-1)
    lp_t = F.log_softmax(F.linear(h_t, lm_t).float(), dim=-1)
    return ((lp_t.exp() * (lp_t - lp_s)).sum(-1) * mask).sum()


def _chunk_ce(h_s, lm_s, tgt, mask):
    return (F.cross_entropy(F.linear(h_s, lm_s).float(), tgt, reduction="none") * mask).sum()


def _load_traces(path: Path, max_len: int, rng: random.Random):
    items = []
    for t in torch.load(path)["traces"]:
        ids, p = t["ids"].long(), t["prompt_len"]
        if ids.numel() <= max_len:
            items.append((ids, p))
        else:
            # keep the prompt, then a window that ends at the real end of the trace half of the time
            if rng.random() < 0.5:
                start = ids.numel() - (max_len - p)
            else:
                start = p + rng.randrange(0, ids.numel() - max_len + 1)
            items.append((torch.cat([ids[:p], ids[start:start + max_len - p]]), p))
    return items


def _train_stage(student, teacher, loras, stage) -> None:
    name, traces, loss_kind, lr, max_steps, max_len, seed = stage
    torch.manual_seed(seed)
    rng = random.Random(seed)
    dev = "cuda"
    items = _load_traces(HERE / traces, max_len, rng)
    total = max_steps or max(1, len(items) // ACCUM)
    params = [p for m in loras.values() for p in (m.lora_A, m.lora_B)]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0, betas=(0.9, 0.99))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 20) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    order = list(range(len(items)))
    rng.shuffle(order)
    lm_s = student.lm_head.weight
    lm_t = teacher.lm_head.weight if teacher is not None else None
    print(f"[distill] stage {name}: {len(items)} traces, {total} steps x accum {ACCUM}, {loss_kind}, lr {lr}",
          flush=True)
    seen, t0, run_loss, run_tok = 0, time.time(), 0.0, 0.0
    for step in range(1, total + 1):
        opt.zero_grad(set_to_none=True)
        for _ in range(ACCUM):
            ids, p = items[order[seen % len(order)]]
            seen += 1
            ids = ids.to(dev).unsqueeze(0)
            mask = torch.zeros(ids.shape[1] - 1, device=dev)
            mask[p - 1:] = 1.0  # response tokens only
            h_t = None
            if loss_kind == "kl":
                with torch.no_grad():
                    h_t = teacher.model(input_ids=ids).last_hidden_state[0, :-1]
            h_s = student.model(input_ids=ids).last_hidden_state[0, :-1]
            tgt = ids[0, 1:]
            n_tok = mask.sum()
            loss = 0.0
            for c in range(0, h_s.shape[0], CHUNK):
                sl = slice(c, c + CHUNK)
                if mask[sl].sum() == 0:
                    continue
                if loss_kind == "kl":
                    loss = loss + checkpoint(_chunk_kl, h_s[sl], h_t[sl], lm_s, lm_t, mask[sl], use_reentrant=False)
                else:
                    loss = loss + checkpoint(_chunk_ce, h_s[sl], lm_s, tgt[sl], mask[sl], use_reentrant=False)
            (loss / n_tok / ACCUM).backward()
            run_loss += float(loss)
            run_tok += float(n_tok)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if step % 5 == 0 or step == 1 or step == total:
            print(f"[distill] {name} step {step}/{total} {loss_kind}/token {run_loss / max(run_tok, 1):.4f} "
                  f"({run_tok / (time.time() - t0):.0f} tok/s)", flush=True)
            t0, run_loss, run_tok = time.time(), 0.0, 0.0


def distill_lora(student_dir: str, teacher_dir: str) -> dict:
    """Train the adapter through all STAGES; return {name: {"A": [r, in], "B": [out, r]}} plus rank/alpha."""
    dev = "cuda"
    torch.manual_seed(STAGES[0][-1])
    teacher = AutoModelForCausalLM.from_pretrained(teacher_dir, dtype=torch.bfloat16).to(dev).eval()
    student = AutoModelForCausalLM.from_pretrained(student_dir, dtype=torch.bfloat16).to(dev)
    for p in list(teacher.parameters()) + list(student.parameters()):
        p.requires_grad_(False)
    loras = _attach_lora(student, RANK, ALPHA)
    student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    student.config.use_cache = False
    student.train()
    for stage in STAGES:
        _train_stage(student, teacher, loras, stage)
        if stage[2] == "kl" and not any(s[2] == "kl" for s in STAGES[STAGES.index(stage) + 1:]):
            del teacher  # the cross-entropy stages need no teacher
            teacher = None
            torch.cuda.empty_cache()
    out = {"rank": RANK, "alpha": ALPHA,
           "lora": {k: {"A": m.lora_A.detach().cpu(), "B": m.lora_B.detach().cpu()} for k, m in loras.items()}}
    del student
    torch.cuda.empty_cache()
    return out
