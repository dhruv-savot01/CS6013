"""Recovery stage: KL-distil a rank-8 LoRA onto the quantized student.

Student: the dense bf16 restore of the quantized checkpoint (frozen); only a
rank-r LoRA on every decoder linear trains. Teacher: the bf16 base model at
``--checkpoint_path``. Loss: forward KL(teacher || student) on the response
tokens of finished bf16 thinking traces, shipped as ``distill_traces.pt``
next to this file (5,395 traces on MetaMathQA *train* questions; no MATH
test problems). Logits over the 248k vocabulary are computed in checkpointed
chunks, never for a whole sequence at once.

Sources: LoRA (arXiv:2106.09685); QLoRA (arXiv:2305.14314); distillation from
the full-precision teacher on its own reasoning traces (Reasoning-QAT,
arXiv:2601.14888; GKD, arXiv:2306.13649).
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

TRACES = Path(__file__).with_name("distill_traces.pt")

# Settings of the evaluated build.
RANK = 8
ALPHA = 32.0
LR = 2e-4
MAX_LEN = 6144
ACCUM = 16
STEPS = 100
CHUNK = 1024
SEED = 0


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


def _chunk_kl(h_s, h_t, lm_w_s, lm_w_t, mask):
    lp_s = F.log_softmax(F.linear(h_s, lm_w_s).float(), dim=-1)
    lp_t = F.log_softmax(F.linear(h_t, lm_w_t).float(), dim=-1)
    return ((lp_t.exp() * (lp_t - lp_s)).sum(-1) * mask).sum()


def _load_traces(max_len: int, rng: random.Random):
    items = []
    for t in torch.load(TRACES)["traces"]:
        ids, p = t["ids"].long(), t["prompt_len"]
        if ids.numel() <= max_len:
            items.append((ids, p))
        else:
            # keep the prompt; half the windows end at the real end of the
            # trace, so the adapter also learns to terminate
            if rng.random() < 0.5:
                start = ids.numel() - (max_len - p)
            else:
                start = p + rng.randrange(0, ids.numel() - max_len + 1)
            items.append((torch.cat([ids[:p], ids[start:start + max_len - p]]), p))
    return items


def distill_lora(student_dir: str, teacher_dir: str) -> dict:
    """Train the adapter; return {name: {"A": [r, in], "B": [out, r]}} plus rank/alpha."""
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    dev = "cuda"
    teacher = AutoModelForCausalLM.from_pretrained(teacher_dir, dtype=torch.bfloat16).to(dev).eval()
    student = AutoModelForCausalLM.from_pretrained(student_dir, dtype=torch.bfloat16).to(dev)
    for p in list(teacher.parameters()) + list(student.parameters()):
        p.requires_grad_(False)
    loras = _attach_lora(student, RANK, ALPHA)
    params = [p for m in loras.values() for p in (m.lora_A, m.lora_B)]
    student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    student.config.use_cache = False
    student.train()

    items = _load_traces(MAX_LEN, rng)
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0, betas=(0.9, 0.99))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 20) * 0.5 * (1 + math.cos(math.pi * min(s, STEPS) / STEPS)))
    order = list(range(len(items)))
    rng.shuffle(order)
    lm_s, lm_t = student.lm_head.weight, teacher.lm_head.weight
    print(f"[distill] {len(loras)} adapted linears, {len(items)} traces, {STEPS} steps x accum {ACCUM}", flush=True)

    seen, t0, run_loss, run_tok = 0, time.time(), 0.0, 0.0
    for step in range(1, STEPS + 1):
        opt.zero_grad(set_to_none=True)
        for _ in range(ACCUM):
            ids, p = items[order[seen % len(order)]]
            seen += 1
            ids = ids.to(dev).unsqueeze(0)
            mask = torch.zeros(ids.shape[1] - 1, device=dev)
            mask[p - 1:] = 1.0  # response tokens only
            with torch.no_grad():
                h_t = teacher.model(input_ids=ids).last_hidden_state[0, :-1]
            h_s = student.model(input_ids=ids).last_hidden_state[0, :-1]
            n_tok = mask.sum()
            loss = 0.0
            for c in range(0, h_s.shape[0], CHUNK):
                sl = slice(c, c + CHUNK)
                if mask[sl].sum() == 0:
                    continue
                loss = loss + checkpoint(_chunk_kl, h_s[sl], h_t[sl], lm_s, lm_t, mask[sl], use_reentrant=False)
            (loss / n_tok / ACCUM).backward()
            run_loss += float(loss)
            run_tok += float(n_tok)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if step % 5 == 0 or step == 1:
            print(f"[distill] step {step}/{STEPS} kl/token {run_loss / max(run_tok, 1):.4f} "
                  f"({run_tok / (time.time() - t0):.0f} tok/s)", flush=True)
            t0, run_loss, run_tok = time.time(), 0.0, 0.0

    out = {"rank": RANK, "alpha": ALPHA,
           "lora": {k: {"A": m.lora_A.detach().cpu(), "B": m.lora_B.detach().cpu()} for k, m in loras.items()}}
    del teacher, student
    torch.cuda.empty_cache()
    return out
