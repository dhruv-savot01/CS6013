"""Recovery stage: KL(bf16 teacher || quantized student) distillation.

The quantized weights stay frozen (they are the stored codes). Trainable:
  * a rank-16 LoRA on every quantized decoder linear (stored int8 with per-row
    fp16 scales; LoRA arXiv:2106.09685, QLoRA arXiv:2305.14314);
  * a per-output-row gain g and per-input-column gain c on every quantized
    linear: W' = diag(g) W diag(c) + s B A (fp16; cf. EfficientQAT E2E-QP
    arXiv:2407.11062 and DoRA's magnitude vector arXiv:2402.09353);
  * every non-quantized decoder parameter (RMSNorm weights, dt_bias, A_log),
    which is stored raw anyway, so training it costs no bits.
Teacher data: ``distill_traces.pt`` next to this file, 5,395 bf16 thinking
traces on MetaMathQA *train* questions (no MATH test problems). The loss is
on response tokens only; the full-vocabulary KL is computed in checkpointed chunks.
Recipe after Reasoning-QAT (arXiv:2601.14888) and Recover-LoRA (arXiv:2606.04238).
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
ACCUM = 16
CHUNK = 1024


class AdaptedLinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.weight = base.weight
        self.weight.requires_grad_(False)
        dev = base.weight.device
        self.scale = alpha / rank
        self.g = nn.Parameter(torch.ones(base.out_features, device=dev, dtype=torch.float32))
        self.c = nn.Parameter(torch.ones(base.in_features, device=dev, dtype=torch.float32))
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        y = F.linear(x * self.c.to(x.dtype), self.weight) * self.g.to(x.dtype)
        z = F.linear(F.linear(x.to(torch.float32), self.lora_A), self.lora_B)
        return y + (self.scale * z).to(y.dtype)


def _attach(model, rank, alpha):
    wrapped = {}
    for li, layer in enumerate(model.model.layers):
        for name, mod in list(layer.named_modules()):
            if isinstance(mod, nn.Linear):
                parent = layer.get_submodule(name.rsplit(".", 1)[0]) if "." in name else layer
                ad = AdaptedLinear(mod, rank, alpha)
                setattr(parent, name.rsplit(".", 1)[-1], ad)
                wrapped[f"model.language_model.layers.{li}.{name}.weight"] = ad
    return wrapped


def _chunk_kl(h_s, h_t, lm_s, lm_t, mask):
    lp_s = F.log_softmax(F.linear(h_s, lm_s).float(), dim=-1)
    lp_t = F.log_softmax(F.linear(h_t, lm_t).float(), dim=-1)
    return ((lp_t.exp() * (lp_t - lp_s)).sum(-1) * mask).sum()


def _load_traces(files, max_len, rng):
    traces = []
    for name in files:  # each file shuffled, then the mix (as recover.py in the project repo)
        # a list of names is one logical file split into parts (GitHub's 100 MB file limit): concatenated in order
        parts = name if isinstance(name, (list, tuple)) else [name]
        tr = [t for part in parts for t in torch.load(HERE / part)["traces"]]
        rng.shuffle(tr)
        traces += tr
    rng.shuffle(traces)
    items = []
    for t in traces:
        ids, p = t["ids"].long(), t["prompt_len"]
        if ids.numel() <= max_len:
            items.append((ids, p))
        else:
            # prompt + a window that ends at the real end half the time
            # (termination is the failure mode to fix)
            if rng.random() < 0.5:
                start = ids.numel() - (max_len - p)
            else:
                start = p + rng.randrange(0, ids.numel() - max_len + 1)
            items.append((torch.cat([ids[:p], ids[start:start + max_len - p]]), p))
    return items


def _chunk_ce(h_s, lm_s, tgt, mask):
    """Cross-entropy on the trace tokens themselves (hard labels); no teacher."""
    return (F.cross_entropy(F.linear(h_s, lm_s).float(), tgt, reduction="none") * mask).sum()


def _free_param_names(model):
    """Non-linear decoder params (norms, dt_bias, A_log), stored raw in compressed.pt."""
    out = []
    for n, _ in model.named_parameters():
        if n.startswith("model.layers.") or n == "model.norm.weight":
            if not n.endswith(".weight") or "norm" in n:  # conv1d stays frozen
                out.append(n)
    return out


def recover(student_dir: str, teacher_dir: str, stored: dict, cfg: dict, init: dict | None = None) -> dict:
    """Train one set of recovery parameters on the restored quantized student.

    ``stored`` is the compressed state_dict (free params start from their stored precision); ``init`` an optional
    earlier state to start from. ``cfg``: name, rank, alpha, lr, lr_gain, lr_free, max_len, steps, seed,
    traces (file names next to this module), loss ("kl" against the base model, or "ce" on the traces).
    Returns a state dict for ``adapter.pack_adapter`` / ``soup.soup``."""
    RANK, ALPHA, STEPS, SEED = cfg["rank"], cfg["alpha"], cfg["steps"], cfg["seed"]
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    dev = "cuda"
    teacher = None
    if cfg["loss"] == "kl":
        teacher = AutoModelForCausalLM.from_pretrained(teacher_dir, dtype=torch.bfloat16).to(dev).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
    student = AutoModelForCausalLM.from_pretrained(student_dir, dtype=torch.bfloat16).to(dev)
    for p in student.parameters():
        p.requires_grad_(False)

    free = _free_param_names(student)
    named = dict(student.named_parameters())
    free_t = []
    for n in free:
        p = named[n]
        src = stored.get("model.language_model." + n[len("model."):])
        p.data = (src.to(dev) if src is not None else p.data).float()  # train in fp32
        p.requires_grad_(True)
        free_t.append(p)
    ads = _attach(student, RANK, ALPHA)
    if init is not None:
        for k, m in ads.items():
            f = init["adapters"][k]
            m.lora_A.data.copy_(f["A"])
            m.lora_B.data.copy_(f["B"])
            m.g.data.copy_(f["g"])
            m.c.data.copy_(f["c"])
        for n in free:
            named[n].data.copy_(init["free"]["model.language_model." + n[len("model."):]].to(dev))
    groups = [{"params": [p for m in ads.values() for p in (m.lora_A, m.lora_B)], "lr": cfg["lr"]},
              {"params": [p for m in ads.values() for p in (m.g, m.c)], "lr": cfg["lr_gain"]},
              {"params": free_t, "lr": cfg["lr_free"]}]
    student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    student.config.use_cache = False
    student.train()

    items = _load_traces(cfg["traces"], cfg["max_len"], rng)
    opt = torch.optim.AdamW(groups, weight_decay=0.0, betas=(0.9, 0.99))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 10) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(s / STEPS, 1.0)))))
    lm_s = student.lm_head.weight
    lm_t = teacher.lm_head.weight if teacher is not None else None
    print(f"[recover] {cfg['name']}: {len(ads)} linears, rank {RANK}, {len(free_t)} free tensors, "
          f"{len(items)} sequences, {STEPS} steps x accum {ACCUM}, loss {cfg['loss']}", flush=True)

    seen, t0, run_loss, run_tok = 0, time.time(), 0.0, 0.0
    params = [p for g in groups for p in g["params"]]
    for step in range(1, STEPS + 1):
        opt.zero_grad(set_to_none=True)
        for _ in range(ACCUM):
            ids, p = items[seen % len(items)]
            seen += 1
            ids = ids.to(dev).unsqueeze(0)
            mask = torch.zeros(ids.shape[1] - 1, device=dev)
            mask[p - 1:] = 1.0
            if teacher is not None:
                with torch.no_grad():
                    h_t = teacher.model(input_ids=ids).last_hidden_state[0, :-1]
            h_s = student.model(input_ids=ids).last_hidden_state[0, :-1]
            tgt = ids[0, 1:]
            loss = 0.0
            for c in range(0, h_s.shape[0], CHUNK):
                sl = slice(c, c + CHUNK)
                if mask[sl].sum() == 0:
                    continue
                if teacher is None:
                    loss = loss + checkpoint(_chunk_ce, h_s[sl], lm_s, tgt[sl], mask[sl], use_reentrant=False)
                else:
                    loss = loss + checkpoint(_chunk_kl, h_s[sl], h_t[sl], lm_s, lm_t, mask[sl], use_reentrant=False)
            n_tok = float(mask.sum())
            (loss / max(n_tok, 1.0) / ACCUM).backward()
            run_loss += float(loss)
            run_tok += n_tok
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if step % 5 == 0 or step == 1:
            print(f"[recover] {cfg['name']} step {step}/{STEPS} {cfg['loss']}/token {run_loss / max(run_tok, 1):.4f} "
                  f"({run_tok / (time.time() - t0):.0f} tok/s)", flush=True)
            t0, run_loss, run_tok = time.time(), 0.0, 0.0

    state = {"rank": RANK, "alpha": ALPHA, "step": STEPS,
             "adapters": {k: {"A": m.lora_A.detach().cpu(), "B": m.lora_B.detach().cpu(),
                              "g": m.g.detach().cpu(), "c": m.c.detach().cpu()} for k, m in ads.items()},
             "free": {("model.language_model." + n[len("model."):]): named[n].detach().cpu() for n in free}}
    del teacher, student
    torch.cuda.empty_cache()
    return state
