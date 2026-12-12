#!/usr/bin/env python3
"""Recovery distillation for the 10% tier: KL(bf16 teacher || quantized student).

The quantized weights stay frozen (they are the stored codes). Trainable:
  * rank-r LoRA on every quantized decoder linear (stored int8, per-row fp16
    scales; LoRA arXiv:2106.09685, QLoRA arXiv:2305.14314)
  * per-output-row gain g and per-input-column gain c on every quantized
    linear: W' = diag(g) W diag(c) + s B A  (fp16 each; ~0.008 b/w in total;
    cf. step-size training in EfficientQAT E2E-QP arXiv:2407.11062 and
    DoRA's magnitude vector arXiv:2402.09353)
  * every non-quantized decoder parameter (RMSNorm weights, dt_bias,
    A_log; conv1d stays frozen): these are already stored raw, so training them
    costs zero bits.
Teacher traces: bf16 thinking traces on MetaMathQA train questions
(scripts/gen_distill_traces.py), never MATH test problems. Loss on response
tokens only (prompt masked), full-vocabulary forward KL computed in
checkpointed chunks. Recipe follows Reasoning-QAT (arXiv:2601.14888) and
Recover-LoRA (arXiv:2606.04238): distillation from the full-precision teacher
on its own reasoning traces.

    python scripts/tenpct/recover.py --student <restored_hf_dir> \
        --traces ~/cs6013_work/distill/traces.pt --out <run_dir>
Then scripts/tenpct/pack_adapter.py folds the result into compressed.pt.
"""
from __future__ import annotations

import argparse
import math
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM


class AdaptedLinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float, gains: bool):
        super().__init__()
        self.weight = base.weight
        self.weight.requires_grad_(False)
        dev = base.weight.device
        self.rank = rank
        self.scale = alpha / max(rank, 1)
        self.gains = gains
        if gains:
            self.g = nn.Parameter(torch.ones(base.out_features, device=dev, dtype=torch.float32))
            self.c = nn.Parameter(torch.ones(base.in_features, device=dev, dtype=torch.float32))
        if rank:
            self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, device=dev, dtype=torch.float32))
            self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, device=dev, dtype=torch.float32))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        xin = x * self.c.to(x.dtype) if self.gains else x
        y = F.linear(xin, self.weight)
        if self.gains:
            y = y * self.g.to(y.dtype)
        if self.rank:
            z = F.linear(F.linear(x.to(torch.float32), self.lora_A), self.lora_B)
            y = y + (self.scale * z).to(y.dtype)
        return y


def attach(model, rank, alpha, gains):
    wrapped = {}
    for li, layer in enumerate(model.model.layers):
        for name, mod in list(layer.named_modules()):
            if isinstance(mod, nn.Linear):
                parent = layer.get_submodule(name.rsplit(".", 1)[0]) if "." in name else layer
                ad = AdaptedLinear(mod, rank, alpha, gains)
                setattr(parent, name.rsplit(".", 1)[-1], ad)
                wrapped[f"model.language_model.layers.{li}.{name}.weight"] = ad
    return wrapped


_teacher_lm: list[torch.Tensor] = []


def chunk_kl(h_s, h_t, lm_w, mask):
    lp_s = F.log_softmax(F.linear(h_s, lm_w).float(), dim=-1)
    lp_t = F.log_softmax(F.linear(h_t, _teacher_lm[0]).float(), dim=-1)
    return ((lp_t.exp() * (lp_t - lp_s)).sum(-1) * mask).sum()


def chunk_dkl(h_s, h_t, lm_w, mask, topk=20, eps=1e-8):
    """Dynamic KL (OnQ, arXiv:2610.29378; loss follows github.com/Boyuannz/onq union_kl.py, Apache-2.0).

    Per candidate: a * p * log(p/q) + (1-a) * q * log(q/p), with a = stop_grad(p / (p + q)), so
    forward KL dominates where the student underpredicts and reverse KL where it overpredicts.
    Candidates: teacher top-k, student top-k and one bucket for all other tokens.
    """
    z_s = F.linear(h_s, lm_w).float()
    with torch.no_grad():
        lp_all = F.log_softmax(F.linear(h_t, _teacher_lm[0]).float(), dim=-1)
        ids = torch.cat([lp_all.topk(topk, -1).indices, z_s.detach().topk(topk, -1).indices], -1).sort(-1).values
        valid = torch.ones_like(ids, dtype=torch.bool)
        valid[:, 1:] = ids[:, 1:] != ids[:, :-1]
        chosen = torch.zeros_like(lp_all, dtype=torch.bool).scatter_(-1, ids, True)
        cats = torch.cat([valid, torch.ones_like(valid[:, :1])], -1)
        lp = torch.cat([lp_all.gather(-1, ids), torch.logsumexp(lp_all.masked_fill(chosen, -torch.inf), -1, keepdim=True)], -1)
        raw = lp.double().exp().masked_fill(~cats, 0)
        p = (raw + eps * cats) / (raw.sum(-1, keepdim=True) + eps * cats.sum(-1, keepdim=True))
        log_p = p.masked_fill(~cats, 1).log().float()
        p = p.float()
    lq_all = F.log_softmax(z_s, dim=-1)
    log_q = torch.cat([lq_all.gather(-1, ids), torch.logsumexp(lq_all.masked_fill(chosen, -torch.inf), -1, keepdim=True)], -1)
    delta = (log_p - log_q).masked_fill(~cats, 0)
    a = torch.sigmoid(delta).detach()
    q = log_q.exp().masked_fill(~cats, 0)
    return (((a * p * delta - (1 - a) * q * delta)).sum(-1) * mask).sum()


def chunk_ce(h_s, lm_w, tgt, mask):
    """Cross-entropy on the trace tokens themselves (hard labels, for edited traces); no teacher."""
    return (F.cross_entropy(F.linear(h_s, lm_w).float(), tgt, reduction="none") * mask).sum()


LOSSES = {"fkl": chunk_kl, "dkl": chunk_dkl, "ce": chunk_ce}


def load_traces(paths, max_len, rng, limit):
    """``paths``: comma-separated trace files, optionally ``file:N`` to take N
    random traces from that file. Mixed and shuffled."""
    traces = []
    for spec in paths.split(","):
        path, _, n = spec.partition(":")
        tr = torch.load(path)["traces"]
        rng.shuffle(tr)
        traces += tr[:int(n)] if n else tr
    rng.shuffle(traces)
    if limit:
        traces = traces[:limit]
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


def free_param_names(model):
    """Non-linear, non-embedding decoder params (stored raw in compressed.pt)."""
    out = []
    for n, p in model.named_parameters():
        if n.startswith("model.layers.") or n == "model.norm.weight":
            if not n.endswith(".weight") or "norm" in n:  # conv1d stays bf16-frozen (dtype)
                out.append(n)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True)
    ap.add_argument("--teacher", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--traces", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rank", type=int, default=12)
    ap.add_argument("--alpha", type=float, default=24.0)
    ap.add_argument("--compressed", default="", help="compressed.pt: init free params at stored precision")
    ap.add_argument("--init-state", default="", help="start from a previous run's state.pt")
    ap.add_argument("--no-gains", action="store_true")
    ap.add_argument("--no-free", action="store_true")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-gain", type=float, default=5e-4)
    ap.add_argument("--lr-free", type=float, default=5e-5)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--accum", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="use only this many traces")
    ap.add_argument("--max-steps", type=int, default=200)
    ap.add_argument("--minutes", type=float, default=0, help="stop (and save) after this wall time")
    ap.add_argument("--chunk", type=int, default=1024)
    ap.add_argument("--save-every", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--loss", choices=sorted(LOSSES), default="fkl")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    t_start = time.time()
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = args.device

    teacher = None
    if args.loss != "ce":
        teacher = AutoModelForCausalLM.from_pretrained(args.teacher, dtype=torch.bfloat16).to(dev).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
    student = AutoModelForCausalLM.from_pretrained(args.student, dtype=torch.bfloat16).to(dev)
    for p in student.parameters():
        p.requires_grad_(False)
    free = [] if args.no_free else free_param_names(student)
    free_params = dict(student.named_parameters())
    stored = {}
    if args.compressed:
        stored = torch.load(args.compressed, map_location="cpu", weights_only=False)["state_dict"]
    free_t = []
    for n in free:
        p = free_params[n]
        src = stored.get("model.language_model." + n[len("model."):])
        p.data = (src.to(dev) if src is not None else p.data).float()  # train in fp32
        p.requires_grad_(True)
        free_t.append(p)
    ads = attach(student, args.rank, args.alpha, not args.no_gains)
    if args.init_state:
        st0 = torch.load(args.init_state, map_location="cpu")
        for k, m in ads.items():
            f = st0["adapters"][k]
            if m.rank and "A" in f:
                m.lora_A.data.copy_(f["A"]); m.lora_B.data.copy_(f["B"])
            if m.gains and "g" in f:
                m.g.data.copy_(f["g"]); m.c.data.copy_(f["c"])
        for n in free:
            free_params[n].data.copy_(st0["free"]["model.language_model." + n[len("model."):]].to(dev))
        print(f"[recover] initialized from {args.init_state} (step {st0['step']})", flush=True)
    lora_p = [p for m in ads.values() if m.rank for p in (m.lora_A, m.lora_B)]
    gain_p = [p for m in ads.values() if m.gains for p in (m.g, m.c)]
    groups = [g for g in ({"params": lora_p, "lr": args.lr}, {"params": gain_p, "lr": args.lr_gain},
                          {"params": free_t, "lr": args.lr_free}) if g["params"]]
    n_tr = sum(p.numel() for g in groups for p in g["params"])
    print(f"[recover] {len(ads)} linears, rank {args.rank}, gains {not args.no_gains}, "
          f"{len(free_t)} free tensors; {n_tr / 1e6:.2f}M trainable", flush=True)
    student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    student.config.use_cache = False
    student.train()

    items = load_traces(args.traces, args.max_len, rng, args.limit)
    total = args.max_steps
    opt = torch.optim.AdamW(groups, weight_decay=0.0, betas=(0.9, 0.99))
    def progress(s):
        frac = s / total
        if args.minutes:
            frac = max(frac, (time.time() - t_start - t_setup[0]) / 60 / max(args.minutes - t_setup[0] / 60, 1))
        return min(frac, 1.0)

    t_setup = [time.time() - t_start]
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 10) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress(s)))))
    lm_w = student.lm_head.weight
    if teacher is not None:
        _teacher_lm.append(teacher.lm_head.weight)

    def save(step, seen):
        st = {"rank": args.rank, "alpha": args.alpha, "step": step, "seen": seen,
              "adapters": {k: {**({"A": m.lora_A.detach().cpu(), "B": m.lora_B.detach().cpu()} if m.rank else {}),
                               **({"g": m.g.detach().cpu(), "c": m.c.detach().cpu()} if m.gains else {})}
                           for k, m in ads.items()},
              "free": {("model.language_model." + n[len("model."):]): free_params[n].detach().cpu() for n in free}}
        torch.save(st, out / "state.pt")

    step, seen = 0, 0
    t0, run_loss, run_tok = time.time(), 0.0, 0.0
    print(f"[recover] {len(items)} sequences, {total} steps x accum {args.accum}", flush=True)
    while step < total:
        opt.zero_grad(set_to_none=True)
        for _ in range(args.accum):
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
            for c in range(0, h_s.shape[0], args.chunk):
                sl = slice(c, c + args.chunk)
                if mask[sl].sum() == 0:
                    continue
                if teacher is None:
                    loss = loss + checkpoint(chunk_ce, h_s[sl], lm_w, tgt[sl], mask[sl], use_reentrant=False)
                else:
                    loss = loss + checkpoint(LOSSES[args.loss], h_s[sl], h_t[sl], lm_w, mask[sl], use_reentrant=False)
            n_tok = float(mask.sum())
            (loss / max(n_tok, 1.0) / args.accum).backward()
            run_loss += float(loss)
            run_tok += n_tok
        torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], 1.0)
        opt.step()
        sched.step()
        step += 1
        if step % 5 == 0 or step == 1:
            el = time.time() - t0
            print(f"[recover] step {step}/{total} {args.loss}/token {run_loss / max(run_tok, 1):.4f} "
                  f"lr {sched.get_last_lr()[0]:.2e} {run_tok / el:.0f} tok/s "
                  f"elapsed {(time.time() - t_start) / 60:.1f} min", flush=True)
            t0, run_loss, run_tok = time.time(), 0.0, 0.0
        if step % args.save_every == 0:
            save(step, seen)
        if args.minutes and progress(step) >= 1.0:
            print(f"[recover] time budget reached at step {step}", flush=True)
            break
    save(step, seen)
    print("[recover] DONE", flush=True)


if __name__ == "__main__":
    main()
