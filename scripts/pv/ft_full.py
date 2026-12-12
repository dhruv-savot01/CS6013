#!/usr/bin/env python3
"""Continuous step of the PV-style loop for the 10% tier: full-weight KL distillation of a restored student.

PV-Tuning (Malinovskii et al., arXiv:2405.14852) alternates a continuous step (train the weights as if they were
free) with a discrete step (project back onto the quantized code space). Here the continuous step updates every
parameter of every decoder layer of the restored 10% model (quantized weights + merged recovery adapter), with
full backpropagation, forward KL(bf16 teacher || student) on response tokens of the bf16 MetaMathQA-train traces.
The discrete step is a fresh GPTQ/LDLQ trellis quantization of the result with the same rates and pruning
(scripts/pv/run_pv.sh): Hessian-weighted projection onto the codes, starting from a point that already lies on
them, so only the trained change has to survive the rounding.

FSDP2 across all GPUs of the node (torchrun): decoder layers are sharded with fp32 master weights and AdamW state,
compute in bf16. Embedding / lm_head / final norm stay frozen and replicated. The teacher is replicated on each GPU.

    torchrun --nproc_per_node 4 scripts/pv/ft_full.py --student ~/cs6013_work/nl/t10_P75_R_hf \
        --out ~/cs6013_work/pv/ft1 --lr 1e-5 --steps 400
"""
import argparse
import datetime
import json
import math
import os
import random
import struct
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM

ap = argparse.ArgumentParser()
ap.add_argument("--student", required=True, help="restored HF dir (multimodal format)")
ap.add_argument("--teacher", default="Qwen/Qwen3.5-4B")
ap.add_argument("--traces", default=os.path.expanduser("~/cs6013_work/distill/traces.pt"))
ap.add_argument("--out", required=True)
ap.add_argument("--lr", type=float, default=1e-5)
ap.add_argument("--steps", type=int, default=400)
ap.add_argument("--batch", type=int, default=16, help="sequences per optimizer step, over all ranks")
ap.add_argument("--max-len", type=int, default=4096)
ap.add_argument("--chunk", type=int, default=1024)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--minutes", type=float, default=0, help="stop early (and save) after this wall time")
args = ap.parse_args()

dist.init_process_group("nccl", timeout=datetime.timedelta(hours=2))  # rank 0 writes ~9 GB at the end
rank, world = dist.get_rank(), dist.get_world_size()
torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
dev = torch.device("cuda")
torch.manual_seed(args.seed)
log = (lambda *a: print(*a, flush=True)) if rank == 0 else (lambda *a: None)

teacher = AutoModelForCausalLM.from_pretrained(args.teacher, dtype=torch.bfloat16).to(dev).eval()
for p in teacher.parameters():
    p.requires_grad_(False)
student = AutoModelForCausalLM.from_pretrained(args.student, dtype=torch.float32).to(dev)
for mod in (student.model.embed_tokens, student.model.norm, student.lm_head):
    mod.to(torch.bfloat16)
    for p in mod.parameters():
        p.requires_grad_(False)
mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
for layer in student.model.layers:
    fully_shard(layer, mp_policy=mp)
torch.cuda.empty_cache()
student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
student.config.use_cache = False
student.train()
params = [p for p in student.model.layers.parameters() if p.requires_grad]
n_par = sum(p.numel() for p in params)  # local shard sizes
log(f"[ft] world {world}, trainable params (all ranks) ~{n_par * world / 1e9:.2f}B, lr {args.lr}, {args.steps} steps")

# traces: same windowing as scripts/distill_lora.py
rng = random.Random(args.seed)
items = []
for t in torch.load(args.traces)["traces"]:
    ids, p = t["ids"].long(), t["prompt_len"]
    if ids.numel() > args.max_len:
        start = ids.numel() - (args.max_len - p) if rng.random() < 0.5 else p + rng.randrange(0, ids.numel() - args.max_len + 1)
        ids = torch.cat([ids[:p], ids[start:start + args.max_len - p]])
    items.append((ids, p))
order = list(range(len(items)))
rng.shuffle(order)
per_rank = args.batch // world
assert per_rank * world == args.batch

opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0, betas=(0.9, 0.99))
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: min(1.0, (s + 1) / 20) * 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps)))
lm_s, lm_t = student.lm_head.weight, teacher.lm_head.weight


def chunk_kl(h_s, h_t, mask):
    lp_s = F.log_softmax(F.linear(h_s, lm_s).float(), -1)
    lp_t = F.log_softmax(F.linear(h_t, lm_t).float(), -1)
    return ((lp_t.exp() * (lp_t - lp_s)).sum(-1) * mask).sum()


t0, seen = time.time(), 0
for step in range(1, args.steps + 1):
    opt.zero_grad(set_to_none=True)
    loss_sum = torch.zeros(2, device=dev)
    batch = [items[order[(seen + rank * per_rank + j) % len(order)]] for j in range(per_rank)]
    seen += args.batch
    # normalize by the tokens of the whole global batch so every token weighs the same
    ntok_local = torch.tensor(float(sum(ids.numel() - p for ids, p in batch)), device=dev)
    ntok = ntok_local.clone()
    dist.all_reduce(ntok)
    for ids, p in batch:
        ids = ids.to(dev).unsqueeze(0)
        mask = torch.zeros(ids.shape[1] - 1, device=dev)
        mask[p - 1:] = 1.0
        with torch.no_grad():
            h_t = teacher.model(input_ids=ids).last_hidden_state[0, :-1]
        h_s = student.model(input_ids=ids).last_hidden_state[0, :-1]
        loss = 0.0
        for c in range(0, h_s.shape[0], args.chunk):
            sl = slice(c, c + args.chunk)
            if mask[sl].sum() > 0:
                loss = loss + checkpoint(chunk_kl, h_s[sl], h_t[sl], mask[sl], use_reentrant=False)
        (loss * world / ntok).backward()  # FSDP averages gradients over ranks
        loss_sum += torch.stack([loss.detach(), mask.sum()])
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    sched.step()
    dist.all_reduce(loss_sum)
    if step % 5 == 0 or step == 1:
        el = time.time() - t0
        log(f"[ft] step {step}/{args.steps} kl/token {float(loss_sum[0] / loss_sum[1]):.4f} "
            f"lr {sched.get_last_lr()[0]:.2e} {el / 60:.1f} min", )
    if args.minutes and time.time() - t0 > args.minutes * 60:
        log(f"[ft] time budget reached at step {step}")
        break

# gather full fp32 layer weights and write a restored-format checkpoint (same keys and dtypes as --student)
full = {}
for li, layer in enumerate(student.model.layers):
    for name, p in layer.named_parameters():
        t = p.full_tensor() if hasattr(p, "full_tensor") else p.data
        if rank == 0:
            full[f"model.language_model.layers.{li}.{name}"] = t.detach().cpu()
if rank == 0:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    src = Path(args.student)
    for f in src.iterdir():
        if f.suffix != ".safetensors" and f.is_file():
            (out / f.name).write_bytes(f.read_bytes())
    for f in sorted(src.glob("*.safetensors")):
        sd = load_file(f)
        hit = 0
        for k in sd:
            if k in full:
                sd[k] = full[k].to(sd[k].dtype).contiguous()
                hit += 1
        save_file(sd, out / f.name, metadata={"format": "pt"})
        log(f"[ft] {f.name}: replaced {hit} tensors")
    missing = set(full) - {k for f in src.glob('*.safetensors') for k in load_file(f)}
    log(f"[ft] wrote {out} ({len(full)} trained tensors, {len(missing)} not found in the checkpoint)")
dist.barrier()
dist.destroy_process_group()
