#!/usr/bin/env python3
"""Block-wise QAT: recover INT4 loss by distilling each block onto its bf16 self.

Why this shape
--------------
A Track-1 artifact must restore from the *compressed* checkpoint, so anything
we learn has to end up representable on the quantization grid. That rules out
"fine-tune then store fp weights", and it rules out merging a LoRA adapter
(the merged weights leave the grid). The correct framing is quantization-aware
training: train the thing you are going to store.

Full-model QAT on 4B params does not fit an A40 with Adam states, so this does
it block by block, which is what AQLM (arXiv:2401.06118) and QuIP#
(arXiv:2402.04396) both do for their fine-tuning stage:

  for each transformer block:
     teacher_out = bf16_block(x)                    # captured once
     student      = same block, weights W_master
     forward uses  W_q = W_master + (quant(W_master) - W_master).detach()
                                                    # straight-through estimator
     minimise ||student(x) - teacher_out||^2 over W_master
     store quant(W_master)

The STE lets gradients reach W_master through the non-differentiable rounding,
so the optimizer moves the *master* weights to wherever their quantized
projection best reproduces the teacher -- i.e. it picks a better point on the
grid than round-to-nearest does. Memory is one block at a time (~110M params),
so this fits comfortably.

Usage:
    python scripts/qat_block_distill.py --steps 200 --nsamples 32
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

spec = importlib.util.spec_from_file_location("sub", "rht_gptq_int4_submission/code.py")
sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)


def quant_dequant(w: torch.Tensor, name: str, group: int, bits: int, rotate: bool):
    """Differentiable-by-STE quantize->dequantize in the rotated basis."""
    qmax = 2 ** (bits - 1) - 1
    qmin = -(2 ** (bits - 1))
    out_d, in_d = w.shape
    x = sub._rotate(w, name, False) if rotate else w
    g = group if in_d % group == 0 else in_d
    blk = x.reshape(out_d, in_d // g, g)
    scale = blk.abs().amax(dim=2).clamp(min=1e-8) / qmax
    q = torch.round(blk / scale.unsqueeze(-1)).clamp(qmin, qmax)
    deq = (q * scale.unsqueeze(-1)).reshape(out_d, in_d)
    return sub._rotate(deq, name, True) if rotate else deq


class STELinear(nn.Module):
    """Wraps a Linear so the forward pass sees quantized weights but gradients
    flow to the full-precision master copy."""

    def __init__(self, lin: nn.Linear, name: str, group: int, bits: int, rotate: bool):
        super().__init__()
        self.master = nn.Parameter(lin.weight.detach().float())
        self.bias = lin.bias
        self.name, self.group, self.bits, self.rotate = name, group, bits, rotate

    def forward(self, x):
        with torch.no_grad():
            qd = quant_dequant(self.master, self.name, self.group, self.bits, self.rotate)
        w = self.master + (qd - self.master).detach()   # straight-through
        return nn.functional.linear(x, w.to(x.dtype), self.bias)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--group", type=int, default=128)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--nsamples", type=int, default=32)
    ap.add_argument("--seqlen", type=int, default=512)
    ap.add_argument("--blocks", type=int, default=0, help="limit blocks (0 = all)")
    ap.add_argument("--dataset", default="metamath")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    from datasets import load_dataset
    if args.dataset == "metamath":
        # MetaMathQA is augmented from GSM8K train + MATH *train*; MATH-500 is a
        # subset of MATH test, so this is disjoint from the eval set.
        ds = load_dataset("meta-math/MetaMathQA", split="train")
        texts = [f"{q}\n{r}" for q, r in zip(ds["query"][:20000], ds["response"][:20000])]
    else:
        ds = load_dataset("openai/gsm8k", "main", split="train")
        texts = [f"Question: {q}\nAnswer: {a}" for q, a in zip(ds["question"], ds["answer"])]
    ids = tok("\n\n".join(texts), return_tensors="pt").input_ids[0]
    need = args.nsamples * args.seqlen
    if ids.numel() < need:
        ids = ids.repeat(need // ids.numel() + 1)
    calib = ids[:need].reshape(args.nsamples, args.seqlen)
    print(f"[qat] calib {args.nsamples}x{args.seqlen} from {args.dataset}", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cpu", trust_remote_code=True)
    model.eval()
    model.config.use_cache = False
    layers = model.model.layers

    # seed layer-0 inputs
    model.model.embed_tokens = model.model.embed_tokens.to(dev)
    if hasattr(model.model, "rotary_emb"):
        model.model.rotary_emb = model.model.rotary_emb.to(dev)
    hidden = torch.zeros(args.nsamples, args.seqlen, model.config.text_config.hidden_size
                         if hasattr(model.config, "text_config") else model.config.hidden_size,
                         dtype=torch.bfloat16)
    kw: dict = {}

    def _detach(v):
        """Strip graph history off cached kwargs.

        They are captured during a forward pass that is not under no_grad, so
        position_embeddings (and anything else tensor-valued) would otherwise
        tie every block's loss back to that one graph -- backward would then
        fail with "backward through the graph a second time" on step 2.
        """
        if torch.is_tensor(v):
            return v.detach()
        if isinstance(v, tuple):
            return tuple(_detach(x) for x in v)
        if isinstance(v, list):
            return [_detach(x) for x in v]
        return v

    class Done(Exception):
        pass

    class Catch(nn.Module):
        def __init__(self, m):
            super().__init__(); self.m = m; self.i = 0
        def forward(self, hs, **k):
            hidden[self.i] = hs.squeeze(0).cpu(); self.i += 1
            kw.update({a: _detach(b) for a, b in k.items()
                       if a not in ("past_key_value", "past_key_values", "use_cache")})
            raise Done

    layers[0] = Catch(layers[0])
    for i in range(args.nsamples):
        try:
            model(calib[i:i+1].to(dev))
        except Done:
            pass
    layers[0] = layers[0].m
    model.model.embed_tokens = model.model.embed_tokens.cpu()
    torch.cuda.empty_cache()

    n_blocks = len(layers) if args.blocks == 0 else min(args.blocks, len(layers))
    results = []
    for li in range(n_blocks):
        t0 = time.time()
        block = layers[li].to(dev)

        # teacher outputs from the untouched bf16 block
        with torch.no_grad():
            teacher = torch.stack([
                (lambda o: o[0] if isinstance(o, tuple) else o)(
                    block(hidden[i:i+1].to(dev), **kw)).squeeze(0).cpu()
                for i in range(args.nsamples)])

        # swap every Linear for an STE-quantized version
        swapped = {}
        for mn, mod in list(block.named_modules()):
            if isinstance(mod, nn.Linear):
                full = f"model.layers.{li}.{mn}.weight"
                parent = block
                parts = mn.split(".")
                for p in parts[:-1]:
                    parent = getattr(parent, p)
                setattr(parent, parts[-1],
                        STELinear(mod, full, args.group, args.bits, True).to(dev))
                swapped[mn] = full
        params = [p for p in block.parameters() if p.requires_grad and p.dtype == torch.float32]
        opt = torch.optim.Adam(params, lr=args.lr)

        # measure the starting (pure round-to-nearest) error
        with torch.no_grad():
            pre = sum(
                nn.functional.mse_loss(
                    (lambda o: o[0] if isinstance(o, tuple) else o)(
                        block(hidden[i:i+1].to(dev), **kw)).squeeze(0).float(),
                    teacher[i].to(dev).float()).item()
                for i in range(args.nsamples)) / args.nsamples

        for step in range(args.steps):
            i = step % args.nsamples
            out = block(hidden[i:i+1].to(dev), **kw)
            out = out[0] if isinstance(out, tuple) else out
            loss = nn.functional.mse_loss(out.squeeze(0).float(), teacher[i].to(dev).float())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

        with torch.no_grad():
            post = sum(
                nn.functional.mse_loss(
                    (lambda o: o[0] if isinstance(o, tuple) else o)(
                        block(hidden[i:i+1].to(dev), **kw)).squeeze(0).float(),
                    teacher[i].to(dev).float()).item()
                for i in range(args.nsamples)) / args.nsamples

        # propagate the *quantized* activations forward, as the real pipeline does
        with torch.no_grad():
            for i in range(args.nsamples):
                o = block(hidden[i:i+1].to(dev), **kw)
                hidden[i] = (o[0] if isinstance(o, tuple) else o).squeeze(0).cpu()

        results.append({"block": li, "mse_rtn": pre, "mse_qat": post,
                        "improvement": (pre - post) / pre if pre > 0 else 0.0,
                        "seconds": round(time.time() - t0, 1)})
        print(f"[qat] block {li+1}/{n_blocks}: mse {pre:.6e} -> {post:.6e} "
              f"({(pre-post)/max(pre,1e-30):+.1%})  {time.time()-t0:.0f}s", flush=True)
        layers[li] = block.cpu()
        del block
        torch.cuda.empty_cache()

    mean_imp = sum(r["improvement"] for r in results) / len(results)
    print(f"\n[qat] mean block MSE reduction vs round-to-nearest: {mean_imp:+.1%}")

    log = Path("evaluation/results/probes.jsonl")
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a") as fh:
        fh.write(json.dumps({
            "kind": "qat_block_distill", "model": args.model, "bits": args.bits,
            "group": args.group, "steps": args.steps, "lr": args.lr,
            "dataset": args.dataset, "nsamples": args.nsamples, "seqlen": args.seqlen,
            "n_blocks": n_blocks, "mean_mse_reduction": round(mean_imp, 5),
            "per_block": results, "job_id": os.environ.get("SLURM_JOB_ID"),
            "finished_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        }) + "\n")
    print(f"logged -> {log}")


if __name__ == "__main__":
    main()
