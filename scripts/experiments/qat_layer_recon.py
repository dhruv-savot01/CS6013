#!/usr/bin/env python3
"""Per-Linear STE reconstruction: beat round-to-nearest by optimizing on the grid.

Why per-Linear and not per-block
--------------------------------
The first attempt optimized a whole transformer block against its bf16 self and
died with "backward through the graph a second time" on step 2. Detaching the
cached forward kwargs did not fix it: Qwen3.5's gated-linear-attention layers
cache a computed tensor internally, so the second backward re-enters the first
iteration's freed graph. Rather than fight the recurrent internals, optimize
each nn.Linear on its own -- the objective that actually matters is layer-wise
anyway:

    minimise  || quant(W) X^T  -  W_bf16 X^T ||^2   over W

This is exactly the objective GPTQ solves approximately (greedily, column by
column, never revisiting). Solving it by SGD with a straight-through estimator
can do better: it revisits all columns jointly and can land on a *different,
better* grid point than round-to-nearest reaches.

Because a Track-1 artifact restores from the compressed checkpoint, whatever we
learn has to be representable on the quantization grid -- so we train the
quantized forward (STE) and store quant(W_master), not W_master itself.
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


def make_scale(w, name, group, bits, rotate):
    """Quantization scales from the ORIGINAL weights, computed once.

    Recomputing amax from the optimizer's drifting master copy is what made the
    first attempt diverge: drift inflated amax, which inflated the step, which
    coarsened the grid, which raised the MSE -- self-reinforcing, and worse with
    depth. Freezing the grid at W0 removes that feedback entirely.
    """
    qmax = 2 ** (bits - 1) - 1
    out_d, in_d = w.shape
    x = sub._rotate(w, name, False) if rotate else w
    g = group if in_d % group == 0 else in_d
    blk = x.reshape(out_d, in_d // g, g)
    return blk.abs().amax(dim=2).clamp(min=1e-8) / qmax, g


def quant_dequant(w, name, group, bits, rotate, scale=None, g=None):
    qmax = 2 ** (bits - 1) - 1
    qmin = -(2 ** (bits - 1))
    out_d, in_d = w.shape
    x = sub._rotate(w, name, False) if rotate else w
    if scale is None:
        scale, g = make_scale(w, name, group, bits, rotate)
    blk = x.reshape(out_d, in_d // g, g)
    q = torch.round(blk / scale.unsqueeze(-1)).clamp(qmin, qmax)
    deq = (q * scale.unsqueeze(-1)).reshape(out_d, in_d)
    return sub._rotate(deq, name, True) if rotate else deq


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--group", type=int, default=128)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=0.02,
                    help="learning rate RELATIVE to each weight's std")
    ap.add_argument("--nsamples", type=int, default=16)
    ap.add_argument("--seqlen", type=int, default=512)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--dataset", default="metamath")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    from datasets import load_dataset
    if args.dataset == "metamath":
        # Augmented from GSM8K train + MATH *train*; MATH-500 is a test-split
        # subset, so this is disjoint from the eval set.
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
    print(f"[recon] calib {args.nsamples}x{args.seqlen} from {args.dataset}", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cpu", trust_remote_code=True)
    model.eval()
    model.requires_grad_(False)
    model.config.use_cache = False
    layers = model.model.layers

    model.model.embed_tokens = model.model.embed_tokens.to(dev)
    if hasattr(model.model, "rotary_emb"):
        model.model.rotary_emb = model.model.rotary_emb.to(dev)
    hid = model.config.text_config.hidden_size if hasattr(model.config, "text_config") \
        else model.config.hidden_size
    hidden = torch.zeros(args.nsamples, args.seqlen, hid, dtype=torch.bfloat16)
    kw: dict = {}

    def detach_all(v):
        if torch.is_tensor(v):
            return v.detach()
        if isinstance(v, (tuple, list)):
            return type(v)(detach_all(x) for x in v)
        return v

    class Done(Exception):
        pass

    class Catch(nn.Module):
        def __init__(self, m):
            super().__init__(); self.m = m; self.i = 0
        def forward(self, hs, **k):
            hidden[self.i] = hs.squeeze(0).cpu(); self.i += 1
            kw.update({a: detach_all(b) for a, b in k.items()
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

    rows = []
    for li in range(min(args.blocks, len(layers))):
        block = layers[li].to(dev)

        # capture each Linear's input activations under the bf16 teacher
        acts: dict[str, list[torch.Tensor]] = {}
        handles = []
        for mn, mod in block.named_modules():
            if isinstance(mod, nn.Linear):
                acts[mn] = []
                handles.append(mod.register_forward_hook(
                    lambda m, inp, out, n=mn: acts[n].append(
                        inp[0].detach().reshape(-1, inp[0].shape[-1]).cpu())))
        with torch.no_grad():
            for i in range(args.nsamples):
                block(hidden[i:i+1].to(dev), **kw)
        for h in handles:
            h.remove()

        for mn, mod in list(block.named_modules()):
            if not isinstance(mod, nn.Linear):
                continue
            full = f"model.layers.{li}.{mn}.weight"
            X = torch.cat(acts[mn], dim=0).to(dev).float()          # [tokens, in]
            if X.shape[0] > 8192:                                    # cap for memory
                X = X[torch.randperm(X.shape[0], device=dev)[:8192]]
            W0 = mod.weight.detach().to(dev).float()
            with torch.no_grad():
                Y = X @ W0.t()                                       # teacher output
                W_rtn = quant_dequant(W0, full, args.group, args.bits, True)
                err_rtn = float(((X @ W_rtn.t() - Y) ** 2).mean())

            # grid frozen at W0; Adam's step is ~lr per parameter regardless of
            # gradient scale, so lr must be relative to the weight magnitude.
            scale0, g0 = make_scale(W0, full, args.group, args.bits, True)
            lr = args.lr * float(W0.std())
            master = nn.Parameter(W0.clone())
            opt = torch.optim.Adam([master], lr=lr)
            best, best_w = err_rtn, W_rtn
            for _ in range(args.steps):
                with torch.no_grad():
                    qd = quant_dequant(master, full, args.group, args.bits, True,
                                       scale0, g0)
                Wq = master + (qd - master).detach()                  # straight-through
                loss = ((X @ Wq.t() - Y) ** 2).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                with torch.no_grad():   # keep the best iterate, never regress
                    cur = float(((X @ qd.t() - Y) ** 2).mean())
                    if cur < best:
                        best, best_w = cur, qd.clone()
            err_ste = best

            imp = (err_rtn - err_ste) / err_rtn if err_rtn > 0 else 0.0
            rows.append({"layer": f"{li}.{mn}", "mse_rtn": err_rtn,
                         "mse_ste": err_ste, "improvement": imp})
            print(f"[recon] {li}.{mn:26s} mse {err_rtn:.4e} -> {err_ste:.4e} "
                  f"({imp:+.1%})", flush=True)
            del X, Y, master, opt
            torch.cuda.empty_cache()

        with torch.no_grad():
            for i in range(args.nsamples):
                o = block(hidden[i:i+1].to(dev), **kw)
                hidden[i] = (o[0] if isinstance(o, tuple) else o).squeeze(0).cpu()
        layers[li] = block.cpu()
        del block, acts
        torch.cuda.empty_cache()

    mean_imp = sum(r["improvement"] for r in rows) / len(rows)
    print(f"\n[recon] mean layer-output MSE reduction vs round-to-nearest: {mean_imp:+.2%}")
    log = Path("evaluation/results/probes.jsonl")
    with open(log, "a") as fh:
        fh.write(json.dumps({
            "kind": "qat_layer_recon", "model": args.model, "bits": args.bits,
            "group": args.group, "steps": args.steps, "lr": args.lr,
            "dataset": args.dataset, "nsamples": args.nsamples, "seqlen": args.seqlen,
            "n_layers": len(rows), "mean_mse_reduction": round(mean_imp, 5),
            "per_layer": rows, "job_id": os.environ.get("SLURM_JOB_ID"),
            "finished_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        }) + "\n")
    print(f"logged -> {log}")


if __name__ == "__main__":
    main()
